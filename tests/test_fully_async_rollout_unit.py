from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from slime.rollout.fully_async_rollout import AsyncRolloutWorker, GroupState, _rollout_group_sort_key
from slime.utils.types import Sample


NUM_GPUS = 0


class _FakeGenerateState:
    def __init__(self, args):
        self.args = args
        self.sampling_params = {}
        self.group_sampling_seeds = [args.rollout_seed + i for i in range(args.n_samples_per_prompt)]
        self.aborted = False

    @contextmanager
    def dp_rank_context(self):
        yield 0


class _FiniteDataSource:
    def __init__(self, *, groups: int, group_size: int):
        self._groups = []
        index = 0
        for _ in range(groups):
            group = []
            for _ in range(group_size):
                group.append(Sample(index=index, prompt=f"prompt-{index}"))
                index += 1
            self._groups.append(group)
        self.requeued = []

    def get_samples(self, num_samples: int):
        selected = self._groups[:num_samples]
        self._groups = self._groups[num_samples:]
        return selected

    def add_samples(self, samples):
        self.requeued.extend(samples)


class _StaticDataSource:
    def __init__(self, groups):
        self._groups = list(groups)

    def get_samples(self, num_samples: int):
        selected = self._groups[:num_samples]
        self._groups = self._groups[num_samples:]
        return selected

    def add_samples(self, samples):
        self._groups.extend(samples)


def _args(**overrides):
    values = dict(
        rollout_seed=7,
        n_samples_per_prompt=2,
        rollout_batch_size=2,
        sglang_enable_deterministic_inference=False,
        group_rm=False,
        custom_rm_path=None,
        rm_type="random",
        reward_key=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


async def _wait_for(predicate, *, timeout: float = 2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not reached before timeout")


@pytest.mark.unit
def test_fully_async_rollout_group_sort_key_handles_nested_segments():
    groups = [
        [[Sample(index=7), Sample(index=7)]],
        [[Sample(index=2)]],
        [Sample(index=None), [Sample(index=5)]],
    ]

    assert sorted(groups, key=_rollout_group_sort_key) == [groups[1], groups[2], groups[0]]


@pytest.mark.unit
@pytest.mark.parametrize("group_rm", [False, True])
@pytest.mark.parametrize("multi_turn", [False, True])
def test_fully_async_publishes_pre_rewarded_attempts_without_flattening(monkeypatch, multi_turn, group_rm):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)
    generated_units = {}

    async def fake_generate(args, sample, sampling_params, evaluation=False):
        # Unequal trajectory lengths must not weight reward spread by turns.
        segments = []
        for turn in range(sample.index + 1 if multi_turn else 1):
            segment = Sample(
                index=sample.index,
                rollout_id=sample.index,
                group_index=0,
                prompt=f"prompt-{sample.index}-turn-{turn}",
                response="done",
                response_length=1,
                tokens=[sample.index, turn],
                rollout_log_probs=[-0.25],
                loss_mask=[1],
                reward=float(sample.index == 0),
                status=Sample.Status.COMPLETED,
            )
            segments.append(segment)
        generated_units[sample.index] = segments if multi_turn else segments[0]
        return generated_units[sample.index]

    async def unexpected_rm(*args, **kwargs):
        raise AssertionError("pre-rewarded SWE segments must not be scored again")

    monkeypatch.setattr(fully_async_rollout, "generate_sample_only", fake_generate)
    monkeypatch.setattr(fully_async_rollout, "async_rm", unexpected_rm)
    monkeypatch.setattr(fully_async_rollout, "batched_async_rm", unexpected_rm)
    handle_reward_done = AsyncRolloutWorker._handle_reward_done
    completed_active_reward_counts = []

    def check_reward_done(self, task, gid, sample_idx, groups):
        handle_reward_done(self, task, gid, sample_idx, groups)
        group = groups.get(gid)
        if group is not None and group.rewarded_count == len(group.samples):
            completed_active_reward_counts.append(group.active_reward_count)

    monkeypatch.setattr(AsyncRolloutWorker, "_handle_reward_done", check_reward_done)

    async def run_case():
        worker = AsyncRolloutWorker(
            _args(rollout_batch_size=1, group_rm=group_rm),
            _FiniteDataSource(groups=1, group_size=2),
            generation_concurrency=2,
            reward_concurrency=2,
            max_reward_backlog_groups=8,
        )
        task = asyncio.create_task(worker._loop())
        try:
            await _wait_for(lambda: task.done() or worker.queue_size() == 1)
            if task.done():
                await task  # Surface the original worker exception immediately.
            completed = worker.get_completed_groups()
            assert len(completed) == 1
            _, units = completed[0]
            assert units == [generated_units[0], generated_units[1]]
            assert units[0] is generated_units[0]
            assert units[1] is generated_units[1]
            assert completed_active_reward_counts == [0]
            assert worker.reward_computation_tracker.consume_window_mean_group_reward_std() == 0.5
        finally:
            worker.running = False
            await task

    asyncio.run(run_case())


@pytest.mark.unit
def test_fully_async_generation_refills_while_rewards_are_blocked(monkeypatch):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    generated = []
    reward_gate = asyncio.Event()

    async def fake_generate(args, sample, sampling_params, evaluation=False):
        generated.append(sample.index)
        sample.response = f"response-{sample.index}"
        sample.response_length = 1
        sample.tokens = [sample.index]
        sample.status = Sample.Status.COMPLETED
        return sample

    async def fake_rm(args, sample):
        await reward_gate.wait()
        return 1.0

    monkeypatch.setattr(fully_async_rollout, "generate_sample_only", fake_generate)
    monkeypatch.setattr(fully_async_rollout, "async_rm", fake_rm)

    async def run_case():
        worker = AsyncRolloutWorker(
            _args(),
            _FiniteDataSource(groups=4, group_size=2),
            generation_concurrency=3,
            reward_concurrency=1,
            max_reward_backlog_groups=99,
            max_inference_groups=99,
            max_reward_groups=99,
        )
        task = asyncio.create_task(worker._loop())
        try:
            await _wait_for(lambda: len(generated) >= 6)
            assert worker.queue_size() == 0
            reward_gate.set()
            await _wait_for(lambda: worker.queue_size() >= 2)
        finally:
            worker.running = False
            await task

    asyncio.run(run_case())


@pytest.mark.unit
def test_fully_async_rewards_already_completed_unrewarded_sample(monkeypatch):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    sample = Sample(index=1, prompt="prompt-1")
    sample.response = "done"
    sample.response_length = 1
    sample.tokens = [1]
    sample.status = Sample.Status.COMPLETED
    sample.reward = None

    async def fake_generate(*args, **kwargs):
        raise AssertionError("completed samples should not be generated again")

    async def fake_rm(args, sample):
        return 1.0

    monkeypatch.setattr(fully_async_rollout, "generate_sample_only", fake_generate)
    monkeypatch.setattr(fully_async_rollout, "async_rm", fake_rm)

    async def run_case():
        worker = AsyncRolloutWorker(
            _args(n_samples_per_prompt=1, rollout_batch_size=1),
            _StaticDataSource([[sample]]),
            generation_concurrency=1,
            reward_concurrency=1,
            max_reward_backlog_groups=8,
            backpressure_high_watermark_samples=2,
            max_inference_groups=99,
            max_reward_groups=99,
        )
        task = asyncio.create_task(worker._loop())
        try:
            await _wait_for(lambda: worker.queue_size() >= 1)
        finally:
            worker.running = False
            await task
        assert sample.reward == 1.0

    asyncio.run(run_case())


@pytest.mark.unit
def test_fully_async_requeued_aborted_group_preserves_trajectory_for_resume(monkeypatch):
    from collections import deque

    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    data_source = _FiniteDataSource(groups=0, group_size=1)
    worker = AsyncRolloutWorker(
        _args(rollout_max_response_len=10, rollout_max_context_len=16),
        data_source,
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=8,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    sample = Sample(index=1, prompt="prompt")
    sample.tokens = [1, 2, 3, 4]
    sample.response = "partial"
    sample.response_length = 2
    sample.loss_mask = [1, 1]
    sample.rollout_log_probs = [-1.0, -1.0]
    sample.weight_versions = ["13"]
    sample.status = Sample.Status.ABORTED
    group = GroupState(gid=1, samples=[sample])
    groups = {1: group}

    async def done():
        return sample

    async def run_case():
        task = asyncio.create_task(done())
        await task
        await worker._handle_generation_done(task, 1, 0, groups, deque())

    asyncio.run(run_case())

    assert groups == {}
    assert data_source.requeued == [[sample]]
    assert sample.tokens == [1, 2, 3, 4]
    assert sample.response_length == 2
    assert sample.loss_mask == [1, 1]
    assert sample.rollout_log_probs == [-1.0, -1.0]
    assert sample.weight_versions == ["13"]
    assert sample.status == Sample.Status.PENDING
    assert sample.reward is None


@pytest.mark.unit
def test_fully_async_aborted_group_waits_for_siblings_and_keeps_finished_samples(monkeypatch):
    """An abort requeues the group only after every sibling is back, and resumes only the
    aborted samples: a finished one generating again continued past its stop token (2026-11-20:
    25-32% of samples had <|im_end|> mid-response), and requeueing at the first abort shared
    Sample objects with in-flight generations (responses past rollout_max_response_len)."""
    from collections import deque

    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    data_source = _FiniteDataSource(groups=0, group_size=3)
    worker = AsyncRolloutWorker(
        _args(rollout_max_response_len=10, rollout_max_context_len=16),
        data_source,
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=8,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    finished, aborted, in_flight = (Sample(index=i, prompt="p") for i in (1, 2, 3))
    finished.status = Sample.Status.COMPLETED
    finished.reward = 0.5
    aborted.status = Sample.Status.ABORTED
    group = GroupState(gid=1, samples=[finished, aborted, in_flight])
    groups = {1: group}
    pending_reward = deque()

    async def ret(s):
        return s

    async def run_case():
        for idx, s in ((0, finished), (1, aborted)):
            task = asyncio.create_task(ret(s))
            await task
            await worker._handle_generation_done(task, 1, idx, groups, pending_reward)
        # the in-flight sibling is not back yet: nothing requeued, its Sample not shared
        assert data_source.requeued == [] and 1 in groups
        in_flight.status = Sample.Status.ABORTED
        task = asyncio.create_task(ret(in_flight))
        await task
        await worker._handle_generation_done(task, 1, 2, groups, pending_reward)

    asyncio.run(run_case())

    assert groups == {}
    assert data_source.requeued == [[finished, aborted, in_flight]]
    assert finished.status == Sample.Status.COMPLETED and finished.reward is None
    assert aborted.status == Sample.Status.PENDING and in_flight.status == Sample.Status.PENDING
    # only the sample that finished before the abort was handed to the reward stage
    assert [item[1] for item in pending_reward] == [0]


@pytest.mark.unit
@pytest.mark.parametrize("empty_trajectory", [False, True])
def test_fully_async_drops_invalid_generated_unit_before_reward(monkeypatch, empty_trajectory):
    from collections import deque

    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    worker = AsyncRolloutWorker(
        _args(rollout_max_response_len=10, rollout_max_context_len=16),
        _FiniteDataSource(groups=0, group_size=1),
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=8,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    sample = Sample(index=1, prompt="prompt")
    sample.tokens = list(range(15))
    sample.response_length = 11
    sample.status = Sample.Status.COMPLETED
    group = GroupState(gid=1, samples=[sample])
    groups = {1: group}
    pending_reward = deque()

    async def done():
        return [] if empty_trajectory else sample

    async def run_case():
        task = asyncio.create_task(done())
        await task
        await worker._handle_generation_done(task, 1, 0, groups, pending_reward)

    asyncio.run(run_case())

    assert groups == {}
    assert not pending_reward
    assert worker.metrics.generation_invalid_groups == 1


@pytest.mark.unit
def test_fully_async_generation_concurrency_is_counted_per_sample(monkeypatch):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    active = 0
    max_active = 0

    async def fake_generate(args, sample, sampling_params, evaluation=False):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.03)
        sample.response = "done"
        sample.response_length = 1
        sample.tokens = [sample.index]
        sample.status = Sample.Status.COMPLETED
        active -= 1
        return sample

    async def fake_rm(args, sample):
        return 1.0

    monkeypatch.setattr(fully_async_rollout, "generate_sample_only", fake_generate)
    monkeypatch.setattr(fully_async_rollout, "async_rm", fake_rm)

    async def run_case():
        worker = AsyncRolloutWorker(
            _args(rollout_batch_size=1),
            _FiniteDataSource(groups=2, group_size=4),
            generation_concurrency=3,
            reward_concurrency=4,
            max_reward_backlog_groups=99,
            max_inference_groups=99,
            max_reward_groups=99,
        )
        task = asyncio.create_task(worker._loop())
        try:
            await _wait_for(lambda: worker.queue_size() >= 1)
        finally:
            worker.running = False
            await task
        assert max_active == 3

    asyncio.run(run_case())


@pytest.mark.unit
def test_fully_async_drops_newest_inactive_group_and_logs_big_warning(monkeypatch, caplog):
    from slime.rollout import fully_async_rollout
    from slime.rollout.fully_async_rollout import FullyAsyncMetrics

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    worker = AsyncRolloutWorker(
        _args(),
        _FiniteDataSource(groups=0, group_size=2),
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=1,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    now = 1000.0
    groups = {
        1: GroupState(gid=1, samples=[Sample(index=1), Sample(index=2)]),
        2: GroupState(gid=2, samples=[Sample(index=3), Sample(index=4)]),
    }
    for offset, group in enumerate(groups.values()):
        group.created_at = now + offset
        group.generated_count = 1
        group.rewarded_count = 0

    worker.metrics = FullyAsyncMetrics(reward_backlog_groups=2, reward_backlog_samples=2)

    with caplog.at_level("ERROR", logger="slime.rollout.fully_async"):
        worker._drop_over_backlog_groups(groups)

    assert 1 in groups
    assert 2 not in groups
    assert worker.metrics.reward_dropped_groups == 1
    assert "FULLY ASYNC REWARD BACKLOG DROP" in caplog.text
    assert "gid=2" in caplog.text


@pytest.mark.unit
def test_fully_async_does_not_drop_group_with_active_reward(monkeypatch):
    from slime.rollout import fully_async_rollout
    from slime.rollout.fully_async_rollout import FullyAsyncMetrics

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    worker = AsyncRolloutWorker(
        _args(),
        _FiniteDataSource(groups=0, group_size=2),
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=1,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    groups = {
        1: GroupState(gid=1, samples=[Sample(index=1), Sample(index=2)]),
        2: GroupState(gid=2, samples=[Sample(index=3), Sample(index=4)]),
    }
    groups[1].created_at = 1000.0
    groups[1].generated_count = 1
    groups[1].active_reward_count = 1
    groups[2].created_at = 1001.0
    groups[2].generated_count = 1
    worker.metrics = FullyAsyncMetrics(reward_backlog_groups=2, reward_backlog_samples=2)

    worker._drop_over_backlog_groups(groups)

    assert 1 in groups
    assert 2 not in groups


@pytest.mark.unit
def test_fully_async_reward_scheduler_prioritizes_earliest_near_completion(monkeypatch):
    from collections import deque

    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    worker = AsyncRolloutWorker(
        _args(),
        _FiniteDataSource(groups=0, group_size=4),
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=8,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    groups = {
        1: GroupState(gid=1, samples=[Sample(index=10), Sample(index=11), Sample(index=12), Sample(index=13)]),
        2: GroupState(gid=2, samples=[Sample(index=20), Sample(index=21), Sample(index=22), Sample(index=23)]),
        3: GroupState(gid=3, samples=[Sample(index=30), Sample(index=31), Sample(index=32), Sample(index=33)]),
    }
    for gid, group in groups.items():
        group.created_at = 1000.0 + gid
        group.generated_count = 4
    groups[1].rewarded_count = 1
    groups[2].rewarded_count = 3
    groups[3].rewarded_count = 3

    pending = deque(
        [
            (3, 0, groups[3].samples[0]),
            (1, 1, groups[1].samples[1]),
            (2, 1, groups[2].samples[1]),
        ]
    )

    item = worker._pop_next_pending_reward(pending, groups)

    assert item is not None
    assert item[0] == 2
    assert [entry[0] for entry in pending] == [3, 1]


@pytest.mark.unit
def test_fully_async_reward_queue_summary_includes_response_tokens(monkeypatch):
    from collections import deque

    from slime.rollout import fully_async_rollout
    from slime.rollout.fully_async_rollout import FullyAsyncMetrics

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    worker = AsyncRolloutWorker(
        _args(),
        _FiniteDataSource(groups=0, group_size=3),
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=8,
        max_inference_groups=99,
        max_reward_groups=99,
    )
    samples = [Sample(index=1), Sample(index=2), Sample(index=3)]
    for sample, response_length in zip(samples, [10, 20, 90]):
        sample.response_length = response_length
        sample.status = Sample.Status.COMPLETED

    group = GroupState(gid=1, samples=samples)
    group.generated_units = list(samples)
    group.generated_count = len(samples)
    groups = {1: group}
    worker.metrics = FullyAsyncMetrics(reward_backlog_groups=1, reward_backlog_samples=3)

    summary = worker._reward_queue_summary(
        groups=groups,
        pending_reward=deque((1, index, sample) for index, sample in enumerate(samples)),
        active_reward={},
        active_generation={},
        pending_generation=deque(),
    )

    assert "response_tokens=count=3,total=120,avg=40.0,p50=20,p90=90,max=90" in summary


@pytest.mark.unit
def test_fully_async_metrics_expose_generated_and_rewarded_sample_counts():
    from slime.rollout.fully_async_rollout import FullyAsyncMetrics

    metrics = FullyAsyncMetrics(generated_samples=12, rewarded_samples=9)

    assert metrics.snapshot()["fully_async/generated_samples"] == 12
    assert metrics.snapshot()["fully_async/rewarded_samples"] == 9


@pytest.mark.unit
def test_fully_async_ignores_late_reward_for_dropped_group(monkeypatch, caplog):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    worker = AsyncRolloutWorker(
        _args(),
        _FiniteDataSource(groups=0, group_size=2),
        generation_concurrency=1,
        reward_concurrency=1,
        max_reward_backlog_groups=1,
        max_inference_groups=99,
        max_reward_groups=99,
    )

    async def done():
        return Sample(index=1, reward=1.0)

    async def run_case():
        task = asyncio.create_task(done())
        await task
        with caplog.at_level("WARNING", logger="slime.rollout.fully_async"):
            worker._handle_reward_done(task, gid=99, sample_idx=0, groups={})

    asyncio.run(run_case())

    assert worker.metrics.late_reward_results == 1
    assert "ignoring late reward result" in caplog.text


@pytest.mark.unit
def test_fully_async_inference_group_cap_blocks_new_fetch(monkeypatch):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    max_inference_groups_seen = 0

    async def fake_generate(args, sample, sampling_params, evaluation=False):
        await asyncio.sleep(0.05)
        sample.response = "done"
        sample.response_length = 1
        sample.tokens = [sample.index]
        sample.status = Sample.Status.COMPLETED
        return sample

    async def fake_rm(args, sample):
        return 1.0

    monkeypatch.setattr(fully_async_rollout, "generate_sample_only", fake_generate)
    monkeypatch.setattr(fully_async_rollout, "async_rm", fake_rm)

    async def run_case():
        nonlocal max_inference_groups_seen
        worker = AsyncRolloutWorker(
            _args(rollout_batch_size=1),
            _FiniteDataSource(groups=4, group_size=2),
            generation_concurrency=4,
            reward_concurrency=4,
            max_reward_backlog_groups=99,
            max_inference_groups=2,
            max_reward_groups=99,
        )
        task = asyncio.create_task(worker._loop())
        try:
            await _wait_for(lambda: worker.metrics.inference_active_groups > 0)
            deadline = asyncio.get_running_loop().time() + 1.0
            while asyncio.get_running_loop().time() < deadline:
                max_inference_groups_seen = max(
                    max_inference_groups_seen,
                    worker.metrics.inference_active_groups,
                )
                await asyncio.sleep(0.01)
        finally:
            worker.running = False
            await task

    asyncio.run(run_case())
    assert max_inference_groups_seen <= 2


@pytest.mark.unit
def test_fully_async_reward_group_cap_blocks_new_group(monkeypatch):
    from slime.rollout import fully_async_rollout

    monkeypatch.setattr(fully_async_rollout, "GenerateState", _FakeGenerateState)

    max_reward_groups_seen = 0

    async def fake_generate(args, sample, sampling_params, evaluation=False):
        sample.response = "done"
        sample.response_length = 1
        sample.tokens = [sample.index]
        sample.status = Sample.Status.COMPLETED
        return sample

    async def fake_rm(args, sample):
        await asyncio.sleep(0.05)
        return 1.0

    monkeypatch.setattr(fully_async_rollout, "generate_sample_only", fake_generate)
    monkeypatch.setattr(fully_async_rollout, "async_rm", fake_rm)

    async def run_case():
        nonlocal max_reward_groups_seen
        worker = AsyncRolloutWorker(
            _args(rollout_batch_size=1),
            _FiniteDataSource(groups=4, group_size=2),
            generation_concurrency=4,
            reward_concurrency=4,
            max_reward_backlog_groups=99,
            max_inference_groups=99,
            max_reward_groups=2,
        )
        task = asyncio.create_task(worker._loop())
        try:
            await _wait_for(lambda: worker.metrics.reward_active_groups > 0)
            deadline = asyncio.get_running_loop().time() + 1.0
            while asyncio.get_running_loop().time() < deadline:
                max_reward_groups_seen = max(
                    max_reward_groups_seen,
                    worker.metrics.reward_active_groups,
                )
                await asyncio.sleep(0.01)
        finally:
            worker.running = False
            await task

    asyncio.run(run_case())
    assert max_reward_groups_seen <= 2


def _versioned_group(start_version, size=2, reward=None):
    group = []
    for i in range(size):
        sample = Sample(index=i, prompt="p")
        sample.weight_versions = [str(start_version), str(start_version + 1)]
        sample.reward = float(i) if reward is None else reward
        sample.status = Sample.Status.COMPLETED
        group.append(sample)
    return group


@pytest.mark.unit
def test_group_age_helpers():
    from types import SimpleNamespace

    from slime.rollout.fully_async_rollout import (
        group_age_target_version,
        group_start_weight_version,
        group_too_old,
    )

    args = SimpleNamespace(group_max_age_steps=2)
    # no prepare_train_data yet: the first rollout cannot hold old groups
    assert group_age_target_version(args, 0) is None
    args.group_age_trainer_version_offset = 1
    assert group_age_target_version(args, 3) == 4
    group = _versioned_group(2)
    group[1].weight_versions = ["1", "2"]  # a resumed sample started earlier: the group is that old
    assert group_start_weight_version(group) == 1
    # valid iff target - start <= max_age (start = version the generation began with)
    assert group_too_old(args, group, 4)
    assert not group_too_old(args, group, 3)
    assert not group_too_old(args, _versioned_group(2), 4)
    assert not group_too_old(args, group, None)
    with pytest.raises(ValueError):
        group_age_target_version(SimpleNamespace(group_max_age_steps=2, update_weights_interval=2), 1)
    assert group_age_target_version(SimpleNamespace(group_max_age_steps=None), 1) is None


@pytest.mark.unit
def test_collector_replaces_too_old_groups_to_fill_the_step(monkeypatch):
    """Old groups are dropped whole and collection goes on until the step has its groups;
    flat groups are checked first and count against the flat budget."""
    from types import SimpleNamespace

    from slime.rollout import fully_async_rollout

    batches = [
        [(1, _versioned_group(1)), (2, _versioned_group(3))],  # gid 1 too old for target 4
        [(3, _versioned_group(1, reward=1.0)), (4, _versioned_group(2))],  # gid 3 old and flat
        [(5, _versioned_group(4))],
    ]

    class _Worker:
        def get_completed_groups(self):
            return batches.pop(0) if batches else []

        def queue_size(self):
            return 0

        def collect_metrics(self):
            return {}

    monkeypatch.setattr(fully_async_rollout, "_get_global_worker", lambda args, data_buffer: _Worker())
    args = SimpleNamespace(
        rollout_global_dataset=True,
        rollout_batch_size=3,
        group_max_age_steps=2,
        group_age_trainer_version_offset=1,
        flat_group_drop_max_frac=0.5,
        reward_key=None,
    )
    out = asyncio.run(fully_async_rollout._generate_rollout_async(args, 3, data_buffer=None))

    kept_starts = sorted(fully_async_rollout.group_start_weight_version(g) for g in out.samples)
    assert kept_starts == [2, 3, 4]
    assert out.metrics["rollout/stale_groups_dropped"] == 1
    assert out.metrics["rollout/flat_groups_dropped"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("broken", [False, True])
def test_completed_group_hook_sees_every_group_before_drops(monkeypatch, broken):
    """--completed-group-hook-path gets flat and stale groups too (they are dropped afterwards);
    a failing hook is logged and never stops the rollout."""
    from types import SimpleNamespace

    from slime.rollout import fully_async_rollout

    batches = [
        [(1, _versioned_group(1)), (2, _versioned_group(3))],
        [(3, _versioned_group(1, reward=1.0)), (4, _versioned_group(2))],
        [(5, _versioned_group(4))],
    ]

    class _Worker:
        def get_completed_groups(self):
            return batches.pop(0) if batches else []

        def queue_size(self):
            return 0

        def collect_metrics(self):
            return {}

    seen = []

    def hook(args, group):
        seen.append(fully_async_rollout.group_start_weight_version(group))
        if broken:
            raise RuntimeError("hook bug")

    monkeypatch.setattr(fully_async_rollout, "_get_global_worker", lambda args, data_buffer: _Worker())
    monkeypatch.setattr(fully_async_rollout, "load_function", lambda path: hook)
    fully_async_rollout._GROUP_HOOK_CACHE.clear()
    args = SimpleNamespace(
        rollout_global_dataset=True,
        rollout_batch_size=3,
        group_max_age_steps=2,
        group_age_trainer_version_offset=1,
        flat_group_drop_max_frac=0.5,
        reward_key=None,
        completed_group_hook_path="tests.fake.hook",
    )
    out = asyncio.run(fully_async_rollout._generate_rollout_async(args, 3, data_buffer=None))
    assert sorted(seen) == [1, 1, 2, 3, 4]  # all five groups, including the stale and the flat one
    assert len(out.samples) == 3
    fully_async_rollout._GROUP_HOOK_CACHE.clear()


@pytest.mark.unit
def test_dispatch_weight_version_stamp_is_the_group_version():
    """in_place pause: SGLang reports the version a request ended with, so the dispatch stamp
    (first one kept across resumes) is the group's start version."""
    from types import SimpleNamespace

    from slime.rollout.fully_async_rollout import (
        _weight_version_url,
        group_start_weight_version,
        stamp_dispatch_weight_version,
    )

    group = _versioned_group(5)  # weight_versions ["5", "6"]: what SGLang reported at the end
    stamp_dispatch_weight_version(group[0], "3")
    stamp_dispatch_weight_version(group[0], "4")  # a resume does not overwrite the first stamp
    stamp_dispatch_weight_version(group[1], None)  # unknown version: falls back to weight_versions
    assert group[0].metadata["dispatch_weight_version"] == "3"
    assert group_start_weight_version(group) == 3
    group[1].metadata = None
    stamp_dispatch_weight_version(group[1], "4")
    assert group[1].metadata == {"dispatch_weight_version": "4"}

    args = SimpleNamespace(rollout_external_engine_infos=[{"url": "http://10.0.0.1:31000/"}])
    assert _weight_version_url(args) == "http://10.0.0.1:31000/get_weight_version"
    args = SimpleNamespace(rollout_external_engine_infos=None, sglang_router_ip="r", sglang_router_port=9)
    assert _weight_version_url(args) == "http://r:9/get_weight_version"
