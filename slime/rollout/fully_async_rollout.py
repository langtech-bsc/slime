"""Fully-async rollout for slime.

Decouples ``max_concurrent_tasks`` from ``rollout_batch_size``: a background
asyncio worker keeps a fixed pool of in-flight trajectories across rollout
boundaries, so the next training step doesn't have to wait for the slowest
in-flight sample to finish.

Use with ``--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async``.
Plug in per-sample logic via ``--custom-generate-function-path`` and
per-sample reward via ``--custom-rm-path`` — the worker calls slime's stock
:func:`generate_and_rm_group` which dispatches to those.

Concurrency is sourced from ``args.sglang_server_concurrency`` and scaled by
the number of sglang engines to match the per-sample semaphore cap in
:mod:`slime.rollout.sglang_rollout`.

The worker is intentionally oblivious to slime's higher-level pause /
weight-update signalling (e.g. ``GenerateState.aborted``). Each in-flight
generation short-circuits on those signals on its own and surfaces
:data:`Sample.Status.ABORTED`; the only piece the worker owns is
**redirecting ABORTED groups back to ``data_buffer``** instead of shipping
them to training, so the next rollout (with refreshed weights) can pick
them up.
"""

from __future__ import annotations

import asyncio
import atexit
from collections import deque
from dataclasses import dataclass, field
import logging
import math
from numbers import Integral
from queue import Empty
import threading
import time
import uuid

from slime.utils.slot_states import format_snapshot as format_slot_states
from slime.rollout.base_types import RolloutFnTrainOutput
from slime.rollout.fully_async_backpressure import (
    AdaptiveBackpressureController,
    DEFAULT_RATE_MULTIPLIER,
    DEFAULT_RATE_WINDOW_SECONDS,
    WARNING_INTERVAL_SECONDS,
)
from slime.rollout.engine_load_metrics import collect_engine_load_metrics
from slime.rollout.queue_metrics import TrainingOutputQueue, compute_queue_depth
from slime.rollout.reward_computation_metrics import (
    RewardComputationTracker,
    build_reward_computation_snapshot,
)
from slime.rollout.rm_hub import async_rm, batched_async_rm
from slime.rollout.sglang_rollout import GenerateState, generate_sample_only
from slime.utils.async_utils import run
from slime.utils.http_utils import get_rollout_num_engines
from slime.utils.misc import load_function
from slime.utils.rollout_pipeline_wandb import RolloutPipelineWandbMonitor
from slime.utils.trace_utils import trace_span
from slime.utils.types import Sample

__all__ = [
    "AdaptiveBackpressureController",
    "AsyncRolloutWorker",
    "generate_rollout_fully_async",
]

logger = logging.getLogger("slime.rollout.fully_async")

# Global worker, shared across rollout calls so the queue stays warm.
_global_worker: AsyncRolloutWorker | None = None
_worker_lock = threading.Lock()


def _get_global_worker(args, data_buffer) -> AsyncRolloutWorker:
    global _global_worker
    with _worker_lock:
        if _global_worker is None or not _global_worker.worker_thread.is_alive():
            logger.info("starting fully-async rollout worker")
            default_concurrency = args.sglang_server_concurrency * get_rollout_num_engines(args)
            generation_concurrency = getattr(args, "fully_async_generation_concurrency", None) or default_concurrency
            reward_concurrency = getattr(args, "fully_async_reward_concurrency", None) or generation_concurrency
            max_reward_backlog_groups = (
                getattr(args, "fully_async_max_reward_backlog_groups", None) or 4 * args.rollout_batch_size
            )
            reward_frontier_groups = (
                getattr(args, "fully_async_reward_frontier_groups", None)
                or max_reward_backlog_groups
            )
            max_inference_groups = args.fully_async_max_inference_groups
            max_reward_groups = args.fully_async_max_reward_groups
            rate_multiplier = getattr(
                args,
                "fully_async_backpressure_rate_multiplier",
                DEFAULT_RATE_MULTIPLIER,
            )
            rate_window_seconds = getattr(
                args,
                "fully_async_backpressure_rate_window_seconds",
                DEFAULT_RATE_WINDOW_SECONDS,
            )
            high_watermark_samples = getattr(
                args,
                "fully_async_backpressure_high_watermark_samples",
                None,
            ) or max(
                getattr(args, "global_batch_size", 0) or 0,
                args.rollout_batch_size * args.n_samples_per_prompt,
            )
            reward_soft_watermark_samples = getattr(
                args,
                "fully_async_backpressure_reward_soft_watermark_samples",
                None,
            )
            if (
                generation_concurrency < 1
                or reward_concurrency < 1
                or max_reward_backlog_groups < 1
                or max_inference_groups < 1
                or max_reward_groups < 1
            ):
                raise ValueError(
                    "fully async rollout requires positive generation/reward concurrency and backlog limits; "
                    f"got generation_concurrency={generation_concurrency}, "
                    f"reward_concurrency={reward_concurrency}, "
                    f"max_reward_backlog_groups={max_reward_backlog_groups}, "
                    f"max_inference_groups={max_inference_groups}, "
                    f"max_reward_groups={max_reward_groups}"
                )
            if reward_frontier_groups < 1:
                raise ValueError(
                    "fully async rollout requires positive reward frontier groups; "
                    f"got reward_frontier_groups={reward_frontier_groups}"
                )
            _global_worker = AsyncRolloutWorker(
                args,
                data_buffer,
                generation_concurrency=generation_concurrency,
                reward_concurrency=reward_concurrency,
                max_reward_backlog_groups=max_reward_backlog_groups,
                reward_frontier_groups=reward_frontier_groups,
                max_inference_groups=max_inference_groups,
                max_reward_groups=max_reward_groups,
                backpressure_rate_multiplier=rate_multiplier,
                backpressure_rate_window_seconds=rate_window_seconds,
                backpressure_high_watermark_samples=high_watermark_samples,
                backpressure_reward_soft_watermark_samples=reward_soft_watermark_samples,
                trainer_perf_queue=getattr(args, "_fully_async_trainer_perf_queue", None),
            )
            _global_worker.start()
        return _global_worker


def _stop_global_worker() -> None:
    global _global_worker
    with _worker_lock:
        if _global_worker is not None:
            _global_worker.stop()
            _global_worker = None


atexit.register(_stop_global_worker)


def _inference_active_group_ids(
    groups: dict[int, "GroupState"],
    pending_generation: deque[tuple[int, int, Sample]],
    active_generation: dict[asyncio.Task, tuple[int, int]],
) -> set[int]:
    gids = {gid for gid, _, _ in pending_generation}
    gids.update(gid for _, (gid, _) in active_generation.items())
    gids.update(
        gid
        for gid, group in groups.items()
        if not group.dropped and group.generated_count < len(group.samples)
    )
    return gids


def _reward_serving_group_ids(groups: dict[int, "GroupState"]) -> set[int]:
    return {
        gid
        for gid, group in groups.items()
        if not group.dropped
        and group.rewarded_count < len(group.samples)
        and (group.active_reward_count > 0 or group.rewarded_count > 0)
    }


class AsyncRolloutWorker:
    """Background thread + asyncio loop with separate generation and RM pools."""

    def __init__(
        self,
        args,
        data_buffer,
        generation_concurrency: int,
        reward_concurrency: int,
        max_reward_backlog_groups: int,
        reward_frontier_groups: int | None = None,
        max_inference_groups: int = 8,
        max_reward_groups: int = 8,
        backpressure_rate_multiplier: float = DEFAULT_RATE_MULTIPLIER,
        backpressure_rate_window_seconds: float = DEFAULT_RATE_WINDOW_SECONDS,
        backpressure_high_watermark_samples: int | None = None,
        backpressure_reward_soft_watermark_samples: int | None = None,
        trainer_perf_queue=None,
    ):
        self.args = args
        self.data_buffer = data_buffer
        self.generation_concurrency = generation_concurrency
        self.reward_concurrency = reward_concurrency
        self.max_reward_backlog_groups = max_reward_backlog_groups
        self.reward_frontier_groups = reward_frontier_groups or max_reward_backlog_groups
        self.max_inference_groups = max_inference_groups
        self.max_reward_groups = max_reward_groups
        self.running = True
        self.training_output_queue = TrainingOutputQueue()
        self.reward_computation_tracker = RewardComputationTracker()
        self.pipeline_wandb_monitor = RolloutPipelineWandbMonitor(args)
        high_watermark_samples = backpressure_high_watermark_samples or max(
            getattr(args, "global_batch_size", 0) or 0,
            args.rollout_batch_size * args.n_samples_per_prompt,
        )
        self.backpressure = AdaptiveBackpressureController(
            rate_multiplier=backpressure_rate_multiplier,
            rate_window_seconds=backpressure_rate_window_seconds,
            high_watermark_samples=high_watermark_samples,
            reward_low_watermark_samples=backpressure_reward_soft_watermark_samples,
            reward_hard_watermark_samples=high_watermark_samples,
        )
        self.trainer_perf_queue = trainer_perf_queue
        self.worker_thread: threading.Thread | None = None
        self.state = GenerateState(args)
        self.metrics = FullyAsyncMetrics()
        # --sglang-pause-generation-mode in_place: a request spans weight updates without being
        # aborted, so SGLang reports only the version it ended with. Stamp each sample with the
        # engines' version when its generation is dispatched.
        self._stamp_dispatch_version = getattr(args, "sglang_pause_generation_mode", "abort") == "in_place"
        self._weight_version_url = _weight_version_url(args) if self._stamp_dispatch_version else None
        self._weight_version: str | None = None
        self._weight_version_polled_at = 0.0

    # -- public --------------------------------------------------------------

    def start(self) -> None:
        if self.worker_thread is None or not self.worker_thread.is_alive():
            self.worker_thread = threading.Thread(target=self._thread_main, name="fully-async-rollout", daemon=True)
            self.worker_thread.start()

    def stop(self) -> None:
        self.running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5)

    def get_completed_groups(self) -> list[tuple[int, list[Sample]]]:
        return self.training_output_queue.drain()

    def queue_size(self) -> int:
        return self.training_output_queue.group_count()

    def collect_metrics(self) -> dict[str, float | int]:
        metrics = self.metrics.snapshot()
        metrics.update(self.backpressure.snapshot())
        metrics["fully_async/training_output_queue_samples"] = self.training_output_queue.sample_count
        return metrics

    # -- internals -----------------------------------------------------------

    def _thread_main(self) -> None:
        asyncio.run(self._loop())

    async def _loop(self) -> None:
        gid_counter = 0
        active_generation: dict[asyncio.Task, tuple[int, int]] = {}
        active_reward: dict[asyncio.Task, tuple[int, int | None]] = {}
        pending_generation: deque[tuple[int, int, Sample]] = deque()
        pending_reward: deque[tuple[int, int | None, Sample | list[Sample]]] = deque()
        groups: dict[int, GroupState] = {}
        warned_high_backlog = False
        last_reward_queue_log = 0.0
        last_rate_log_at = time.time()
        last_generated_samples = 0
        last_generated_tokens = 0
        last_rewarded_samples = 0
        last_trainer_perf_poll = 0.0
        last_backpressure_warning = 0.0
        previous_pressure_reasons: tuple[str, ...] = ()

        while self.running:
            try:
                for task in [task for task in active_generation if task.done()]:
                    gid, sample_idx = active_generation.pop(task)
                    await self._handle_generation_done(task, gid, sample_idx, groups, pending_reward)

                for task in [task for task in active_reward if task.done()]:
                    gid, sample_idx = active_reward.pop(task)
                    self._handle_reward_done(task, gid, sample_idx, groups)

                self._publish_ready_groups(groups)
                self._refresh_backlog_metrics(groups)
                now = time.time()
                monotonic_now = time.monotonic()
                if now - last_trainer_perf_poll >= 1.0:
                    self._drain_trainer_performance_reports()
                    last_trainer_perf_poll = now
                queue_snapshot = compute_queue_depth(
                    groups=groups,
                    pending_generation=pending_generation,
                    active_generation=active_generation,
                    reward_backlog_samples=self.metrics.reward_backlog_samples,
                    training_queue_samples=self.training_output_queue.sample_count,
                )
                self.backpressure.observe_queues(
                    reward_samples=queue_snapshot.reward_samples,
                    training_samples=queue_snapshot.training_samples,
                )
                self.backpressure.observe_reward_capacity(
                    saturated=bool(pending_reward)
                    or len(active_reward) >= max(1, math.ceil(0.9 * self.reward_concurrency)),
                    now=monotonic_now,
                )
                self.metrics.inference_active_groups = len(
                    _inference_active_group_ids(groups, pending_generation, active_generation)
                )
                serving_gids = _reward_serving_group_ids(groups)
                self.metrics.reward_active_groups = len(serving_gids)
                warned_high_backlog = self._maybe_log_backlog_warning(groups, warned_high_backlog)
                if now - last_reward_queue_log >= 30.0:
                    rate_elapsed = max(now - last_rate_log_at, 1e-6)
                    rollout_samples_per_s = (
                        self.metrics.generated_samples - last_generated_samples
                    ) / rate_elapsed
                    rollout_tokens_per_gpu_per_s = (
                        (self.metrics.generated_tokens - last_generated_tokens)
                        / rate_elapsed
                        / max(getattr(self.args, "rollout_num_gpus", None) or 1, 1)
                    )
                    reward_samples_per_s = (
                        self.metrics.rewarded_samples - last_rewarded_samples
                    ) / rate_elapsed
                    logger.info(
                        "fully-async reward queues reason=periodic "
                        "rollout_samples_per_s=%.2f reward_computation_samples_per_s=%.2f %s %s",
                        rollout_samples_per_s,
                        reward_samples_per_s,
                        self._backpressure_summary(monotonic_now),
                        self._reward_queue_summary(
                            groups=groups,
                            pending_reward=pending_reward,
                            active_reward=active_reward,
                            active_generation=active_generation,
                            pending_generation=pending_generation,
                        ),
                    )
                    self.pipeline_wandb_monitor.maybe_log(
                        queue_snapshot,
                        build_reward_computation_snapshot(
                            active_reward=active_reward,
                            reward_concurrency=self.reward_concurrency,
                            oldest_wait_seconds=self.metrics.reward_oldest_pending_seconds,
                            tracker=self.reward_computation_tracker,
                        ),
                        extra_metrics={
                            **self.backpressure.snapshot(now=monotonic_now),
                            "rollout_gpu/generated_tokens_per_gpu_per_sec": rollout_tokens_per_gpu_per_s,
                            **await collect_engine_load_metrics(self.args),
                        },
                    )
                    last_reward_queue_log = now
                    last_rate_log_at = now
                    last_generated_samples = self.metrics.generated_samples
                    last_generated_tokens = self.metrics.generated_tokens
                    last_rewarded_samples = self.metrics.rewarded_samples
                pressure_reasons = self.backpressure.pressure_reasons(now=monotonic_now)
                if pressure_reasons and (
                    pressure_reasons != previous_pressure_reasons
                    or now - last_backpressure_warning >= WARNING_INTERVAL_SECONDS
                ):
                    logger.warning(
                        "fully-async generation backpressure reasons=%s %s oldest_pending=%.1fs "
                        "reward_backlog_samples=%s training_queue_samples=%s generation_concurrency=%s "
                        "reward_concurrency=%s",
                        ",".join(pressure_reasons),
                        self._backpressure_summary(monotonic_now),
                        self.metrics.reward_oldest_pending_seconds,
                        self.metrics.reward_backlog_samples,
                        self.training_output_queue.sample_count,
                        self.generation_concurrency,
                        self.reward_concurrency,
                    )
                    last_backpressure_warning = now
                elif previous_pressure_reasons and not pressure_reasons:
                    logger.warning(
                        "fully-async generation backpressure recovered previous_reasons=%s %s "
                        "reward_backlog_samples=%s training_queue_samples=%s",
                        ",".join(previous_pressure_reasons),
                        self._backpressure_summary(monotonic_now),
                        self.metrics.reward_backlog_samples,
                        self.training_output_queue.sample_count,
                    )
                previous_pressure_reasons = pressure_reasons
                self._drop_over_backlog_groups(
                    groups,
                    pending_reward=pending_reward,
                    active_reward=active_reward,
                    active_generation=active_generation,
                    pending_generation=pending_generation,
                )

                while len(active_reward) < self.reward_concurrency and pending_reward:
                    allowed_gids = None
                    if len(serving_gids) >= self.max_reward_groups:
                        allowed_gids = serving_gids
                    item = self._pop_next_pending_reward(pending_reward, groups, allowed_gids=allowed_gids)
                    if item is None:
                        break
                    gid, sample_idx, sample_or_group = item
                    group_state = groups[gid]
                    # Count source attempts, matching _handle_reward_done, even
                    # when one attempt expands into several training segments.
                    group_state.active_reward_count += len(group_state.samples) if sample_idx is None else 1
                    task = asyncio.create_task(self._reward_sample_or_group(sample_or_group))
                    active_reward[task] = (gid, sample_idx)
                    serving_gids = _reward_serving_group_ids(groups)

                while len(active_generation) < self.generation_concurrency and self.running:
                    if self.backpressure.queue_pause_reasons:
                        break
                    while not pending_generation:
                        if (
                            len(_inference_active_group_ids(groups, pending_generation, active_generation))
                            >= self.max_inference_groups
                        ):
                            break
                        fetched = self.data_buffer.get_samples(1)
                        if not fetched:
                            break
                        group = fetched[0]
                        gid = gid_counter
                        gid_counter += 1
                        groups[gid] = GroupState(gid=gid, samples=group)
                        for sample_idx, sample in enumerate(group):
                            if sample.session_id is None:
                                sample.session_id = str(uuid.uuid4())
                            pending_generation.append((gid, sample_idx, sample))
                    if not pending_generation:
                        break
                    if not self.backpressure.try_admit(now=time.monotonic()):
                        break

                    gid, sample_idx, sample = pending_generation.popleft()
                    group_state = groups.get(gid)
                    if group_state is None or group_state.dropped:
                        continue
                    if self._stamp_dispatch_version:
                        await self._refresh_weight_version()
                        stamp_dispatch_weight_version(sample, self._weight_version)
                    task = asyncio.create_task(self._generate_sample(sample, sample_idx))
                    active_generation[task] = (gid, sample_idx)

                await asyncio.sleep(0.01)
            except Exception as e:  # noqa: BLE001
                logger.exception("fully-async loop iteration error: %s", e)
                await asyncio.sleep(1)

        active_tasks = set(active_generation) | set(active_reward)
        if active_tasks:
            logger.info(
                "fully-async: waiting for %d in-flight tasks to drain",
                len(active_tasks),
            )
            try:
                await asyncio.wait(active_tasks, timeout=30)
            except Exception:  # noqa: BLE001
                pass

    async def _refresh_weight_version(self, max_age_s: float = 2.0) -> None:
        """Engines' current weight version, re-read at most every ``max_age_s`` (all engines are
        paused, updated and continued together). A failed read keeps the last known version."""
        now = time.monotonic()
        if self._weight_version_url is None or now - self._weight_version_polled_at < max_age_s:
            return
        self._weight_version_polled_at = now
        try:
            version = await asyncio.to_thread(_fetch_weight_version, self._weight_version_url)
        except Exception as error:  # noqa: BLE001
            logger.warning("fully-async: could not read the engines' weight version: %s", error)
            return
        if version is not None:
            self._weight_version = version

    async def _generate_sample(self, sample: Sample, sample_idx: int) -> Sample | list[Sample]:
        if sample.status in {Sample.Status.COMPLETED, Sample.Status.TRUNCATED}:
            return sample
        sampling_params = self.state.sampling_params.copy()
        if getattr(self.args, "sglang_enable_deterministic_inference", False):
            sampling_params["sampling_seed"] = self.state.group_sampling_seeds[sample_idx]
        return await generate_sample_only(self.args, sample, sampling_params=sampling_params, evaluation=False)

    async def _handle_generation_done(
        self,
        task: asyncio.Task,
        gid: int,
        sample_idx: int,
        groups: dict[int, "GroupState"],
        pending_reward: deque[tuple[int, int | None, Sample | list[Sample]]],
    ) -> None:
        group = groups.get(gid)
        if group is None or group.dropped:
            return
        try:
            generated = task.result()
        except Exception:  # noqa: BLE001
            logger.exception("fully-async: generation task failed for gid=%s sample_idx=%s", gid, sample_idx)
            group.dropped = True
            groups.pop(gid, None)
            self.metrics.generation_failed_groups += 1
            return

        group.generated_units[sample_idx] = generated
        group.generated_count += 1
        generated_count = _sample_count(generated)
        self.metrics.generated_samples += generated_count
        self.metrics.generated_tokens += sum(
            getattr(sample, "response_length", 0) or 0 for sample in _iter_samples(generated)
        )
        self.backpressure.record_generated(generated_count)
        if group.aborted or _contains_aborted(generated):
            # Requeue only once every sample of the group is back: requeueing at the first
            # aborted sample shared the Sample objects with sibling generations still in
            # flight, which kept appending to them (responses past rollout_max_response_len).
            group.aborted = True
            if group.generated_count < len(group.samples):
                return
            group.dropped = True
            for sample in group.samples:
                if sample.status == Sample.Status.ABORTED:
                    sample.mark_pending_for_trajectory_resume()
                else:
                    # Finished before the abort: keep the trajectory (generating again would
                    # continue past its stop token); it is scored again when the group returns.
                    sample.reward = None
                    sample.remove_sample = False
            try:
                self.data_buffer.add_samples([group.samples])
            except Exception:  # noqa: BLE001
                logger.exception("fully-async: failed to requeue aborted group")
            groups.pop(gid, None)
            return

        invalid_reason = _invalid_generated_unit_reason(self.args, generated)
        if invalid_reason is not None:
            group.dropped = True
            groups.pop(gid, None)
            self.metrics.generation_invalid_groups += 1
            logger.error(
                "fully-async: dropping generated group gid=%s sample_idx=%s before reward: %s",
                gid,
                sample_idx,
                invalid_reason,
            )
            return

        if self.args.group_rm:
            if group.generated_count == len(group.samples):
                pending_reward.append((gid, None, list(group.generated_units)))
                group.reward_scheduled_count = len(group.samples)
        else:
            pending_reward.append((gid, sample_idx, generated))
            group.reward_scheduled_count += 1

    def _handle_reward_done(
        self,
        task: asyncio.Task,
        gid: int,
        sample_idx: int | None,
        groups: dict[int, "GroupState"],
    ) -> None:
        group = groups.get(gid)
        if group is None or group.dropped:
            self.metrics.late_reward_results += 1
            logger.warning("fully-async: ignoring late reward result for dropped gid=%s sample_idx=%s", gid, sample_idx)
            return
        group.active_reward_count = max(0, group.active_reward_count - (len(group.samples) if sample_idx is None else 1))
        try:
            rewarded = task.result()
        except Exception:  # noqa: BLE001
            logger.exception("fully-async: reward task failed for gid=%s sample_idx=%s", gid, sample_idx)
            group.dropped = True
            groups.pop(gid, None)
            self.metrics.reward_failed_groups += 1
            return

        if sample_idx is None:
            group.generated_units = list(rewarded)
            group.rewarded_count = len(group.samples)
            self.metrics.rewarded_samples += len(group.samples)
            self.backpressure.record_rewarded(len(group.samples))
        else:
            group.generated_units[sample_idx] = rewarded
            group.rewarded_count += 1
            self.metrics.rewarded_samples += 1
            self.backpressure.record_rewarded(1)

    def _pop_next_pending_reward(
        self,
        pending_reward: deque[tuple[int, int | None, Sample | list[Sample]]],
        groups: dict[int, "GroupState"],
        allowed_gids: set[int] | None = None,
    ) -> tuple[int, int | None, Sample | list[Sample]] | None:
        if not pending_reward:
            return None

        frontier = {
            group.gid
            for group in sorted(
                (group for group in groups.values() if group.is_waiting_for_reward),
                key=lambda group: (group.created_at, group.gid),
            )[: self.reward_frontier_groups]
        }
        best_index: int | None = None
        best_key: tuple[int, int, float, int, int] | None = None
        stale_indices: list[int] = []

        for index, (gid, sample_idx, _sample_or_group) in enumerate(pending_reward):
            group = groups.get(gid)
            if group is None or group.dropped:
                stale_indices.append(index)
                continue
            if allowed_gids is not None and gid not in allowed_gids:
                continue
            in_frontier = 0 if gid in frontier else 1
            remaining = len(group.samples) - group.rewarded_count - group.active_reward_count
            sample_order = sample_idx if sample_idx is not None else -1
            key = (in_frontier, max(remaining, 0), group.created_at, group.gid, sample_order)
            if best_key is None or key < best_key:
                best_key = key
                best_index = index

        for index in reversed(stale_indices):
            del pending_reward[index]

        if best_index is None:
            return None
        stale_before_best = sum(1 for index in stale_indices if index < best_index)
        adjusted_index = best_index - stale_before_best
        item = pending_reward[adjusted_index]
        del pending_reward[adjusted_index]
        return item

    async def _reward_sample_or_group(self, sample_or_group: Sample | list[Sample]) -> Sample | list[Sample]:
        async with self.reward_computation_tracker.measure_rm(sample_or_group):
            if isinstance(sample_or_group, list):
                # A custom generator may return several training segments (a list) for one
                # attempt: reward the leaves.
                leaves = [s for unit in sample_or_group for s in (unit if isinstance(unit, list) else [unit])]
                samples_need_reward = [sample for sample in leaves if sample.reward is None]
                if samples_need_reward:
                    with trace_span(samples_need_reward, "reward_model"):
                        rewards = await batched_async_rm(self.args, samples_need_reward)
                    for sample, reward in zip(samples_need_reward, rewards, strict=False):
                        sample.reward = reward
                return sample_or_group

            sample = sample_or_group
            if sample.reward is None:
                with trace_span(sample, "reward_model"):
                    sample.reward = await async_rm(self.args, sample)
            return sample

    def _publish_ready_groups(self, groups: dict[int, "GroupState"]) -> None:
        ready_gids = [
            gid
            for gid, group in groups.items()
            if not group.dropped and group.rewarded_count == len(group.samples)
        ]
        for gid in ready_gids:
            group = groups.pop(gid)
            result = list(group.generated_units)
            if any(item is None for item in result):
                logger.error("fully-async: refusing to publish incomplete group gid=%s", gid)
                continue
            # A custom generator may return several training segments for one
            # attempt. Keep that nesting for training, but measure reward spread
            # once per attempt so longer trajectories do not get extra weight.
            self.reward_computation_tracker.record_group_rewards(
                (unit[0] if isinstance(unit, list) else unit).get_reward_value(self.args)
                for unit in result
            )
            self.training_output_queue.put(gid, result)

    def _refresh_backlog_metrics(self, groups: dict[int, "GroupState"]) -> None:
        backlogged = [group for group in groups.values() if group.is_waiting_for_reward]
        self.metrics.reward_backlog_groups = len(backlogged)
        self.metrics.reward_backlog_samples = sum(group.generated_count - group.rewarded_count for group in backlogged)
        self.metrics.reward_oldest_pending_seconds = max(
            (time.time() - group.created_at for group in backlogged),
            default=0.0,
        )

    def _drain_trainer_performance_reports(self) -> None:
        if self.trainer_perf_queue is None:
            return
        latest = None
        while True:
            try:
                latest = self.trainer_perf_queue.get_nowait()
            except Empty:
                break
        if latest is None:
            return
        valid = self.backpressure.report_trainer_performance(
            step_time=latest.get("perf/step_time"),
            effective_batch_size=latest.get("perf/effective_global_batch_size"),
        )
        if not valid:
            logger.warning("fully-async ignored invalid trainer performance report: %s", latest)

    def _backpressure_summary(self, now: float) -> str:
        snapshot = self.backpressure.snapshot(now=now)
        return (
            "backpressure_generation_samples_per_s="
            f"{snapshot['fully_async/generation_samples_per_s']:.2f} "
            "backpressure_reward_samples_per_s="
            f"{snapshot['fully_async/reward_samples_per_s']:.2f} "
            f"reward_capacity_samples_per_s={snapshot['fully_async/reward_capacity_samples_per_s']:.2f} "
            f"trainer_samples_per_s={snapshot['fully_async/trainer_samples_per_s']:.2f} "
            f"target_generation_samples_per_s={snapshot['fully_async/target_generation_samples_per_s']:.2f} "
            f"rate_window_seconds={self.backpressure.rate_window_seconds:.0f} "
            f"warmup={snapshot['fully_async/backpressure_warmup']} "
            f"paused={snapshot['fully_async/backpressure_paused']}"
        )

    def _reward_queue_summary(
        self,
        *,
        groups: dict[int, "GroupState"],
        pending_reward: deque[tuple[int, int | None, Sample | list[Sample]]],
        active_reward: dict[asyncio.Task, tuple[int, int | None]],
        active_generation: dict[asyncio.Task, tuple[int, int]],
        pending_generation: deque[tuple[int, int, Sample]],
    ) -> str:
        waiting = [group for group in groups.values() if group.is_waiting_for_reward]
        pending_reward_samples = sum(
            len(sample_or_group) if isinstance(sample_or_group, list) else 1
            for _gid, _sample_idx, sample_or_group in pending_reward
        )
        active_reward_task_groups = len({gid for _task, (gid, _sample_idx) in active_reward.items()})
        active_reward_samples = sum(
            len(groups[gid].samples) if sample_idx is None and gid in groups else 1
            for _task, (gid, sample_idx) in active_reward.items()
        )
        unscheduled_samples = sum(
            max(group.generated_count - group.rewarded_count - group.active_reward_count, 0)
            for group in waiting
        )
        scheduled_unrewarded_samples = sum(
            max(group.reward_scheduled_count - group.rewarded_count, 0) for group in waiting
        )
        response_lengths = [
            length
            for group in waiting
            for length in self._generated_response_lengths(group)
        ]
        response_token_summary = self._response_token_summary(response_lengths)

        def group_digest(group: GroupState) -> tuple[int, int, int, int, int]:
            return (
                group.gid,
                group.generated_count,
                group.reward_scheduled_count,
                group.active_reward_count,
                group.rewarded_count,
            )

        oldest = [group_digest(group) for group in sorted(waiting, key=lambda g: (g.created_at, g.gid))[:3]]
        newest = [
            group_digest(group)
            for group in sorted(waiting, key=lambda g: (g.created_at, g.gid), reverse=True)[:3]
        ]
        return (
            f"groups_total={len(groups)} waiting_groups={len(waiting)} "
            f"waiting_samples={self.metrics.reward_backlog_samples} "
            f"pending_reward_items={len(pending_reward)} pending_reward_samples={pending_reward_samples} "
            f"active_reward_tasks={len(active_reward)} active_reward_task_groups={active_reward_task_groups} "
            f"active_reward_samples={active_reward_samples} unscheduled_samples={unscheduled_samples} "
            f"scheduled_unrewarded_samples={scheduled_unrewarded_samples} "
            f"response_tokens={response_token_summary} "
            f"output_queue_groups={self.training_output_queue.group_count()} active_generation={len(active_generation)} "
            f"pending_generation_samples={len(pending_generation)} "
            f"slot_states={format_slot_states()} "
            f"inference_active_groups={self.metrics.inference_active_groups} "
            f"inference_limit_groups={self.max_inference_groups} "
            f"reward_serving_groups={self.metrics.reward_active_groups} "
            f"reward_limit_groups={self.max_reward_groups} "
            f"limit_groups={self.max_reward_backlog_groups} "
            f"{self._group_generation_histogram(groups)} "
            f"oldest(gid,gen,scheduled,active,rewarded)={oldest} "
            f"newest(gid,gen,scheduled,active,rewarded)={newest}"
        )

    @staticmethod
    def _group_generation_histogram(groups: dict[int, "GroupState"]) -> str:
        """``group_size=N group_generated_hist=k:groups;...``: live groups by finished-sample count."""
        counts: dict[int, int] = {}
        group_size = 0
        for group in groups.values():
            if group.dropped:
                continue
            group_size = max(group_size, len(group.samples))
            counts[group.generated_count] = counts.get(group.generated_count, 0) + 1
        histogram = ";".join(f"{generated}:{n}" for generated, n in sorted(counts.items())) or "-"
        return f"group_size={group_size} group_generated_hist={histogram}"

    @staticmethod
    def _generated_response_lengths(group: "GroupState") -> list[int]:
        lengths: list[int] = []
        for item in group.generated_units:
            samples = item if isinstance(item, list) else [item]
            for sample in samples:
                if not isinstance(sample, Sample):
                    continue
                response_length = getattr(sample, "response_length", None)
                if response_length is not None:
                    lengths.append(int(response_length))
        return lengths

    @staticmethod
    def _response_token_summary(lengths: list[int]) -> str:
        if not lengths:
            return "count=0,total=0,avg=0,p50=0,p90=0,max=0"

        ordered = sorted(lengths)

        def percentile(percent: float) -> int:
            index = min(len(ordered) - 1, int(round((len(ordered) - 1) * percent)))
            return ordered[index]

        total = sum(ordered)
        avg = total / len(ordered)
        return (
            f"count={len(ordered)},total={total},avg={avg:.1f},"
            f"p50={percentile(0.50)},p90={percentile(0.90)},max={ordered[-1]}"
        )

    def _maybe_log_backlog_warning(self, groups: dict[int, "GroupState"], already_warned: bool) -> bool:
        backlog = self.metrics.reward_backlog_groups
        threshold = max(1, self.max_reward_backlog_groups // 2)
        if backlog < threshold:
            return False
        if already_warned:
            return True
        logger.warning(
            "fully-async reward backlog high: groups=%s samples=%s oldest_pending=%.1fs "
            "limit_groups=%s generation_concurrency=%s reward_concurrency=%s",
            backlog,
            self.metrics.reward_backlog_samples,
            self.metrics.reward_oldest_pending_seconds,
            self.max_reward_backlog_groups,
            self.generation_concurrency,
            self.reward_concurrency,
        )
        return True

    def _drop_over_backlog_groups(
        self,
        groups: dict[int, "GroupState"],
        *,
        pending_reward: deque[tuple[int, int | None, Sample | list[Sample]]] | None = None,
        active_reward: dict[asyncio.Task, tuple[int, int | None]] | None = None,
        active_generation: dict[asyncio.Task, tuple[int, int]] | None = None,
        pending_generation: deque[tuple[int, int, Sample]] | None = None,
    ) -> None:
        while self.metrics.reward_backlog_groups > self.max_reward_backlog_groups:
            candidates = [
                group
                for group in groups.values()
                if group.is_waiting_for_reward and group.active_reward_count == 0
            ]
            if not candidates:
                if pending_reward is not None and active_reward is not None:
                    logger.error(
                        "fully-async reward backlog over limit but all waiting groups have active rewards: %s",
                        self._reward_queue_summary(
                            groups=groups,
                            pending_reward=pending_reward,
                            active_reward=active_reward,
                            active_generation=active_generation or {},
                            pending_generation=pending_generation or deque(),
                        ),
                    )
                return
            victim = max(candidates, key=lambda group: (group.created_at, group.gid))
            victim.dropped = True
            groups.pop(victim.gid, None)
            self.metrics.reward_dropped_groups += 1
            sample_indices = [getattr(sample, "index", None) for sample in victim.samples]
            logger.error(
                "\n"
                "================ FULLY ASYNC REWARD BACKLOG DROP ================\n"
                "Dropping unrewarded rollout group because reward backlog exceeded the configured limit.\n"
                "gid=%s sample_indices=%s backlog_groups=%s backlog_samples=%s oldest_pending=%.1fs\n"
                "generated=%s rewarded=%s generation_concurrency=%s reward_concurrency=%s limit_groups=%s\n"
                "reward_queues=%s\n"
                "=================================================================\n",
                victim.gid,
                sample_indices,
                self.metrics.reward_backlog_groups,
                self.metrics.reward_backlog_samples,
                self.metrics.reward_oldest_pending_seconds,
                victim.generated_count,
                victim.rewarded_count,
                self.generation_concurrency,
                self.reward_concurrency,
                self.max_reward_backlog_groups,
                self._reward_queue_summary(
                    groups=groups,
                    pending_reward=pending_reward or deque(),
                    active_reward=active_reward or {},
                    active_generation=active_generation or {},
                    pending_generation=pending_generation or deque(),
                ),
            )
            self._refresh_backlog_metrics(groups)


async def _generate_rollout_async(args, rollout_id: int, data_buffer) -> RolloutFnTrainOutput:
    assert args.rollout_global_dataset
    worker = _get_global_worker(args, data_buffer)

    target = args.rollout_batch_size
    logger.info(
        "fully-async rollout %d: target=%d queue_warm=%d",
        rollout_id,
        target,
        worker.queue_size(),
    )

    collected: dict[int, list[Sample]] = {}
    started = time.time()
    last_log = started
    LOG_EVERY = 30.0

    # --flat-group-drop-max-frac: drop up to ``max_frac * target`` flat groups per
    # rollout (zero advantage, no signal) and keep collecting; later flat groups train.
    flat_max_frac = getattr(args, "flat_group_drop_max_frac", None)
    flat_drop_budget = int(flat_max_frac * target) if flat_max_frac is not None else 0
    flat_dropped = 0
    # --group-max-age-steps: groups too old for this rollout's training step are
    # dropped whole and collection goes on, so the step still gets ``target`` groups.
    target_version = group_age_target_version(args, rollout_id)
    stale_dropped = 0

    group_hook = _completed_group_hook(args)
    while len(collected) < target:
        # Pull whatever's done.
        drained = 0
        for gid, group in worker.get_completed_groups():
            drained += 1
            if group_hook is not None:
                # Every rewarded group, flat or stale included; must never stop the rollout.
                try:
                    group_hook(args, group)
                except Exception:
                    logger.exception("completed-group hook failed (rollout continues)")
            # The flat check comes first: a group that is both flat and too old counts
            # against the flat budget.
            if flat_dropped < flat_drop_budget and is_flat_group(args, group):
                flat_dropped += 1
                continue
            if group_too_old(args, group, target_version):
                stale_dropped += 1
                continue
            collected[gid] = group

        if not drained:
            await asyncio.sleep(0.05)

        now = time.time()
        if now - last_log > LOG_EVERY:
            logger.info(
                "fully-async rollout %d: collected %d/%d, queue=%d, elapsed=%.1fs",
                rollout_id,
                len(collected),
                target,
                worker.queue_size(),
                now - started,
            )
            last_log = now

    # Order by the first sample index for determinism (slime convention).
    # A generated attempt can contain several training segments, so groups
    # may be nested as list[Sample | list[Sample]]. In that case the attempt
    # list's ``index`` attribute is a method, not a sample index.
    out = sorted(collected.values(), key=_rollout_group_sort_key)[:target]
    logger.info(
        "fully-async rollout %d: done in %.1fs, queue_left=%d",
        rollout_id,
        time.time() - started,
        worker.queue_size(),
    )
    metrics = worker.collect_metrics()
    if target_version is not None:
        metrics["rollout/stale_groups_dropped"] = stale_dropped
        logger.info(
            "fully-async rollout %d: dropped %d groups older than %d steps (target trainer version %d)",
            rollout_id,
            stale_dropped,
            args.group_max_age_steps,
            target_version,
        )
    if flat_max_frac is not None:
        metrics["rollout/flat_groups_dropped"] = flat_dropped
        logger.info("fully-async rollout %d: dropped %d flat groups (budget %d)", rollout_id, flat_dropped, flat_drop_budget)
    return RolloutFnTrainOutput(samples=out, metrics=metrics)


def generate_rollout_fully_async(args, rollout_id, data_buffer, evaluation: bool = False):
    """Slime ``--rollout-function-path`` entrypoint."""

    if evaluation:
        raise ValueError("fully-async rollout doesn't support evaluation mode")
    return run(_generate_rollout_async(args, rollout_id, data_buffer))


@dataclass
class GroupState:
    gid: int
    samples: list[Sample]
    created_at: float = field(default_factory=time.time)
    generated_units: list[Sample | list[Sample] | None] = field(init=False)
    generated_count: int = 0
    reward_scheduled_count: int = 0
    active_reward_count: int = 0
    rewarded_count: int = 0
    dropped: bool = False
    aborted: bool = False

    def __post_init__(self) -> None:
        self.generated_units = [None] * len(self.samples)

    @property
    def is_waiting_for_reward(self) -> bool:
        return not self.dropped and self.generated_count > self.rewarded_count


@dataclass
class FullyAsyncMetrics:
    reward_backlog_groups: int = 0
    reward_backlog_samples: int = 0
    reward_dropped_groups: int = 0
    reward_oldest_pending_seconds: float = 0.0
    inference_active_groups: int = 0
    reward_active_groups: int = 0
    late_reward_results: int = 0
    generation_failed_groups: int = 0
    generation_invalid_groups: int = 0
    reward_failed_groups: int = 0
    generated_samples: int = 0
    generated_tokens: int = 0
    rewarded_samples: int = 0

    def snapshot(self) -> dict[str, float | int]:
        return {
            "fully_async/reward_backlog_groups": self.reward_backlog_groups,
            "fully_async/reward_backlog_samples": self.reward_backlog_samples,
            "fully_async/reward_dropped_groups": self.reward_dropped_groups,
            "fully_async/reward_oldest_pending_seconds": self.reward_oldest_pending_seconds,
            "fully_async/inference_active_groups": self.inference_active_groups,
            "fully_async/reward_active_groups": self.reward_active_groups,
            "fully_async/late_reward_results": self.late_reward_results,
            "fully_async/generation_failed_groups": self.generation_failed_groups,
            "fully_async/generation_invalid_groups": self.generation_invalid_groups,
            "fully_async/reward_failed_groups": self.reward_failed_groups,
            "fully_async/generated_samples": self.generated_samples,
            "fully_async/rewarded_samples": self.rewarded_samples,
        }


def group_age_target_version(args, rollout_id: int) -> int | None:
    """Trainer weight version rollout ``rollout_id`` will be trained with (``--group-max-age-steps``).

    ``None`` until the first ``prepare_train_data`` records the offset (the first rollout is
    generated with the initial weights, so nothing in it can be too old).
    """
    if getattr(args, "group_max_age_steps", None) is None:
        return None
    if getattr(args, "update_weights_interval", 1) != 1:
        raise ValueError("--group-max-age-steps needs one weight update per rollout (update_weights_interval=1)")
    offset = getattr(args, "group_age_trainer_version_offset", None)
    return None if offset is None else int(offset) + int(rollout_id)


DISPATCH_WEIGHT_VERSION_KEY = "dispatch_weight_version"


def _weight_version_url(args) -> str | None:
    engines = getattr(args, "rollout_external_engine_infos", None) or []
    if engines and engines[0].get("url"):
        return f"{engines[0]['url'].rstrip('/')}/get_weight_version"
    router_ip, router_port = getattr(args, "sglang_router_ip", None), getattr(args, "sglang_router_port", None)
    return f"http://{router_ip}:{router_port}/get_weight_version" if router_ip and router_port else None


def _fetch_weight_version(url: str, timeout: float = 5.0) -> str | None:
    import requests

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    version = response.json().get("weight_version")
    return None if version is None else str(version)


def stamp_dispatch_weight_version(sample: Sample, version: str | None) -> None:
    """Record the version a sample's generation started with; a resumed sample keeps its first."""
    if version is None:
        return
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata.setdefault(DISPATCH_WEIGHT_VERSION_KEY, str(version))


def _sample_start_weight_version(sample: Sample) -> int | None:
    stamped = sample.metadata.get(DISPATCH_WEIGHT_VERSION_KEY) if isinstance(sample.metadata, dict) else None
    for version in (stamped, sample.weight_versions[0] if sample.weight_versions else None):
        if version is None:
            continue
        try:
            return int(version)
        except (TypeError, ValueError):
            continue
    return None


def group_start_weight_version(group: list[Sample | list[Sample]]) -> int | None:
    """Oldest weight version any sample of the group started generating with:
    the dispatch stamp when there is one, else the version of its first generated chunk."""
    versions = [
        version
        for unit in group
        for sample in _iter_samples(unit)
        if (version := _sample_start_weight_version(sample)) is not None
    ]
    return min(versions) if versions else None


def group_too_old(args, group: list[Sample | list[Sample]], target_version: int | None) -> bool:
    """``target_version - start_version > group_max_age_steps`` means too old."""
    if target_version is None:
        return False
    start = group_start_weight_version(group)
    return start is not None and target_version - start > args.group_max_age_steps


_GROUP_HOOK_CACHE: dict[str, object] = {}


def _completed_group_hook(args):
    """--completed-group-hook-path, loaded once; None when unset or unloadable."""
    path = getattr(args, "completed_group_hook_path", None)
    if not path:
        return None
    if path not in _GROUP_HOOK_CACHE:
        try:
            _GROUP_HOOK_CACHE[path] = load_function(path)
        except Exception:
            logger.exception("cannot load --completed-group-hook-path %s; continuing without it", path)
            _GROUP_HOOK_CACHE[path] = None
    return _GROUP_HOOK_CACHE[path]


def is_flat_group(args, group: list[Sample | list[Sample]], tol: float = 1e-6) -> bool:
    """Flat group: fewer than 2 kept attempts, or kept rewards spread <= tol.

    Attempts with ``remove_sample`` (dropped from the loss) do not count. A
    multi-segment attempt is scored by its first segment, as in the publisher.
    """
    rewards = []
    for unit in group:
        sample = unit[0] if isinstance(unit, list) else unit
        if sample.remove_sample:
            continue
        rewards.append(float(sample.get_reward_value(args)))
    if len(rewards) < 2:
        return True
    return max(rewards) - min(rewards) <= tol


def _contains_aborted(sample_or_group: Sample | list[Sample]) -> bool:
    if isinstance(sample_or_group, list):
        return any(getattr(sample, "status", None) == Sample.Status.ABORTED for sample in sample_or_group)
    return getattr(sample_or_group, "status", None) == Sample.Status.ABORTED


def _sample_count(sample_or_group: Sample | list[Sample]) -> int:
    return len(sample_or_group) if isinstance(sample_or_group, list) else 1


def _iter_samples(sample_or_group: Sample | list[Sample]):
    if isinstance(sample_or_group, list):
        yield from sample_or_group
    else:
        yield sample_or_group


def _rollout_group_sort_key(group: list[Sample | list[Sample]]) -> int:
    """Return a group's first numeric sample index, including nested segments."""
    pending = list(reversed(group))
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(reversed(item))
            continue
        index = getattr(item, "index", None)
        if isinstance(index, Integral):
            return int(index)
    return 0


def _invalid_generated_unit_reason(args, sample_or_group: Sample | list[Sample]) -> str | None:
    if isinstance(sample_or_group, list) and not sample_or_group:
        return "custom generator returned no training samples"
    for sample in _iter_samples(sample_or_group):
        rollout_max_response_len = getattr(args, "rollout_max_response_len", None)
        rollout_max_context_len = getattr(args, "rollout_max_context_len", None)
        if rollout_max_response_len is not None and sample.response_length > rollout_max_response_len:
            return (
                f"sample index={sample.index} response_length={sample.response_length} "
                f"> rollout_max_response_len={rollout_max_response_len}"
            )
        if rollout_max_context_len is not None and len(sample.tokens) > rollout_max_context_len:
            return (
                f"sample index={sample.index} total_length={len(sample.tokens)} "
                f"> rollout_max_context_len={rollout_max_context_len}"
            )
    return None
