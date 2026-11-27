"""Online early stop of degenerate rollouts (slime.utils.early_stop + the streaming generate)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from slime.rollout import sglang_rollout, sglang_streaming_rollout
from slime.utils import early_stop, http_utils
from slime.utils.early_stop import (
    EarlyStopConfig,
    EarlyStopDetector,
    compute_early_stop_metrics,
    ngram_repetition,
)
from slime.utils.types import Sample

NUM_GPUS = 0
THINK_END = 18


# ------------------------------------------------------------------ offline reference
# Verbatim from the offline study (early-degeneration/features.py), which produced the thresholds.
def ref_ngram_hash(a, n):
    if len(a) < n:
        return np.zeros(0, dtype=np.uint64)
    a = a.astype(np.uint64)
    h = np.zeros(len(a) - n + 1, dtype=np.uint64)
    P = np.uint64(1000003)
    for k in range(n):
        h = h * P + a[k : len(a) - n + 1 + k]
    return h


def ref_rep_in_window(h):
    if len(h) == 0:
        return 0.0
    return 1.0 - len(np.unique(h)) / len(h)


def ref_rep8_w1k(a, L):
    return ref_rep_in_window(ref_ngram_hash(a[max(0, L - 1024) : L], 8))


def ref_neg_post_lp_w256(a, lp, L):
    te = np.where(a == THINK_END)[0]
    think_pos = int(te[0]) if len(te) else None
    closed = think_pos is not None and think_pos < L
    if closed and L - think_pos - 1 >= 256:
        return -float(lp[L - 256 : L].mean())
    return -10.0


def ref_fire(a, lp, rule):
    """Offline fire position: first checkpoint (every 256) below the response length."""
    for L in range(256, min(len(a), 16384) + 1, 256):
        if L >= len(a):
            continue
        if rule == "R1c" and L >= 1024 and ref_rep8_w1k(a, L) >= 0.6:
            return L
        if rule == "R2" and ref_neg_post_lp_w256(a, lp, L) > 2.5:
            return L
    return None


def _loop(n, period, seed=0, vocab=50_000):
    rng = np.random.default_rng(seed)
    block = rng.integers(200, vocab, size=period)
    return np.tile(block, n // period + 1)[:n]


def _random(n, seed=0, vocab=50_000):
    return np.random.default_rng(seed).integers(200, vocab, size=n)


def _config(**kw):
    return EarlyStopConfig(think_end_token_id=THINK_END, **kw)


def _first_fire(tokens, log_probs, config, chunk=64):
    """Feed the response in stream-sized chunks, as the streaming generate does; stop at the
    sample's natural end (the offline rule also ignores checkpoints at or past it)."""
    detector = EarlyStopDetector(config)
    for end in range(chunk, len(tokens) + chunk, chunk):
        end = min(end, len(tokens))
        if end == len(tokens):
            return None  # finished on its own in this chunk: never stopped
        if detector.due(end):
            hit = detector.update(tokens[:end], None if log_probs is None else log_probs[:end])
            if hit is not None:
                return hit
    return None


# ------------------------------------------------------------------ features
@pytest.mark.parametrize("seed", range(5))
def test_ngram_repetition_matches_the_offline_feature(seed):
    rng = np.random.default_rng(seed)
    for _ in range(20):
        n = int(rng.integers(0, 1500))
        vocab = int(rng.choice([5, 50, 50_000]))
        a = rng.integers(0, vocab, size=n)
        assert ngram_repetition(a, 8) == ref_rep_in_window(ref_ngram_hash(a, 8))
        assert ngram_repetition(a.tolist(), 8) == ref_rep_in_window(ref_ngram_hash(a, 8))


def test_ngram_repetition_extremes():
    assert ngram_repetition([], 8) == 0.0
    assert ngram_repetition([1] * 7, 8) == 0.0
    assert ngram_repetition(_random(1024), 8) == 0.0
    assert ngram_repetition([7] * 1024, 8) == pytest.approx(1 - 1 / 1017)


@pytest.mark.parametrize("seed", range(8))
def test_online_fire_positions_match_offline_simulation(seed):
    rng = np.random.default_rng(seed)
    # good prefix, then (maybe) a loop or a low-likelihood answer
    prefix = _random(int(rng.integers(300, 3000)), seed=seed)
    loop = _loop(int(rng.integers(0, 4000)), int(rng.integers(20, 600)), seed=seed + 100)
    tokens = np.concatenate([prefix, [THINK_END] if seed % 2 else [], loop, _random(50, seed + 7)]).astype(np.int64)
    lp = rng.normal(-0.5, 0.3, size=len(tokens))
    if seed % 2:
        lp[len(prefix) + 300 :] = rng.normal(-3.0, 0.5, size=len(tokens) - len(prefix) - 300)
    hit = _first_fire(tokens, lp, _config(), chunk=1)
    expected = [(r, ref_fire(tokens, lp, r)) for r in ("R1c", "R2")]
    expected = [(r, L) for r, L in expected if L is not None]
    if not expected:
        assert hit is None
    else:
        rule, at = min(expected, key=lambda x: (x[1], x[0] != "R1c"))
        assert (hit.rule, hit.at_token) == (rule, at)


# ------------------------------------------------------------------ R1c
def test_r1c_fires_on_a_verbatim_loop_at_the_first_checkpoint():
    tokens = np.concatenate([_random(2000), _loop(5000, 97)])
    hit = _first_fire(tokens, None, _config())
    assert hit.rule == "R1c"
    assert hit.at_token % 256 == 0 and hit.at_token >= 1024
    assert hit.value >= 0.6
    assert hit.at_token == ref_fire(tokens, None, "R1c")


def test_r1c_waits_for_min_tokens_and_ignores_varied_text():
    # a loop from the start: not checked before 1024 tokens
    hit = _first_fire(_loop(4000, 50), None, _config())
    assert hit.at_token == 1024
    assert _first_fire(_random(16000), None, _config()) is None
    # 1024-token period: every 8-gram in the last 1024 tokens is unique
    assert _first_fire(_loop(8000, 1100), None, _config()) is None


def test_r1c_threshold_is_inclusive_and_configurable():
    tokens = np.concatenate([_random(2000), _loop(3000, 97)])
    hit = _first_fire(tokens, None, _config())
    assert _first_fire(tokens, None, _config(repetition_threshold=hit.value)).at_token == hit.at_token
    assert _first_fire(tokens, None, _config(rules=("R2",))) is None


# ------------------------------------------------------------------ R2
def _salad(think_at=1000, answer=1000, answer_lp=-3.0):
    tokens = np.concatenate([_random(think_at), [THINK_END], _random(answer, seed=1)]).astype(np.int64)
    lp = np.full(len(tokens), -0.3)
    lp[think_at + 1 :] = answer_lp
    return tokens, lp


def test_r2_fires_after_256_answer_tokens():
    tokens, lp = _salad(think_at=1000)
    hit = _first_fire(tokens, lp, _config())
    assert hit.rule == "R2"
    # first checkpoint L with L - think_pos - 1 >= 256: think_pos 1000 -> L >= 1257 -> 1280
    assert hit.at_token == 1280 == ref_fire(tokens, lp, "R2")
    assert hit.value == pytest.approx(-3.0)


def test_r2_needs_the_think_end_and_low_answer_logprobs():
    tokens, lp = _salad(answer_lp=-3.0)
    no_think = tokens.copy()
    no_think[no_think == THINK_END] = 500
    assert _first_fire(no_think, lp, _config()) is None
    tokens, lp = _salad(answer_lp=-2.4)
    assert _first_fire(tokens, lp, _config()) is None
    # low log-probs inside the think block do not count
    tokens, lp = _salad(answer_lp=-0.3)
    lp[:1000] = -5.0
    assert _first_fire(tokens, lp, _config()) is None
    # no think-end id (tokenizer without it): rule off
    tokens, lp = _salad()
    assert _first_fire(tokens, lp, EarlyStopConfig(think_end_token_id=None)) is None
    # no log-probs: rule off
    assert _first_fire(tokens, None, _config()) is None


def test_r2_window_does_not_reach_into_the_think_block():
    tokens, lp = _salad(think_at=1000, answer_lp=-3.0)
    lp[:1001] = 0.0
    hit = _first_fire(tokens, lp, _config(answer_logprob_window=1024, answer_min_tokens=256))
    assert hit.at_token == 1280 and hit.value == pytest.approx(-3.0)


def test_detector_resumed_mid_response_rechecks_the_last_checkpoint():
    tokens = np.concatenate([_random(2000), _loop(3000, 97)])
    first = _first_fire(tokens, None, _config())
    detector = EarlyStopDetector(_config(), response_length=first.at_token + 100)
    assert not detector.due(first.at_token - 1)
    hit = detector.update(tokens[: first.at_token + 100], None)
    assert hit.at_token == first.at_token


def test_config_from_args_reads_the_tokenizer():
    class Tok:
        unk_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [THINK_END] if text == "</think>" else [5, 6]

        def convert_tokens_to_ids(self, token):
            return 0

    args = SimpleNamespace(rollout_early_stop_rules=["R1c", "R2"], rollout_early_stop_repetition_threshold=0.7)
    config = early_stop.early_stop_config_from_args(args, Tok())
    assert config.think_end_token_id == THINK_END
    assert config.repetition_threshold == 0.7 and config.check_interval == 256
    args = SimpleNamespace(rollout_early_stop_think_end_token="<missing>")
    assert early_stop.early_stop_config_from_args(args, Tok()).think_end_token_id is None
    with pytest.raises(ValueError):
        EarlyStopConfig(rules=("R9",))


# ------------------------------------------------------------------ metrics
def test_metrics_count_per_rule_and_dataset():
    def s(ds, rule=None):
        sample = Sample(metadata={"dataset_name": ds} if ds else {"reward_family": "math"})
        if rule:
            sample.metadata["early_stop"] = {"rule": rule, "at_token": 2048, "value": 0.9}
        return sample

    samples = [s("a", "R1c"), s("a", "R1c"), s("b", "R2"), s(None, "R1c"), s("a"), s("b")]
    m = compute_early_stop_metrics(samples, ["dataset_name", "reward_family"])
    assert m["early_stop/count"] == 4 and m["early_stop/frac"] == pytest.approx(4 / 6)
    assert m["early_stop/R1c_count"] == 3 and m["early_stop/R2_count"] == 1
    assert m["early_stop/R1c/a_count"] == 2 and m["early_stop/R1c/math_count"] == 1
    assert m["early_stop/R2/b_count"] == 1
    assert compute_early_stop_metrics([s("a")], ["dataset_name"]) == {}


# ------------------------------------------------------------------ streaming generate
class FakeTokenizer:
    unk_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [THINK_END] if text == "</think>" else [1]

    def convert_tokens_to_ids(self, token):
        return 0


def _chunks(tokens, log_probs, size=64, finish=None, rid="rid-1", delta=True):
    out = []
    for i in range(0, len(tokens), size):
        part = slice(i, i + size)
        meta = {
            "id": rid,
            "weight_version": "3",
            "output_token_logprobs": [[float(lp), int(t), None] for lp, t in zip(log_probs[part], tokens[part], strict=True)],
            "rl_delta_stream": 1,
        }
        if finish and i + size >= len(tokens):
            meta["finish_reason"] = {"type": finish}
        out.append({"text": "x" * len(tokens[part]), "meta_info": meta})
    return out


@pytest.fixture
def engine(monkeypatch):
    """A mocked router stream plus the engines' /abort_request."""
    calls = {"aborts": [], "lines_read": 0, "closed": False}

    class FakeState:
        aborted = False

        def __init__(self, args):
            self.tokenizer = FakeTokenizer()
            self.processor = None

    class FakeResponse:
        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            for chunk in calls["chunks"]:
                calls["lines_read"] += 1
                yield "data: " + json.dumps(chunk)
            yield "data: [DONE]"

    class FakeStream:
        async def __aenter__(self):
            calls["closed"] = False
            return FakeResponse()

        async def __aexit__(self, *exc):
            calls["closed"] = True
            return None

    class FakeHTTPResponse:
        status_code = 200

    class FakeClient:
        def stream(self, method, url, json=None, headers=None):
            calls["payload"] = json
            return FakeStream()

        async def post(self, url, json=None, timeout=None):
            # sent while the request still holds its stream and concurrency slot
            calls["aborts"].append((url, json, calls["closed"]))
            return FakeHTTPResponse()

    async def fake_urls(args):
        return ["http://e0:1", "http://e1:2"]

    monkeypatch.setattr(sglang_streaming_rollout, "GenerateState", FakeState)
    monkeypatch.setattr(sglang_streaming_rollout, "_prepare_prompt_ids", lambda *a: [1, 2, 3])
    monkeypatch.setattr(sglang_streaming_rollout, "get_engine_worker_urls", fake_urls)
    monkeypatch.setattr(http_utils, "_http_client", FakeClient())
    early_stop._CONFIG_CACHE.clear()
    return calls


def _args(**kw):
    base = dict(
        ci_test=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        router_policy=None,
        use_rollout_routing_replay=False,
        rollout_max_response_len=16384,
        rollout_max_context_len=None,
        sglang_speculative_algorithm=False,
        rollout_early_stop_enable=True,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _run(args, sample=None, **kw):
    sample = sample or Sample(prompt="prompt")
    return asyncio.run(sglang_streaming_rollout.generate_streaming(args, sample, {"max_new_tokens": 16384}, **kw))


def test_stream_loop_is_stopped_aborted_and_kept(engine):
    tokens = np.concatenate([_random(1500), _loop(6000, 97)])
    lp = np.random.default_rng(0).normal(-0.5, 0.2, size=len(tokens))
    engine["chunks"] = _chunks(tokens, lp, finish="length")
    expected = ref_fire(tokens, lp, "R1c")

    sample = _run(_args())

    assert sample.status == Sample.Status.TRUNCATED
    record = sample.metadata["early_stop"]
    assert record["rule"] == "R1c" and record["at_token"] == expected and record["value"] >= 0.6
    # the engine is told to drop the request by id, on every engine (only the owner knows it)
    assert engine["aborts"] == [
        ("http://e0:1/abort_request", {"rid": "rid-1"}, False),
        ("http://e1:2/abort_request", {"rid": "rid-1"}, False),
    ]
    assert engine["lines_read"] == expected // 64  # the stream stopped being read at the hit
    # what was generated so far is kept, aligned for the trainer
    n = sample.response_length
    assert n == expected
    assert sample.tokens == [1, 2, 3] + tokens[:n].tolist()
    assert sample.rollout_log_probs == pytest.approx(lp[:n].tolist())
    assert sample.loss_mask == [1] * n
    assert sample.weight_versions == ["3"]
    assert len(sample.response) == n


def test_stream_salad_after_think_is_stopped(engine):
    tokens, lp = _salad(think_at=1000, answer=4000)
    engine["chunks"] = _chunks(tokens, lp, finish="stop")
    sample = _run(_args())
    assert sample.status == Sample.Status.TRUNCATED
    assert sample.metadata["early_stop"]["rule"] == "R2"
    assert sample.metadata["early_stop"]["at_token"] == 1280
    assert len(engine["aborts"]) == 2


def test_stream_untouched_when_disabled_or_clean(engine):
    tokens = np.concatenate([_random(1500), _loop(3000, 97)])
    lp = np.full(len(tokens), -0.5)
    engine["chunks"] = _chunks(tokens, lp, finish="length")
    sample = _run(_args(rollout_early_stop_enable=False))
    assert sample.status == Sample.Status.TRUNCATED and "early_stop" not in sample.metadata
    assert sample.response_length == len(tokens) and engine["aborts"] == []

    sample = _run(_args(), early_stop=False)
    assert "early_stop" not in sample.metadata and sample.response_length == len(tokens)

    clean = _random(5000)
    engine["chunks"] = _chunks(clean, np.full(5000, -0.5), finish="stop")
    sample = _run(_args())
    assert sample.status == Sample.Status.COMPLETED and "early_stop" not in sample.metadata
    assert engine["aborts"] == []


def test_stream_that_ends_on_its_own_in_the_hit_chunk_is_left_alone(engine):
    # a loop from the start fires at 1024, but that checkpoint arrives in the final chunk (stop)
    tokens = _loop(1060, 3)
    engine["chunks"] = _chunks(tokens, np.full(len(tokens), -0.5), size=1060, finish="stop")
    sample = _run(_args())
    assert sample.status == Sample.Status.COMPLETED and "early_stop" not in sample.metadata
    assert sample.response_length == 1060 and engine["aborts"] == []


def test_hit_in_a_weight_update_abort_chunk_ends_truncated_not_requeued(engine):
    tokens = np.concatenate([_random(1500), _loop(6000, 97)])
    lp = np.full(len(tokens), -0.5)
    hit_at = ref_fire(tokens, lp, "R1c")
    chunks = _chunks(tokens[:hit_at], lp[:hit_at], finish="abort")
    engine["chunks"] = chunks
    sample = _run(_args())
    assert sample.status == Sample.Status.TRUNCATED
    assert sample.metadata["early_stop"]["at_token"] == hit_at
    assert engine["aborts"] == []  # the engine already ended the request
    assert sample.weight_versions == ["3"]  # from the finish chunk, not twice


def test_resumed_sample_is_judged_on_its_whole_response(engine):
    """A sample aborted by a weight update resumes with its partial response; the rules see all
    of it, so a loop that began before the abort is caught at the first check of the resume."""
    tokens = np.concatenate([_random(1500), _loop(6000, 97)])
    lp = np.full(len(tokens), -0.5)
    hit_at = ref_fire(tokens, lp, "R1c")
    cut = hit_at - 32  # aborted just before the checkpoint that fires
    engine["chunks"] = _chunks(tokens[:cut], lp[:cut], size=cut, finish="abort")
    sample = _run(_args())
    assert sample.status == Sample.Status.ABORTED and "early_stop" not in sample.metadata
    sample.mark_pending_for_trajectory_resume()

    engine["chunks"] = _chunks(tokens[cut:], lp[cut:], finish="length", rid="rid-2")
    sample = _run(_args(), sample=sample)
    assert sample.status == Sample.Status.TRUNCATED
    assert sample.metadata["early_stop"]["at_token"] == hit_at
    assert sample.rollout_log_probs == pytest.approx(lp[: sample.response_length].tolist())
    assert {json["rid"] for _, json, _ in engine["aborts"]} == {"rid-2"}


def test_default_generate_switches_to_streaming_when_enabled(monkeypatch):
    calls = []

    async def fake_streaming(args, sample, params):
        calls.append("streaming")
        return sample

    async def fake_default(args, sample, params):
        calls.append("default")
        return sample

    class State:
        aborted = False
        semaphore = asyncio.Semaphore(4)

        def dp_rank_context(self):
            import contextlib

            return contextlib.nullcontext(0)

    monkeypatch.setattr(sglang_streaming_rollout, "generate_streaming", fake_streaming)
    monkeypatch.setattr(sglang_rollout, "generate", fake_default)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: State())
    for enabled in (True, False):
        args = SimpleNamespace(
            partial_rollout=False,
            custom_generate_function_path=None,
            rollout_early_stop_enable=enabled,
        )
        asyncio.run(sglang_rollout.generate_sample_only(args, Sample(prompt="p"), {}))
    assert calls == ["streaming", "default"]
