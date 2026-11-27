"""Online early stop of degenerate rollouts from token ids and rollout log-probs.

Two rules, checked on the response prefix every ``check_interval`` generated tokens
(at response lengths that are multiples of the interval):

* ``R1c`` (verbatim repetition): once the response has ``repetition_min_tokens`` tokens,
  the fraction of repeated token n-grams in its last ``repetition_window`` tokens,
  ``1 - unique / total``, is at least ``repetition_threshold``;
* ``R2`` (low-likelihood answer after the reasoning block): once ``think_end_token_id`` has
  been emitted and at least ``answer_min_tokens`` tokens follow it, the mean rollout
  log-prob of the last ``answer_logprob_window`` answer tokens is below
  ``answer_logprob_threshold``.

Nothing here calls the model: the rules read what the engine already returned. The
generate function owns stopping the request and the sample bookkeeping
(:func:`mark_early_stop`).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

EARLY_STOP_METADATA_KEY = "early_stop"
RULE_REPETITION = "R1c"
RULE_ANSWER_LOGPROB = "R2"
RULES = (RULE_REPETITION, RULE_ANSWER_LOGPROB)

_HASH_BASE = np.uint64(1000003)


def ngram_hashes(tokens: Sequence[int] | np.ndarray, n: int) -> np.ndarray:
    """Polynomial hash (mod 2**64) of every token n-gram, in order."""
    a = np.asarray(tokens, dtype=np.int64)
    if len(a) < n:
        return np.zeros(0, dtype=np.uint64)
    a = a.astype(np.uint64)
    count = len(a) - n + 1
    h = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * _HASH_BASE + a[k : count + k]
    return h


def ngram_repetition(tokens: Sequence[int] | np.ndarray, n: int) -> float:
    """``1 - unique / total`` over the token n-grams of ``tokens`` (0 with no n-gram)."""
    h = ngram_hashes(tokens, n)
    if len(h) == 0:
        return 0.0
    return 1.0 - len(np.unique(h)) / len(h)


@dataclass(frozen=True)
class EarlyStopConfig:
    rules: tuple[str, ...] = RULES
    check_interval: int = 256
    repetition_ngram: int = 8
    repetition_window: int = 1024
    repetition_min_tokens: int = 1024
    repetition_threshold: float = 0.6
    answer_logprob_window: int = 256
    answer_min_tokens: int = 256
    answer_logprob_threshold: float = -2.5
    think_end_token_id: int | None = None

    def __post_init__(self):
        unknown = set(self.rules) - set(RULES)
        if unknown:
            raise ValueError(f"unknown early-stop rules {sorted(unknown)}; known: {list(RULES)}")
        for name in (
            "check_interval",
            "repetition_ngram",
            "repetition_window",
            "answer_logprob_window",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"early-stop {name} must be positive, got {getattr(self, name)}")

    @property
    def repetition_enabled(self) -> bool:
        return RULE_REPETITION in self.rules

    @property
    def answer_logprob_enabled(self) -> bool:
        return RULE_ANSWER_LOGPROB in self.rules and self.think_end_token_id is not None


@dataclass(frozen=True)
class EarlyStopHit:
    rule: str
    at_token: int
    value: float

    def to_metadata(self) -> dict[str, Any]:
        return {"rule": self.rule, "at_token": int(self.at_token), "value": float(self.value)}


def resolve_token_id(tokenizer, token: str | None) -> int | None:
    """Id of a single-token string such as ``</think>``; None if the tokenizer has no such token."""
    if not token or tokenizer is None:
        return None
    try:
        ids = tokenizer.encode(token, add_special_tokens=False)
    except Exception:  # noqa: BLE001
        ids = []
    if len(ids) == 1:
        return int(ids[0])
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
        return None
    return int(token_id)


_CONFIG_CACHE: dict[tuple[int, int], EarlyStopConfig] = {}


def early_stop_enabled(args) -> bool:
    return bool(getattr(args, "rollout_early_stop_enable", False))


def early_stop_config_from_args(args, tokenizer) -> EarlyStopConfig:
    """The config for this run's arguments (built once); the think-end id comes from the tokenizer."""
    key = (id(args), id(tokenizer))
    config = _CONFIG_CACHE.get(key)
    if config is not None:
        return config
    rules = tuple(getattr(args, "rollout_early_stop_rules", None) or RULES)
    think_end = getattr(args, "rollout_early_stop_think_end_token", "</think>")
    think_end_id = resolve_token_id(tokenizer, think_end) if RULE_ANSWER_LOGPROB in rules else None
    if RULE_ANSWER_LOGPROB in rules and think_end_id is None:
        logger.warning("early stop: tokenizer has no single token %r; rule %s is off", think_end, RULE_ANSWER_LOGPROB)
    config = EarlyStopConfig(
        rules=rules,
        check_interval=int(getattr(args, "rollout_early_stop_check_interval", 256)),
        repetition_ngram=int(getattr(args, "rollout_early_stop_repetition_ngram", 8)),
        repetition_window=int(getattr(args, "rollout_early_stop_repetition_window", 1024)),
        repetition_min_tokens=int(getattr(args, "rollout_early_stop_repetition_min_tokens", 1024)),
        repetition_threshold=float(getattr(args, "rollout_early_stop_repetition_threshold", 0.6)),
        answer_logprob_window=int(getattr(args, "rollout_early_stop_answer_logprob_window", 256)),
        answer_min_tokens=int(getattr(args, "rollout_early_stop_answer_min_tokens", 256)),
        answer_logprob_threshold=float(getattr(args, "rollout_early_stop_answer_logprob_threshold", -2.5)),
        think_end_token_id=think_end_id,
    )
    logger.info("early stop: %s", config)
    _CONFIG_CACHE[key] = config
    return config


class EarlyStopDetector:
    """Evaluates the rules at every check point a growing response crosses.

    ``update`` takes the whole response so far (ids and rollout log-probs, aligned), so a
    sample resumed after an abort is judged on its full trajectory, as offline. On creation
    for a response that already has tokens, the latest check point at or below its length is
    evaluated again on the next ``update``.
    """

    def __init__(self, config: EarlyStopConfig, response_length: int = 0):
        self.config = config
        interval = config.check_interval
        self._next_check = max(interval, (int(response_length) // interval) * interval)

    def due(self, response_length: int) -> bool:
        """Whether a response of this length crosses a check point not evaluated yet."""
        return response_length >= self._next_check

    def update(self, response_tokens: Sequence[int], response_log_probs: Sequence[float] | None) -> EarlyStopHit | None:
        n = len(response_tokens)
        if not self.due(n):
            return None
        tokens = np.asarray(response_tokens, dtype=np.int64)
        log_probs = None
        if response_log_probs is not None and len(response_log_probs) == n:
            log_probs = np.asarray(response_log_probs, dtype=np.float64)
        interval = self.config.check_interval
        while self._next_check <= n:
            length = self._next_check
            self._next_check += interval
            hit = self.check(tokens, log_probs, length)
            if hit is not None:
                return hit
        return None

    def check(self, tokens: np.ndarray, log_probs: np.ndarray | None, length: int) -> EarlyStopHit | None:
        """The rules on the prefix ``tokens[:length]`` (R1c first)."""
        c = self.config
        if c.repetition_enabled and length >= c.repetition_min_tokens:
            window = tokens[max(0, length - c.repetition_window) : length]
            value = ngram_repetition(window, c.repetition_ngram)
            if value >= c.repetition_threshold:
                return EarlyStopHit(RULE_REPETITION, length, value)
        if c.answer_logprob_enabled and log_probs is not None:
            ends = np.flatnonzero(tokens[:length] == c.think_end_token_id)
            if len(ends):
                answer_start = int(ends[0]) + 1
                if length - answer_start >= c.answer_min_tokens:
                    lo = max(answer_start, length - c.answer_logprob_window)
                    value = float(log_probs[lo:length].mean())
                    if value < c.answer_logprob_threshold:
                        return EarlyStopHit(RULE_ANSWER_LOGPROB, length, value)
        return None


def response_tokens_of(sample) -> list[int]:
    if not sample.response_length:
        return []
    return sample.tokens[-sample.response_length :]


def mark_early_stop(sample, hit: EarlyStopHit) -> None:
    """Record the hit; the caller sets the TRUNCATED status after the request is stopped."""
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata[EARLY_STOP_METADATA_KEY] = hit.to_metadata()


def early_stop_of(sample) -> dict[str, Any] | None:
    metadata = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    record = metadata.get(EARLY_STOP_METADATA_KEY)
    return record if isinstance(record, dict) and record.get("rule") else None


def _group_of(sample, group_keys: Iterable[str]) -> str | None:
    metadata = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    for key in group_keys:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def compute_early_stop_metrics(samples: Sequence, group_keys: Iterable[str] = ()) -> dict[str, float]:
    """Per-rollout counts: ``early_stop/count``, ``early_stop/<rule>_count``, ``early_stop/frac``,
    ``early_stop/tokens_at_stop_mean`` and, grouped by the first metadata key present among
    ``group_keys``, ``early_stop/<rule>/<group>_count``. Empty when nothing stopped early."""
    records = [(sample, early_stop_of(sample)) for sample in samples]
    hits = [(sample, record) for sample, record in records if record is not None]
    if not hits:
        return {}
    group_keys = tuple(group_keys)
    out: dict[str, float] = {
        "early_stop/count": float(len(hits)),
        "early_stop/frac": len(hits) / len(samples),
        "early_stop/tokens_at_stop_mean": float(np.mean([record["at_token"] for _, record in hits])),
    }
    for rule, count in Counter(record["rule"] for _, record in hits).items():
        out[f"early_stop/{rule}_count"] = float(count)
    if group_keys:
        grouped = Counter((record["rule"], _group_of(sample, group_keys) or "unknown") for sample, record in hits)
        for (rule, group), count in grouped.items():
            out[f"early_stop/{rule}/{group}_count"] = float(count)
    return out
