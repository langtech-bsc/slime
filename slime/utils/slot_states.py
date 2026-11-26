"""Where in-flight rollout samples are: a process-wide count per state.

Generate functions mark what a sample is doing (``with slot_state("engine"): ...``); the
fully-async driver logs ``snapshot()`` with its own counts (samples waiting for their group,
samples being rewarded), so a full generation budget can be attributed: on an engine, in a
tool / environment call, queued at an external service, and so on. States nest: the
innermost one counts, so a turn on the engine inside an agent episode counts as ``engine``.
"""

from __future__ import annotations

import contextvars
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

_counts: Counter[str] = Counter()
_current: contextvars.ContextVar[str | None] = contextvars.ContextVar("slot_state", default=None)


@contextmanager
def slot_state(name: str) -> Iterator[None]:
    """Count the current task in ``name`` until the block exits (innermost state wins)."""
    outer = _current.get()
    if outer is not None:
        _counts[outer] -= 1
    _counts[name] += 1
    token = _current.set(name)
    try:
        yield
    finally:
        _current.reset(token)
        _counts[name] -= 1
        if outer is not None:
            _counts[outer] += 1


def snapshot() -> dict[str, int]:
    return {k: v for k, v in sorted(_counts.items()) if v}


def format_snapshot() -> str:
    return ",".join(f"{k}:{v}" for k, v in snapshot().items()) or "-"
