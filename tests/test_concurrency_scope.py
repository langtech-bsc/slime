"""--sglang-concurrency-scope: what the sglang_server_concurrency x engines cap counts."""

from __future__ import annotations

import asyncio
import types

import pytest

from slime.rollout import sglang_rollout
from slime.utils.slot_states import slot_state, snapshot

NUM_GPUS = 0


class _State:
    def __init__(self, cap: int) -> None:
        self.semaphore = asyncio.Semaphore(cap)


def _episode(args, tool_gate: asyncio.Event, engine_gate: asyncio.Event):
    """A sample that waits on a tool, then makes one engine request."""

    async def run():
        with slot_state("tool"):
            await tool_gate.wait()
        async with sglang_rollout.engine_request_slot(args):
            with slot_state("engine"):
                await engine_gate.wait()

    return run()


@pytest.fixture
def state(monkeypatch):
    holder = {}
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: holder.setdefault("s", _State(2)))
    return holder


def test_request_scope_caps_engine_requests_only(state):
    args = types.SimpleNamespace(sglang_concurrency_scope="request")

    async def main():
        tool_gate, engine_gate = asyncio.Event(), asyncio.Event()
        tasks = [asyncio.create_task(_episode(args, tool_gate, engine_gate)) for _ in range(5)]
        await asyncio.sleep(0)
        assert snapshot() == {"tool": 5}  # tool time takes no slot
        tool_gate.set()
        for _ in range(3):
            await asyncio.sleep(0)
        assert snapshot() == {"engine": 2, "concurrency_wait": 3}
        engine_gate.set()
        await asyncio.gather(*tasks)
        assert snapshot() == {}

    asyncio.run(main())


def test_sample_scope_leaves_engine_requests_uncapped(state):
    args = types.SimpleNamespace(sglang_concurrency_scope="sample")

    async def main():
        tool_gate, engine_gate = asyncio.Event(), asyncio.Event()
        tool_gate.set()
        tasks = [asyncio.create_task(_episode(args, tool_gate, engine_gate)) for _ in range(5)]
        for _ in range(3):
            await asyncio.sleep(0)
        assert snapshot() == {"engine": 5}  # the cap is taken around the whole sample instead
        engine_gate.set()
        await asyncio.gather(*tasks)

    asyncio.run(main())
    assert "s" not in state


def test_sample_slot_releases_on_error():
    async def main():
        sem = asyncio.Semaphore(1)
        with pytest.raises(RuntimeError):
            async with sglang_rollout._concurrency_slot(sem):
                raise RuntimeError("boom")
        assert not sem.locked()
        assert snapshot() == {}

    asyncio.run(main())
