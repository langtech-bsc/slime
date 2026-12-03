"""slime.utils.slot_states: innermost state counts, per asyncio task, released on exceptions."""

from __future__ import annotations

import asyncio

import pytest

from slime.utils import slot_states
from slime.utils.slot_states import slot_state, snapshot

NUM_GPUS = 0


def test_nested_state_counts_innermost_and_restores_outer():
    with slot_state("episode"):
        assert snapshot() == {"episode": 1}
        with slot_state("engine"):
            assert snapshot() == {"engine": 1}
        assert snapshot() == {"episode": 1}
    assert snapshot() == {}


def test_concurrent_tasks_are_counted_separately():
    async def turn(gate):
        with slot_state("env_server"):
            with slot_state("engine"):
                await gate.wait()
            await gate.wait()

    async def main():
        gate = asyncio.Event()
        tasks = [asyncio.create_task(turn(gate)) for _ in range(3)]
        await asyncio.sleep(0)
        assert snapshot() == {"engine": 3}
        gate.set()
        await asyncio.gather(*tasks)
        assert snapshot() == {}

    asyncio.run(main())


def test_exception_releases_the_state():
    with pytest.raises(RuntimeError):
        with slot_state("swe_queued"):
            raise RuntimeError("boom")
    assert snapshot() == {}
    assert slot_states.format_snapshot() == "-"
