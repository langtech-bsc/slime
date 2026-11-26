"""slime.ray.rollout.flatten_samples: nested lists at any position (agent attempts next to single samples)."""

from __future__ import annotations

from slime.ray.rollout import flatten_samples
from slime.utils.types import Sample

NUM_GPUS = 0


def _s(i: int) -> Sample:
    return Sample(index=i)


def test_flattens_lists_after_a_leading_sample():
    a, b, c, d = _s(0), _s(1), _s(2), _s(3)
    # group of plain samples first, then a group holding a one-sample attempt list
    data = [[a, b], [[c], d]]
    assert [s.index for s in flatten_samples(data)] == [0, 1, 2, 3]


def test_flat_input_is_unchanged():
    samples = [_s(i) for i in range(3)]
    assert flatten_samples(samples) == samples


def test_empty_lists_are_dropped():
    assert flatten_samples([[], [[]], [_s(5)]])[0].index == 5
