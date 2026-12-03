"""The sampler top-k lands on the logits row that predicts the same token, under cp1, zigzag CP and allgather CP."""

import _cp_dist_helpers  # noqa: F401
import pytest
import torch

from megatron.core import mpu
from slime.backends.megatron_utils.loss import _build_shifted_tokens, _score_centering_position_payload


NUM_GPUS = 0


def _set_cp(monkeypatch, *, size: int, rank: int) -> None:
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: size)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: rank)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)


def _samples(total_lengths, response_lengths):
    """Unique token ids per sample; payload column 0 repeats the response token, column 1 its index."""
    tokens, topk_ids, topk_logp = [], [], []
    next_id = 1000
    for total, resp in zip(total_lengths, response_lengths):
        sample_tokens = torch.arange(next_id, next_id + total)
        next_id += total
        tokens.append(sample_tokens)
        response = sample_tokens[total - resp :]
        topk_ids.append(torch.stack([response, torch.arange(resp)], dim=-1).to(torch.int32))
        topk_logp.append(torch.full((resp, 2), -1.0))
    return tokens, topk_ids, topk_logp


def _check(rows_total, total_lengths, response_lengths, allgather_cp):
    tokens, topk_ids, topk_logp = _samples(total_lengths, response_lengths)
    device = torch.device("cpu")
    pos_ids, pos_logp = _score_centering_position_payload(
        tokens, total_lengths, response_lengths, topk_ids, topk_logp, device
    )
    full_tokens = _build_shifted_tokens(rows_total, device, tokens, total_lengths, response_lengths, allgather_cp)
    full_ids = _build_shifted_tokens(
        rows_total, device, pos_ids, total_lengths, response_lengths, allgather_cp, dtype=torch.long, fill=0
    )
    full_logp = _build_shifted_tokens(
        rows_total,
        device,
        pos_logp,
        total_lengths,
        response_lengths,
        allgather_cp,
        dtype=torch.float32,
        fill=float("-inf"),
    )
    assert full_ids.shape == (rows_total, 2) and full_logp.shape == (rows_total, 2)
    has_payload = torch.isfinite(full_logp[:, 0])
    assert has_payload.any()
    # on every row with sampler data, the payload's token is the token this row predicts
    assert torch.equal(full_ids[has_payload, 0], full_tokens[has_payload])
    # rows without data stay empty (prompt rows and padding)
    assert (full_ids[~has_payload] == 0).all()
    return has_payload


@pytest.mark.unit
def test_payload_aligns_with_cp1(monkeypatch):
    _set_cp(monkeypatch, size=1, rank=0)
    has = _check(9, [5, 4], [2, 3], allgather_cp=False)
    # sample 0 predicts response tokens from rows 2,3 (prompt 3, shift -1); sample 1 from rows 5,6,7
    assert has.nonzero().squeeze(-1).tolist() == [2, 3, 5, 6, 7]


@pytest.mark.unit
@pytest.mark.parametrize("rank", [0, 1])
def test_payload_aligns_with_zigzag_cp(monkeypatch, rank):
    _set_cp(monkeypatch, size=2, rank=rank)
    _check(4, [8], [4], allgather_cp=False)


@pytest.mark.unit
@pytest.mark.parametrize("rank", [0, 1])
def test_payload_aligns_with_allgather_cp(monkeypatch, rank):
    _set_cp(monkeypatch, size=2, rank=rank)
    _check(3, [6], [4], allgather_cp=True)


@pytest.mark.unit
def test_payload_rejects_wrong_row_count(monkeypatch):
    _set_cp(monkeypatch, size=1, rank=0)
    tokens, topk_ids, topk_logp = _samples([5], [2])
    with pytest.raises(ValueError):
        _score_centering_position_payload(tokens, [5], [3], topk_ids, topk_logp, torch.device("cpu"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
