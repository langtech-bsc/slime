"""CPU unit tests for score centering (Marek & Ryabinin 2026, arXiv 2609.20807).

Pins the contracts the feature relies on:

  1. The centering weights and the vocabulary-parallel autograd function: the gradient of the loss term is
     ``sum_k w_k * (onehot(id_k) - p)`` for full and for TP-sharded logits (two gloo ranks).
  2. On-policy (``q == p``) the correction is exactly zero, with the full vocabulary or a top-k head.
  3. With the full vocabulary as the head, ``A * (score_y - s_bar)`` is the exactly centered score.
  4. ``Sample`` keeps the sampler top-k aligned with the response across turns and tool tokens.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from slime.utils.score_centering import (
    MISSING_LOGPROB,
    centering_weights,
    chunked_score_centering_terms,
    missing_topk,
    requested_topk,
    score_centering_term,
    topk_from_output_top_logprobs,
    topk_log_probs,
)
from slime.utils.types import Sample

NUM_GPUS = 0


def _random_logits(rows: int, vocab: int, seed: int = 0, scale: float = 2.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, vocab, generator=gen, dtype=torch.float64) * scale


def _topk_of(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    logp = torch.log_softmax(logits, dim=-1)
    values, ids = logp.topk(k, dim=-1)
    return ids, values


def test_requested_topk_is_none_when_disabled():
    class A:
        score_centering = False
        score_centering_topk = 32

    assert requested_topk(A()) is None
    A.score_centering = True
    assert requested_topk(A()) == 32
    assert requested_topk(object()) is None


def test_topk_from_output_top_logprobs_pads_short_and_missing_rows():
    items = [
        [[-0.1, 7, None], [-2.0, 3, None], [-5.0, 9, None]],
        None,
        [[-0.5, 4, None]],
    ]
    ids, logp = topk_from_output_top_logprobs(items, 3)
    assert ids.dtype == torch.int32 and logp.dtype == torch.float32
    assert ids.tolist() == [[7, 3, 9], [0, 0, 0], [4, 0, 0]]
    assert logp[0].tolist() == pytest.approx([-0.1, -2.0, -5.0])
    assert torch.isneginf(logp[1]).all()
    assert logp[2, 0].item() == pytest.approx(-0.5) and torch.isneginf(logp[2, 1:]).all()


def test_on_policy_correction_is_zero_with_partial_head():
    logits = _random_logits(5, 40)
    ids, q = _topk_of(logits, 8)
    p = torch.log_softmax(logits, dim=-1).gather(1, ids)
    w, rho, valid = centering_weights(q, p)
    assert valid.all()
    assert w.abs().max() < 1e-12  # q_head == p_head, so rho == 1 and q - rho * p == 0
    assert torch.allclose(rho, torch.ones_like(rho))


def test_on_policy_gradient_is_zero_with_full_vocab_head():
    """K = V: rho = 0 and w = q, but sum_v p_v (onehot_v - p) = 0, so the term has no gradient on-policy."""
    logits = _random_logits(5, 40).requires_grad_(True)
    ids = torch.arange(40).expand(5, 40)
    q = torch.log_softmax(logits.detach(), dim=-1)
    term, _ = score_centering_term(logits, ids, q)
    term.sum().backward()
    assert logits.grad.abs().max() < 1e-12


def test_weights_zero_on_rows_without_sampler_data():
    ids, q = missing_topk(3, 4)
    p = torch.full((3, 4), -1.0, dtype=torch.float64)
    w, rho, valid = centering_weights(q.double(), p)
    assert not valid.any() and (w == 0).all()


def test_full_vocab_term_is_exactly_the_centered_score():
    """K = V: loss ``-(log p_y - sum_v q_v log p_v)`` has gradient ``-(s_y - s_bar)``, s_bar = sum_v q_v s_v."""
    vocab, y = 17, 5
    sampler = _random_logits(1, vocab, seed=2)  # a different (stale) distribution
    q = torch.log_softmax(sampler, dim=-1)
    ids = torch.arange(vocab).unsqueeze(0)

    trainer = _random_logits(1, vocab, seed=1).requires_grad_(True)
    term, _ = score_centering_term(trainer, ids, q)
    (-torch.log_softmax(trainer, dim=-1)[0, y] + term.sum()).backward()

    reference = trainer.detach().clone().requires_grad_(True)
    logp = torch.log_softmax(reference, dim=-1)
    (-(logp[0, y] - (q.exp() * logp).sum())).backward()
    assert torch.allclose(trainer.grad, reference.grad, atol=1e-10)


def test_term_gradient_matches_dense_formula():
    """d term / d logits = sum_k w_k (onehot(id_k) - p) for logits [N, V], ids [N, K]."""
    n, vocab, k = 6, 30, 5
    trainer = _random_logits(n, vocab, seed=3).requires_grad_(True)
    sampler = _random_logits(n, vocab, seed=4)
    ids, q = _topk_of(sampler, k)
    term, _ = score_centering_term(trainer, ids, q)
    weights = torch.arange(1, n + 1, dtype=torch.float64)
    (weights * term).sum().backward()

    p_full = torch.softmax(trainer.detach(), dim=-1)
    p_k = p_full.gather(1, ids)
    w, _, _ = centering_weights(q, p_k.log())
    expected = torch.zeros_like(p_full)
    expected.scatter_add_(1, ids, w)
    expected -= p_full * w.sum(-1, keepdim=True)
    expected *= weights.unsqueeze(-1)
    assert torch.allclose(trainer.grad, expected, atol=1e-10)


def test_topk_log_probs_match_log_softmax_value_and_grad():
    logits = _random_logits(4, 25, seed=5).requires_grad_(True)
    ids = torch.tensor([[0, 3, 24], [1, 2, 3], [24, 23, 0], [5, 5 + 1, 5 + 2]])
    out = topk_log_probs(logits, ids)
    ref_logits = logits.detach().clone().requires_grad_(True)
    ref = torch.log_softmax(ref_logits, dim=-1).gather(1, ids)
    assert torch.allclose(out, ref)
    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g)
    assert torch.allclose(logits.grad, ref_logits.grad, atol=1e-10)


def test_chunked_terms_equal_unchunked_and_skip_empty_chunks():
    n, vocab, k = 10, 20, 4
    logits = _random_logits(n, vocab, seed=6).requires_grad_(True)
    ids, q = _topk_of(_random_logits(n, vocab, seed=7), k)
    q = q.clone()
    q[:6] = MISSING_LOGPROB  # first rows (e.g. prompt) carry no sampler data
    whole, _ = score_centering_term(logits, ids, torch.where(torch.isinf(q), torch.full_like(q, -1e9), q))
    chunks = logits.chunk(5, dim=0)  # 2 rows each; chunks 0-2 have no data
    term, stats = chunked_score_centering_terms(chunks, ids, q)
    assert term.shape == (n,)
    assert (term[:6] == 0).all()
    assert stats["valid"].tolist() == [False] * 6 + [True] * 4
    assert torch.allclose(term[6:], whole[6:])
    assert (stats["rho"][:6] == 0).all() and (stats["trainer_head_mass"][:6] == 0).all()
    term.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[:6].abs().sum() == 0


def _tp_worker(rank: int, world: int, init_file: str, queue):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        n, vocab, k = 7, 24, 6
        full = _random_logits(n, vocab, seed=8)
        ids, q = _topk_of(_random_logits(n, vocab, seed=9), k)
        shard = vocab // world
        local = full[:, rank * shard : (rank + 1) * shard].clone().requires_grad_(True)
        term, _ = score_centering_term(local, ids, q, group=dist.group.WORLD, vocab_start=rank * shard)
        weights = torch.linspace(0.5, 2.0, n, dtype=torch.float64)
        (weights * term).sum().backward()

        ref = full.clone().requires_grad_(True)
        ref_term, _ = score_centering_term(ref, ids, q)
        (weights * ref_term).sum().backward()
        ok = torch.allclose(term, ref_term, atol=1e-10) and torch.allclose(
            local.grad, ref.grad[:, rank * shard : (rank + 1) * shard], atol=1e-10
        )
        queue.put((rank, bool(ok)))
    finally:
        dist.destroy_process_group()


def test_vocab_parallel_term_matches_unsharded_on_two_gloo_ranks():
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "rdzv")
        procs = [ctx.Process(target=_tp_worker, args=(r, 2, init_file, queue)) for r in range(2)]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=120)
            assert proc.exitcode == 0
    results = dict(queue.get() for _ in range(2))
    assert results == {0: True, 1: True}


def _tok(n, start=0):
    return list(range(start, start + n))


def test_sample_topk_aligns_across_turns_and_tool_tokens():
    sample = Sample()
    ids = torch.arange(6, dtype=torch.int32).reshape(3, 2)
    logp = torch.full((3, 2), -1.0)
    sample.append_response_tokens(None, tokens=_tok(3), log_probs=[-0.1] * 3, topk=(ids, logp))
    sample.append_response_tokens(None, tokens=_tok(2, 10), trainable=False)  # tool output
    sample.append_response_tokens(None, tokens=_tok(1, 20), log_probs=[-0.2], topk=(ids[:1], logp[:1]))
    got_ids, got_logp = sample.rollout_topk()
    assert got_ids.shape == (6, 2) == got_logp.shape
    assert got_ids[:3].tolist() == ids.tolist() and got_ids[5].tolist() == ids[0].tolist()
    assert torch.isneginf(got_logp[3:5]).all() and (got_logp[[0, 1, 2, 5]] == -1.0).all()
    assert sample.response_length == 6


def test_sample_topk_prefix_before_first_payload_is_missing_and_reset_clears():
    sample = Sample()
    sample.append_response_tokens(None, tokens=_tok(2), trainable=False)
    ids, logp = torch.ones((1, 3), dtype=torch.int32), torch.zeros((1, 3))
    sample.append_response_tokens(None, tokens=[5], log_probs=[-0.3], topk=(ids, logp))
    got_ids, got_logp = sample.rollout_topk()
    assert got_ids.shape == (3, 3) and torch.isneginf(got_logp[:2]).all() and got_logp[2].tolist() == [0.0] * 3
    sample.reset_generation_state()
    assert sample.rollout_topk_chunks is None and sample.rollout_topk() is None


def test_sample_without_payload_gets_missing_rows_when_k_is_requested():
    sample = Sample()
    sample.append_response_tokens(None, tokens=_tok(4), log_probs=[-0.1] * 4)
    assert sample.rollout_topk() is None
    ids, logp = sample.rollout_topk(7)
    assert ids.shape == (4, 7) and torch.isneginf(logp).all()


def test_sample_rejects_misaligned_or_changing_topk():
    sample = Sample()
    ids, logp = torch.zeros((2, 3), dtype=torch.int32), torch.zeros((2, 3))
    with pytest.raises(ValueError):
        sample.append_response_tokens(None, tokens=_tok(3), log_probs=[-0.1] * 3, topk=(ids, logp))
    sample = Sample()
    sample.append_response_tokens(None, tokens=_tok(2), log_probs=[-0.1] * 2, topk=(ids, logp))
    with pytest.raises(ValueError):
        sample.append_response_tokens(
            None, tokens=_tok(2), log_probs=[-0.1] * 2, topk=(ids[:, :2], logp[:, :2])
        )


def test_sample_dict_round_trip_keeps_topk():
    sample = Sample()
    ids, logp = torch.arange(4, dtype=torch.int32).reshape(2, 2), torch.zeros((2, 2))
    sample.append_response_tokens(None, tokens=_tok(2), log_probs=[-0.1] * 2, topk=(ids, logp))
    back = Sample.from_dict(sample.to_dict())
    assert torch.equal(back.rollout_topk()[0], ids)


def _rollout_args(**overrides):
    import argparse

    base = dict(
        score_centering=True,
        score_centering_topk=32,
        score_centering_coef=1.0,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_min_p=0.0,
        rollout_presence_penalty=0.0,
        rollout_repetition_penalty=1.0,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_validation_accepts_plain_sampling_and_ignores_disabled():
    from slime.utils.arguments import _validate_score_centering

    _validate_score_centering(_rollout_args())
    _validate_score_centering(_rollout_args(score_centering=False, rollout_top_p=0.9))


@pytest.mark.parametrize(
    "override",
    [
        {"rollout_temperature": 0.7},
        {"rollout_top_p": 0.95},
        {"rollout_top_k": 50},
        {"rollout_min_p": 0.05},
        {"rollout_presence_penalty": 0.5},
        {"rollout_repetition_penalty": 1.1},
    ],
)
def test_validation_rejects_samplers_that_distort_the_logged_distribution(override):
    from slime.utils.arguments import _validate_score_centering

    with pytest.raises(ValueError, match="score-centering"):
        _validate_score_centering(_rollout_args(**override))
