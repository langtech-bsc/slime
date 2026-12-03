"""Score centering for off-policy (asynchronous / mismatched-sampler) policy gradients.

Marek & Ryabinin, "Score Centering Stabilizes Off-policy Reinforcement Learning"
(arXiv 2609.20807).  With the trainer ``p`` and the sampler ``q`` at one prefix, the score
of token ``v`` is ``s_v = grad log p_v``.  The policy gradient ``E_q[A * s_y]`` only loses the
baseline's contribution when ``E_q[s] = 0``, which holds on-policy (``q = p``) but not when ``q``
is a stale or numerically different copy of ``p``.  Subtracting the sampler's expected score
``s_bar = sum_v q_v s_v`` from each sampled token's score restores it.

Computing ``s_bar`` exactly needs the whole vocabulary.  Following the paper, the sampler ships
its top-k log-probs (ids + values) and the tail is modelled as ``q_v ~ rho * p_v`` with
``rho = (1 - sum_head q) / (1 - sum_head p)``.  Because ``sum_V p_v s_v = 0``::

    s_bar ~ sum_{v in head} (q_v - rho * p_v) * s_v

so the correction is a loss term ``A * sum_{v in head} sg[q_v - rho * p_v] * log p_v`` added to the
usual per-token policy-gradient loss ``-A * log p_y``  (paper Eq. 8; the NeMo RL guide writes the
same ``L = L_base + A * C``).  Only ``log p_v`` carries gradient.

This module holds the math and the vocabulary-parallel autograd function.  It imports only torch
so the weights can be unit-tested on CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist

# Marks a head slot or a whole position without sampler data (tool/env tokens, prompt rows,
# samples whose generator did not ship top-k).  exp(-inf) = 0, so such a row has zero head mass
# and gets no correction.
MISSING_LOGPROB = float("-inf")


def requested_topk(args: Any) -> int | None:
    """``--score-centering-topk`` when score centering is on, else ``None`` (nothing extra is requested)."""
    if not getattr(args, "score_centering", False):
        return None
    return int(args.score_centering_topk)


def topk_from_output_top_logprobs(
    items: Sequence[Any] | None,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn SGLang ``meta_info["output_top_logprobs"]`` into ``(ids [n, k] int32, logp [n, k] float32)``.

    Each item is a list of ``[logprob, token_id, text|None]`` per generated token (``None`` when the
    engine had nothing for that position).  Short or missing rows are padded with
    ``(id 0, -inf)``.
    """
    n = len(items or ())
    ids = torch.zeros((n, k), dtype=torch.int32)
    logp = torch.full((n, k), MISSING_LOGPROB, dtype=torch.float32)
    for i, row in enumerate(items or ()):
        if not row:
            continue
        row = row[:k]
        logp[i, : len(row)] = torch.tensor([float(entry[0]) for entry in row], dtype=torch.float32)
        ids[i, : len(row)] = torch.tensor([int(entry[1]) for entry in row], dtype=torch.int32)
    return ids, logp


def missing_topk(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows without sampler data: ``(zeros int32 [n, k], -inf float32 [n, k])``."""
    return (
        torch.zeros((n, k), dtype=torch.int32),
        torch.full((n, k), MISSING_LOGPROB, dtype=torch.float32),
    )


def centering_weights(
    sampler_logp: torch.Tensor,
    trainer_logp: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Head weights ``w = q - rho * p`` of the centering term (all detached).

    Args:
        sampler_logp: ``[..., K]`` sampler log-probs of the head ids (``-inf`` where missing).
        trainer_logp: ``[..., K]`` trainer log-probs at the same ids, normalised over the whole vocabulary.
        eps: floor of the trainer's tail mass in ``rho``.

    Returns:
        ``(w [..., K], rho [...], valid [...])``.  ``valid`` is False where the sampler head has zero
        mass; ``w`` is zero there.
    """
    q = sampler_logp.detach().exp()
    p = trainer_logp.detach().exp()
    q_mass = q.sum(-1)
    p_mass = p.sum(-1)
    valid = q_mass > 0
    rho = (1.0 - q_mass).clamp_min(0.0) / (1.0 - p_mass).clamp_min(eps)
    w = q - rho.unsqueeze(-1) * p
    w = torch.where(valid.unsqueeze(-1), w, torch.zeros_like(w))
    return w, rho, valid


class _VocabParallelTopkLogProbs(torch.autograd.Function):
    """``log softmax(logits)`` at ``K`` ids per row, for vocab-parallel logits.

    ``logits`` is ``[N, V_local]`` fp32 (this rank's vocabulary shard), ``ids`` ``[N, K]`` int64
    global vocabulary ids.  Forward does the max / sum-exp / gather with one all-reduce each.
    Backward is ``sum_k g_k * (onehot(id_k) - p)`` for the local shard, which needs no communication
    because every TP rank holds the same upstream gradient (same convention as Megatron's
    vocab-parallel cross entropy).
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, ids: torch.Tensor, group, vocab_start: int):
        vocab_local = logits.size(-1)
        row_max = logits.max(dim=-1).values
        if group is not None:
            dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=group)
        sum_exp = (logits - row_max.unsqueeze(-1)).exp().sum(dim=-1)
        local_ids = ids - vocab_start
        on_shard = (local_ids >= 0) & (local_ids < vocab_local)
        local_ids = local_ids.clamp(0, vocab_local - 1)
        picked = logits.gather(1, local_ids).masked_fill(~on_shard, 0.0)
        if group is not None:
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=group)
            dist.all_reduce(picked, op=dist.ReduceOp.SUM, group=group)
        lse = row_max + sum_exp.log()
        ctx.save_for_backward(logits, local_ids, on_shard, lse)
        return picked - lse.unsqueeze(-1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        logits, local_ids, on_shard, lse = ctx.saved_tensors
        grad = (logits - lse.unsqueeze(-1)).exp_()
        grad.mul_(-grad_out.sum(dim=-1, keepdim=True))
        grad.scatter_add_(1, local_ids, grad_out.masked_fill(~on_shard, 0.0))
        return grad, None, None, None


def topk_log_probs(
    logits: torch.Tensor,
    ids: torch.Tensor,
    group=None,
    vocab_start: int = 0,
) -> torch.Tensor:
    """Differentiable ``log softmax(logits)[ids]`` for vocab-parallel (or full, ``group=None``) logits."""
    return _VocabParallelTopkLogProbs.apply(logits, ids.long(), group, vocab_start)


def score_centering_term(
    logits: torch.Tensor,
    ids: torch.Tensor,
    sampler_logp: torch.Tensor,
    *,
    group=None,
    vocab_start: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-row correction ``C = sum_k sg[q_k - rho * p_k] * log p_k`` and detached diagnostics.

    The loss adds ``A * C`` per response token.  Rows without sampler data return 0.
    """
    trainer_logp = topk_log_probs(logits, ids, group, vocab_start)
    w, rho, valid = centering_weights(sampler_logp, trainer_logp, eps=eps)
    term = (w * trainer_logp).sum(dim=-1)
    with torch.no_grad():
        # Zero on rows without sampler data, so token means of these stats are "per loss token";
        # divide by the coverage (mean of ``valid``) for the per-covered-token value.
        zero = torch.zeros_like(rho)
        stats = {
            "valid": valid,
            "rho": torch.where(valid, rho, zero),
            "sampler_head_mass": sampler_logp.exp().sum(-1),
            "trainer_head_mass": torch.where(valid, trainer_logp.detach().exp().sum(-1), zero),
        }
    return term, stats


def chunked_score_centering_terms(
    logits_chunks: Sequence[torch.Tensor],
    ids: torch.Tensor,
    sampler_logp: torch.Tensor,
    *,
    group=None,
    vocab_start: int = 0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``score_centering_term`` over row chunks of one logits tensor, skipping chunks with no sampler data.

    ``logits_chunks`` must be views produced by ``logits.chunk`` (the same ones the caller feeds to the
    ordinary log-prob), so autograd merges both consumers per chunk and the dense ``[T, V_local]``
    gradient is allocated once.  Returns ``(term [T], stats)``.
    """
    terms, valids, rhos, q_masses, p_masses = [], [], [], [], []
    start = 0
    for chunk in logits_chunks:
        n = chunk.size(0)
        q_chunk = sampler_logp[start : start + n]
        has_data = bool((q_chunk > float("-inf")).any())
        if has_data:
            term, stats = score_centering_term(
                chunk, ids[start : start + n], q_chunk, group=group, vocab_start=vocab_start, eps=eps
            )
            valids.append(stats["valid"])
            rhos.append(stats["rho"])
            q_masses.append(stats["sampler_head_mass"])
            p_masses.append(stats["trainer_head_mass"])
        else:
            term = chunk.new_zeros((n,))
            zero = chunk.new_zeros((n,))
            valids.append(torch.zeros((n,), dtype=torch.bool, device=chunk.device))
            rhos.append(zero)
            q_masses.append(zero)
            p_masses.append(zero)
        terms.append(term)
        start += n
    if not terms:
        empty = logits_chunks[0].new_zeros((0,)) if logits_chunks else sampler_logp.new_zeros((0,))
        return empty, {
            "valid": empty.bool(),
            "rho": empty,
            "sampler_head_mass": empty,
            "trainer_head_mass": empty,
        }
    return torch.cat(terms, dim=0), {
        "valid": torch.cat(valids, dim=0),
        "rho": torch.cat(rhos, dim=0),
        "sampler_head_mass": torch.cat(q_masses, dim=0),
        "trainer_head_mass": torch.cat(p_masses, dim=0),
    }
