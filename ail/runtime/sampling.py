"""Deterministic host token sampling helpers for AIL S0 runtime (P3)."""

from __future__ import annotations

import torch

from ail.contracts.backend import HostArray
from ail.contracts.errors import BackendError
from ail.contracts.runtime import SamplingParams


def _extract_last_logits_1d(logits: HostArray) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(logits)
    if logits.ndim == 2:
        vec = logits[-1]
    elif logits.ndim == 1:
        vec = logits
    else:
        raise BackendError(f"Expected 1D or 2D logits tensor, got shape {tuple(logits.shape)}")
    vec_f32 = vec.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(vec_f32).all().item()):
        bad_count = int((~torch.isfinite(vec_f32)).sum().item())
        raise BackendError(f"Non-finite logits detected during sampling (count={bad_count})")
    return vec_f32


def sample_next_token(
    logits: HostArray,
    params: SamplingParams,
    *,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token ID from step logits under validated `SamplingParams`."""
    vec = _extract_last_logits_1d(logits)
    if params.temperature == 0.0:
        return int(torch.argmax(vec).item())

    scaled = vec / float(params.temperature)
    if 0 < params.top_k < int(scaled.numel()):
        top_vals, _ = torch.topk(scaled, k=params.top_k)
        cutoff = top_vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)

    if params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cumulative - sorted_probs) > float(params.top_p)
        remove_mask[0] = False
        filtered_sorted = torch.where(
            remove_mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits
        )
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(0, sorted_idx, filtered_sorted)

    probs = torch.softmax(scaled, dim=-1)
    chosen = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(chosen.item())


__all__ = ["sample_next_token"]
