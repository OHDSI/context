import math

import torch
from torch.nn import functional as F

from context.model import _IsolateBadRows, _cast_back_lowp, _is_bool, _is_complex, _is_temporal, _safe_upcast_lowp, safe_clamp


def _check_temperature(temperature) -> float:
    if temperature is None or _is_bool(temperature) or _is_complex(temperature) or _is_temporal(temperature) or getattr(temperature, "ndim", 0) != 0:
        raise ValueError("Softmax temperature must be finite and positive")
    try:
        t = float(temperature)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Softmax temperature must be finite and positive") from error
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Softmax temperature must be finite and positive")
    return t


def _clamp_finite(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Clamp only finite huge values so +/-inf and NaN propagate honestly rather than being silently masked."""
    return torch.where(torch.isfinite(x), safe_clamp(x, lo, hi), x)


def _scale_shifted(shifted: torch.Tensor, temperature: float) -> torch.Tensor:
    max_val = 1e300 if shifted.dtype == torch.float64 else 1e30
    t_floor = 1e-305 if shifted.dtype == torch.float64 else 1e-36
    fmax = float(torch.finfo(shifted.dtype).max)
    fin = torch.isfinite(shifted)
    if temperature < t_floor:
        sat = shifted * 0.0 + torch.sign(shifted.detach()) * max_val
        return torch.where(fin, sat, shifted)
    if temperature > fmax:
        return torch.where(fin, shifted * 0.0, shifted)
    if temperature == 1.0:
        return _clamp_finite(shifted, -max_val, max_val)
    bound = max_val * temperature
    if bound >= fmax:
        return _clamp_finite(shifted / temperature, -max_val, max_val)
    in_range = fin & (shifted.abs() <= bound)
    d_safe = torch.where(in_range, shifted, torch.zeros_like(shifted))
    sat = shifted * 0.0 + torch.sign(shifted.detach()) * max_val
    return torch.where(in_range, d_safe / temperature, torch.where(fin, sat, shifted))


def candidate_loss(distances: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if distances.ndim != 2 or not len(distances) or distances.shape[1] < 2:
        raise ValueError("Expected [positive edges, 1 + negative samples] distances")
    t = _check_temperature(temperature)
    orig_dtype = distances.dtype
    loss = safe_infonce_loss(-_safe_upcast_lowp(distances), temperature=t, reduction="mean")
    return _cast_back_lowp(loss, orig_dtype)


def poincare_embeddings_loss(distances: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    t = _check_temperature(temperature)
    targets = targets.bool()
    if not distances.numel() or not targets.any(dim=-1).all():
        raise ValueError("Every candidate group requires a positive")
    orig_dtype = distances.dtype
    comp = _safe_upcast_lowp(distances)
    half_cap = 1e299 if comp.dtype == torch.float64 else 1e29
    scores = -_clamp_finite(comp, -half_cap, half_cap)
    scores_d = scores.detach()
    is_neg_inf = scores_d == -torch.inf
    is_pos_inf = scores_d == torch.inf
    has_nan = torch.isnan(scores_d).any(dim=-1)
    pos_pinf = (is_pos_inf & targets).any(dim=-1)
    neg_pinf = (is_pos_inf & (~targets)).any(dim=-1)
    all_pos_ninf = (is_neg_inf | (~targets)).all(dim=-1)
    all_neg_ninf = (is_neg_inf | targets).all(dim=-1)
    both_pinf = pos_pinf & neg_pinf & (~has_nan)
    all_ninf = all_pos_ninf & all_neg_ninf & (~has_nan)
    only_pos_pinf = pos_pinf & (~neg_pinf) & (~has_nan)
    only_neg_pinf = (~pos_pinf) & neg_pinf & (~has_nan)
    pos_ninf_only = all_pos_ninf & (~all_neg_ninf) & (~neg_pinf) & (~has_nan)
    bad_row = has_nan | both_pinf | all_ninf | only_pos_pinf | only_neg_pinf | pos_ninf_only
    scores_safe = torch.where(bad_row.unsqueeze(-1), torch.zeros_like(scores), scores)
    is_neg_inf_safe = is_neg_inf & (~bad_row.unsqueeze(-1))
    is_inf_safe = (is_neg_inf | is_pos_inf) & (~bad_row.unsqueeze(-1))
    has_finite = (~is_inf_safe).any(dim=-1, keepdim=True)
    finite_max = torch.where(is_inf_safe, torch.full_like(scores_safe, -half_cap), scores_safe).max(dim=-1, keepdim=True).values.detach()
    shift_ref = torch.where(has_finite, finite_max, torch.zeros_like(finite_max))
    shifted = scores_safe - shift_ref
    logits = _scale_shifted(torch.where(is_inf_safe, torch.zeros_like(shifted), shifted), t)
    logits = logits.masked_fill(is_neg_inf_safe, -torch.inf)
    positive = logits.masked_fill(~targets, -torch.inf)
    per_row_clean = torch.logsumexp(logits, dim=-1) - torch.logsumexp(positive, dim=-1)
    bad_val = torch.where(
        only_pos_pinf,
        torch.zeros_like(per_row_clean),
        torch.where(
            only_neg_pinf | pos_ninf_only,
            torch.full_like(per_row_clean, torch.inf),
            torch.full_like(per_row_clean, torch.nan),
        ),
    )
    nan_grad = has_nan | both_pinf | all_ninf
    per_row = _IsolateBadRows.apply(per_row_clean, bad_val, bad_row, nan_grad, True, comp)
    return _cast_back_lowp(per_row.mean(), orig_dtype)


def poincare_original_loss(distances: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    targets = targets.bool()
    if not targets.any() or targets.all():
        raise ValueError("Positive and negative targets are required")
    orig_dtype = distances.dtype
    comp = _safe_upcast_lowp(distances)
    cap = 1e290 if comp.dtype == torch.float64 else 1e25
    comp = _clamp_finite(comp, -cap, cap)
    loss = (F.softplus(comp[targets]).mean() + F.softplus(-comp[~targets]).mean()) / 2
    return _cast_back_lowp(loss, orig_dtype)


def safe_infonce_loss(
    scores: torch.Tensor,
    temperature: float = 1.0,
    bad_neg: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Overflow-safe InfoNCE cross-entropy (positive at column 0) with exact -inf/+inf semantics and bad-row isolation."""
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction {reduction!r}")
    if scores.ndim != 2 or scores.shape[1] < 1:
        raise ValueError("Expected 2-D [batch, 1 + negatives] scores")
    t = _check_temperature(temperature)
    comp = _safe_upcast_lowp(scores)
    half_cap = 1e299 if comp.dtype == torch.float64 else 1e29
    comp = _clamp_finite(comp, -half_cap, half_cap)
    if bad_neg is not None:
        neg_scores = comp[:, 1:].masked_fill(bad_neg, -torch.inf)
        comp = torch.cat([comp[:, :1], neg_scores], dim=1)
    comp_d = comp.detach()
    is_neg_inf = comp_d == -torch.inf
    is_pos_inf = comp_d == torch.inf
    has_nan = torch.isnan(comp_d).any(dim=-1)
    pos_pinf = is_pos_inf[:, 0]
    any_neg_pinf = is_pos_inf[:, 1:].any(dim=-1) if comp_d.shape[1] > 1 else torch.zeros_like(pos_pinf)
    all_neg_inf = is_neg_inf.all(dim=-1) & (~has_nan)
    pos_ninf_only = is_neg_inf[:, 0] & (~all_neg_inf) & (~any_neg_pinf) & (~has_nan)
    only_pos_pinf = pos_pinf & (~any_neg_pinf) & (~has_nan)
    only_neg_pinf = (~pos_pinf) & any_neg_pinf & (~has_nan)
    both_pinf = pos_pinf & any_neg_pinf & (~has_nan)
    bad_row = has_nan | only_pos_pinf | only_neg_pinf | both_pinf | all_neg_inf | pos_ninf_only
    comp_safe = torch.where(bad_row.unsqueeze(-1), torch.zeros_like(comp), comp)
    is_neg_inf_safe = is_neg_inf & (~bad_row.unsqueeze(-1))
    is_inf_safe = (is_neg_inf | is_pos_inf) & (~bad_row.unsqueeze(-1))
    has_finite = (~is_inf_safe).any(dim=-1, keepdim=True)
    finite_max = torch.where(is_inf_safe, torch.full_like(comp_safe, -half_cap), comp_safe).max(dim=-1, keepdim=True).values.detach()
    shift_ref = torch.where(has_finite, finite_max, torch.zeros_like(finite_max))
    shifted = comp_safe - shift_ref
    scaled = _scale_shifted(torch.where(is_inf_safe, torch.zeros_like(shifted), shifted), t)
    scaled = scaled.masked_fill(is_neg_inf_safe, -torch.inf)
    per_row_clean = F.cross_entropy(scaled, torch.zeros(len(comp_safe), dtype=torch.long, device=comp_safe.device), reduction="none")
    bad_val = torch.where(
        only_pos_pinf,
        torch.zeros_like(per_row_clean),
        torch.where(
            only_neg_pinf | pos_ninf_only,
            torch.full_like(per_row_clean, torch.inf),
            torch.full_like(per_row_clean, torch.nan),
        ),
    )
    nan_grad = has_nan | both_pinf | all_neg_inf
    per_row = _IsolateBadRows.apply(per_row_clean, bad_val, bad_row, nan_grad, True, comp)
    if reduction == "none":
        return per_row
    if per_row.numel() == 0:
        # Guard empty reduction on MPS where Tensor.mean() on 0 elements reads uninitialized pool memory
        zero = per_row.sum()
        return zero if reduction == "sum" else (zero + float("nan"))
    if reduction == "sum":
        return per_row.sum()
    return per_row.mean()
