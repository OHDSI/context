import math

import torch
from torch.nn import functional as F

from context.model import _cast_back_lowp, _is_bool, _is_complex, _safe_upcast_lowp, safe_clamp


def _check_temperature(temperature) -> float:
    if temperature is None or _is_bool(temperature) or _is_complex(temperature) or getattr(temperature, "ndim", 0) != 0:
        raise ValueError("Softmax temperature must be finite and positive")
    try:
        t = float(temperature)
    except (TypeError, ValueError) as error:
        raise ValueError("Softmax temperature must be finite and positive") from error
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Softmax temperature must be finite and positive")
    return t


def _scale_shifted(shifted: torch.Tensor, temperature: float) -> torch.Tensor:
    max_val = 1e300 if shifted.dtype == torch.float64 else 1e30
    t_floor = 1e-305 if shifted.dtype == torch.float64 else 1e-36
    fmax = float(torch.finfo(shifted.dtype).max)
    if temperature < t_floor:
        return shifted * 0.0 + torch.sign(shifted.detach()) * max_val
    if temperature > fmax:
        return shifted * 0.0
    if temperature == 1.0:
        return safe_clamp(shifted, -max_val, max_val)
    bound = max_val * temperature
    if bound >= fmax:
        return safe_clamp(shifted / temperature, -max_val, max_val)
    in_range = shifted.abs() <= bound
    d_safe = torch.where(in_range, shifted, torch.zeros_like(shifted))
    return torch.where(in_range, d_safe / temperature, shifted * 0.0 + torch.sign(shifted.detach()) * max_val)


def candidate_loss(distances: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if distances.ndim != 2 or not len(distances) or distances.shape[1] < 2:
        raise ValueError("Expected [positive edges, 1 + negative samples] distances")
    t = _check_temperature(temperature)
    orig_dtype = distances.dtype
    comp = _safe_upcast_lowp(distances)
    half_cap = 1e299 if comp.dtype == torch.float64 else 1e29
    comp = safe_clamp(comp, -half_cap, half_cap)
    diff = comp[:, :1] - comp
    scaled = _scale_shifted(diff, t)
    loss = torch.logsumexp(scaled, dim=-1).mean()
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
    comp = safe_clamp(comp, -half_cap, half_cap)
    offset = comp.min(dim=-1, keepdim=True).values
    logits = _scale_shifted(offset - comp, t)
    positive = logits.masked_fill(~targets, -torch.inf)
    loss = (torch.logsumexp(logits, dim=-1) - torch.logsumexp(positive, dim=-1)).mean()
    return _cast_back_lowp(loss, orig_dtype)


def poincare_original_loss(distances: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    targets = targets.bool()
    if not targets.any() or targets.all():
        raise ValueError("Positive and negative targets are required")
    orig_dtype = distances.dtype
    comp = _safe_upcast_lowp(distances)
    cap = 1e290 if comp.dtype == torch.float64 else 1e25
    comp = safe_clamp(comp, -cap, cap)
    loss = (F.softplus(comp[targets]).mean() + F.softplus(-comp[~targets]).mean()) / 2
    return _cast_back_lowp(loss, orig_dtype)
