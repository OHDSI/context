import math

import torch
from torch.nn import functional as F


def _check_temperature(temperature) -> float:
    if isinstance(temperature, bool) or type(temperature).__name__ == "bool_" or temperature is None:
        raise ValueError("Softmax temperature must be finite and positive")
    try:
        t = float(temperature)
    except (TypeError, ValueError) as error:
        raise ValueError("Softmax temperature must be finite and positive") from error
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Softmax temperature must be finite and positive")
    return t


def _scale_distances(distances: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 1.0:
        return distances
    max_val = 1e300 if distances.dtype == torch.float64 else 1e30
    t_floor = 1e-305 if distances.dtype == torch.float64 else 1e-36
    fmax = float(torch.finfo(distances.dtype).max)
    if temperature < t_floor:
        return distances * 0.0 + torch.sign(distances.detach()) * max_val
    if temperature > fmax:
        return distances * 0.0
    bound = max_val * temperature
    if bound >= fmax:
        return distances / temperature
    in_range = distances.abs() <= bound
    d_safe = torch.where(in_range, distances, torch.zeros_like(distances))
    return torch.where(in_range, d_safe / temperature, torch.sign(distances) * max_val)


def candidate_loss(distances: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if distances.ndim != 2 or not len(distances) or distances.shape[1] < 2:
        raise ValueError("Expected [positive edges, 1 + negative samples] distances")
    t = _check_temperature(temperature)
    orig_dtype = distances.dtype
    comp = distances.float() if orig_dtype in (torch.float16, torch.bfloat16) else distances
    scaled = _scale_distances(comp, t)
    loss = torch.logsumexp(scaled[:, :1] - scaled, dim=-1).mean()
    if orig_dtype == torch.float16:
        fmax = float(torch.finfo(orig_dtype).max)
        loss = torch.minimum(torch.maximum(loss, loss.new_tensor(-fmax)), loss.new_tensor(fmax))
    return loss.to(orig_dtype) if loss.dtype != orig_dtype else loss


def poincare_embeddings_loss(distances: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    t = _check_temperature(temperature)
    targets = targets.bool()
    if not distances.numel() or not targets.any(dim=-1).all():
        raise ValueError("Every candidate group requires a positive")
    orig_dtype = distances.dtype
    comp = distances.float() if orig_dtype in (torch.float16, torch.bfloat16) else distances
    logits = -_scale_distances(comp, t)
    offset = logits.max(dim=-1, keepdim=True).values
    logits = logits - offset
    positive = logits.masked_fill(~targets, -torch.inf)
    loss = (torch.logsumexp(logits, dim=-1) - torch.logsumexp(positive, dim=-1)).mean()
    if orig_dtype == torch.float16:
        fmax = float(torch.finfo(orig_dtype).max)
        loss = torch.minimum(torch.maximum(loss, loss.new_tensor(-fmax)), loss.new_tensor(fmax))
    return loss.to(orig_dtype) if loss.dtype != orig_dtype else loss


def poincare_original_loss(distances: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    targets = targets.bool()
    if not targets.any() or targets.all():
        raise ValueError("Positive and negative targets are required")
    return (F.softplus(distances[targets]).mean() + F.softplus(-distances[~targets]).mean()) / 2
