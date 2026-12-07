import math

import torch
from torch.nn import functional as F


def _check_temperature(temperature) -> float:
    if isinstance(temperature, bool) or temperature is None:
        raise ValueError("Softmax temperature must be finite and positive")
    t = float(temperature)
    if not math.isfinite(t) or t <= 0:
        raise ValueError("Softmax temperature must be finite and positive")
    return t


def _scale_distances(distances: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 1.0:
        return distances
    scaled = distances / temperature
    max_val = 1e300 if distances.dtype == torch.float64 else 1e30
    return scaled.clamp(min=-max_val, max=max_val)


def candidate_loss(distances: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if distances.ndim != 2 or not len(distances) or distances.shape[1] < 2:
        raise ValueError("Expected [positive edges, 1 + negative samples] distances")
    t = _check_temperature(temperature)
    scaled = _scale_distances(distances, t)
    return torch.logsumexp(scaled[:, :1] - scaled, dim=-1).mean()


def poincare_embeddings_loss(distances: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    t = _check_temperature(temperature)
    targets = targets.bool()
    if not distances.numel() or not targets.any(dim=-1).all():
        raise ValueError("Every candidate group requires a positive")
    logits = -_scale_distances(distances, t)
    offset = logits.max(dim=-1, keepdim=True).values
    logits = logits - offset
    positive = logits.masked_fill(~targets, -torch.inf)
    return (torch.logsumexp(logits, dim=-1) - torch.logsumexp(positive, dim=-1)).mean()


def poincare_original_loss(distances: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.shape != distances.shape:
        raise ValueError("Targets and distances must have matching shapes")
    targets = targets.bool()
    if not targets.any() or targets.all():
        raise ValueError("Positive and negative targets are required")
    return (F.softplus(distances[targets]).mean() + F.softplus(-distances[~targets]).mean()) / 2
