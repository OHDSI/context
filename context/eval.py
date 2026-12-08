from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math

import numpy as np
import torch

from context.methods import normalize_geometry
from context.model import (
    SUPPORTED_GEOMETRIES,
    _cast_back_lowp,
    _check_curvature,
    _comp_dtype,
    _is_bool,
    _is_complex,
    _is_temporal,
    _mul_by_pos_float_safe,
    _safe_upcast_lowp,
    lorentz_logmap0,
    pairwise_distance,
    poincare_logmap0,
    validate_product_spec,
)
from context.retrieval import query_rows, rank_neighbors


def _check_points(points, curvature, *, geometry=None, has_radius_column=False):
    if points.is_complex() or points.dtype == torch.bool:
        raise ValueError(f"Expected real numeric embedding coordinates, got dtype {points.dtype}")
    if points.ndim != 2 or not torch.isfinite(points).all():
        raise ValueError("Expected a finite matrix of embedding coordinates")
    g = normalize_geometry(geometry) if geometry is not None else ("hyperbolic" if curvature is not None else "euclidean")
    if has_radius_column:
        if points.shape[1] < 2:
            raise ValueError("Disk representation requires at least 2 columns (center + radius)")
        if (points[:, -1] <= 0).any():
            raise ValueError("Disk radii must be strictly positive")
        coords = points[:, :-1]
    else:
        coords = points
    if g == "hyperbolic" and curvature is not None:
        c = _check_curvature(curvature)
        if coords.shape[0] > 0 and coords.shape[1] > 0:
            # Cancellation-free, Metal-FTZ-free exact float64 open-ball check (identical CPU & MPS results)
            coords_f = coords.detach().cpu().double()
            scale = coords_f.abs().amax(dim=-1)
            nonzero = scale > 0
            if nonzero.any():
                nz_coords = coords_f[nonzero]
                nz_scale = scale[nonzero]
                n_s_sq = (nz_coords / nz_scale.unsqueeze(-1)).square().sum(dim=-1)
                log_r2 = math.log(c) + 2.0 * torch.log(nz_scale) + torch.log(n_s_sq)
                far_out = log_r2 > 1.0
                near = (log_r2 >= -1.0) & (~far_out)
                if near.any():
                    c_m, c_e = math.frexp(c)
                    k_half = c_e // 2
                    rem_c = math.ldexp(c_m, c_e - 2 * k_half)
                    sc_near = torch.ldexp(nz_scale[near], torch.tensor(k_half, dtype=torch.int64))
                    near_out = ((sc_near * sc_near) * rem_c * n_s_sq[near]) >= 1.0
                    outside = far_out.any() or near_out.any()
                else:
                    outside = far_out.any()
                if outside:
                    raise ValueError("Coordinates lie outside the open Poincaré ball")
    elif g == "lorentz" and curvature is not None:
        _check_curvature(curvature)


def hyperbolic_distance(u, v, c=1.0, eps=1e-5, *, geometry="hyperbolic"):
    """Return pairwise hyperbolic distances (Poincaré ball or Lorentz hyperboloid) for curvature -c."""
    del eps
    g = normalize_geometry(geometry)
    if g not in ("hyperbolic", "lorentz"):
        raise ValueError(f"hyperbolic_distance supports poincare/hyperbolic or lorentz geometry, got {geometry!r}")
    _check_points(u, c, geometry=g)
    _check_points(v, c, geometry=g)
    return pairwise_distance(u, v, c, geometry=g)


def to_linear_features(embeddings: torch.Tensor | dict, geometry: str | None = None, curvature: float | None = None,
                       metadata: dict | None = None) -> torch.Tensor:
    """Map any supported embedding geometry (or loaded artifact dict) cleanly into Euclidean/tangent features."""
    if isinstance(embeddings, dict):
        meta = {**(embeddings.get("metadata") or {}), **(metadata or {})}
        if geometry is None:
            geometry = meta.get("geometry") or embeddings.get("geometry", "euclidean")
        if curvature is None:
            curvature = meta.get("effective_curvature_magnitude")
            if curvature is None:
                curvature = embeddings.get("curvature")
        embeddings = embeddings["embeddings"]
    else:
        meta = metadata or {}
    g = normalize_geometry(geometry or "euclidean")
    if g not in SUPPORTED_GEOMETRIES:
        raise ValueError(f"Unsupported embedding geometry {geometry!r}")
    raw_c = curvature
    if raw_c is None and "effective_curvature_magnitude" in meta:
        raw_c = meta["effective_curvature_magnitude"]
    if g in ("hyperbolic", "lorentz"):
        c = _check_curvature(1.0 if raw_c is None else raw_c)
    elif raw_c is not None and _is_bool(raw_c):
        raise ValueError("Curvature magnitude cannot be bool")
    else:
        c = 1.0
    has_radius = meta.get("representation_format") == "disk_center_plus_radius"
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2 or embeddings.is_complex() or embeddings.dtype == torch.bool:
        raise ValueError("Expected a 2-D real numeric embedding tensor")
    if has_radius and embeddings.shape[1] < 2:
        raise ValueError("Disk representation requires at least 2 columns (center + radius)")
    centers, radii = (embeddings[:, :-1], embeddings[:, -1:]) if has_radius else (embeddings, None)
    if g == "hyperbolic":
        proj = poincare_logmap0(centers, curvature=c)
    elif g == "lorentz":
        proj = lorentz_logmap0(centers, curvature=c)
    elif g == "product":
        slices = meta.get("block_slices")
        geoms = meta.get("block_geoms")
        curvs = meta.get("block_curvatures")
        if "block_weights" in meta and meta["block_weights"] is not None:
            weights = meta["block_weights"]
        elif isinstance(slices, (list, tuple)):
            weights = [1.0] * len(slices)
        else:
            weights = None
        if not (slices and geoms and curvs is not None and weights is not None):
            raise ValueError("Product geometry requires block_slices, block_geoms, and block_curvatures in metadata")
        slices, geoms, curvs, weights = validate_product_spec(slices, geoms, curvs, weights, centers.shape[1])
        parts = []
        for (s, e), bg_n, bc, w_f in zip(slices, geoms, curvs, weights):
            blk = centers[:, s:e]
            orig_dt = blk.dtype
            comp_dt = _comp_dtype(orig_dt)
            blk_c = _safe_upcast_lowp(blk).to(comp_dt)
            if bg_n == "hyperbolic":
                part_c = poincare_logmap0(blk_c, curvature=bc)
            elif bg_n == "lorentz":
                part_c = lorentz_logmap0(blk_c, curvature=bc)
            else:
                part_c = blk_c
            if w_f != 1.0:
                part_c = _mul_by_pos_float_safe(part_c, math.sqrt(w_f))
            parts.append(_cast_back_lowp(part_c, orig_dt))
        proj = torch.cat(parts, dim=-1)
    else:
        ds_raw = meta.get("distance_scale", 1.0)
        if ds_raw is None:
            ds_f = 1.0
        else:
            if _is_bool(ds_raw) or _is_complex(ds_raw) or _is_temporal(ds_raw) or getattr(ds_raw, "ndim", 0) != 0:
                raise ValueError("Euclidean distance_scale must be finite and positive")
            try:
                ds_f = float(ds_raw)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Euclidean distance_scale must be finite and positive") from error
            if not math.isfinite(ds_f) or ds_f <= 0.0:
                raise ValueError("Euclidean distance_scale must be finite and positive")
        if ds_f == 1.0:
            proj = centers
        else:
            orig_dt = centers.dtype
            comp_dt = _comp_dtype(orig_dt)
            proj = _cast_back_lowp(_mul_by_pos_float_safe(_safe_upcast_lowp(centers).to(comp_dt), ds_f), orig_dt)
    return torch.cat([proj, radii], dim=-1) if radii is not None else proj


def effective_rank(embeddings: torch.Tensor) -> tuple[float, float]:
    """Return Roy & Vetterli (2007) effective rank and normalized ratio (erank / dim) in [0, 1]."""
    if embeddings.is_complex() or embeddings.dtype == torch.bool:
        raise ValueError(f"Expected real numeric embedding coordinates, got dtype {embeddings.dtype}")
    if embeddings.ndim != 2 or embeddings.shape[0] < 2 or embeddings.shape[1] == 0:
        return 0.0, 0.0
    x = embeddings.detach().cpu().to(dtype=torch.float64)
    pre = float(x.abs().max().item())
    if not math.isfinite(pre) or pre == 0.0:
        return 0.0, 0.0
    x = x / pre
    x = x - x.mean(dim=0, keepdim=True)
    scale = float(x.abs().max().item())
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0, 0.0
    sv = torch.linalg.svdvals(x / scale)
    total = float(sv.sum().item())
    if not math.isfinite(total) or total <= 1e-15:
        return 0.0, 0.0
    p = (sv / total).clamp(min=1e-15)
    erank = math.exp(float(-(p * torch.log(p)).sum().item()))
    return erank, erank / max(1, x.shape[1])


def collision_rate(embeddings: torch.Tensor, decimals: int = 4) -> float:
    """Return fraction of nodes sharing an identical rounded coordinate vector."""
    if _is_bool(decimals) or isinstance(decimals, (np.timedelta64, np.datetime64)) or not isinstance(decimals, (int, np.integer)):
        raise ValueError("decimals must be an integer")
    decimals = int(decimals)
    t = embeddings.detach().cpu()
    if t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"Expected real numeric embedding coordinates, got dtype {t.dtype}")
    if t.ndim != 2:
        raise ValueError("Expected a 2-D embedding matrix")
    if len(t) == 0:
        return 0.0
    if t.shape[1] == 0:
        return 1.0 if len(t) > 1 else 0.0
    raw = t.double().numpy() if t.is_floating_point() else t.numpy()
    if np.issubdtype(raw.dtype, np.floating):
        if decimals > 0:
            arr = raw.copy()
            if decimals <= 22:
                # 10**decimals is bit-exact in float64; values >= 2^54 / 10^d satisfy ULP > 2*10^(-d) so round(v, d) == v
                scale = 10.0 ** decimals
                limit = (2.0 ** 54) / scale
                need_round = np.isfinite(raw) & (np.abs(raw) < limit)
                if need_round.any():
                    vals = raw[need_round]
                    scaled = vals * scale
                    frac = scaled - np.floor(scaled)
                    near_tie = (np.abs(scaled) >= (2.0 ** 44)) | (np.abs(frac - 0.5) <= 0.004)
                    rounded = np.round(vals, decimals=decimals)
                    if near_tie.any():
                        rounded[near_tie] = np.fromiter(
                            (round(float(v), decimals) for v in vals[near_tie]),
                            dtype=np.float64,
                            count=int(near_tie.sum()),
                        )
                    arr[need_round] = rounded
            elif decimals <= 324:
                # Only tiny values |x| < 2^54 * 10^(-d) can round differently from themselves; CPython float.__round__ uses exact dtoa
                if decimals <= 300:
                    limit = (2.0 ** 54) * (10.0 ** (-decimals))
                else:
                    s1 = 10.0 ** 150
                    s2 = 10.0 ** (decimals - 150)
                    limit = ((2.0 ** 54) / s1) / s2
                need_round = np.isfinite(raw) & (np.abs(raw) < limit)
                if need_round.any():
                    vals = raw[need_round]
                    arr[need_round] = np.fromiter(
                        (round(float(v), decimals) for v in vals),
                        dtype=np.float64,
                        count=len(vals),
                    )
        elif decimals < 0:
            neg_d = -decimals
            if neg_d >= 309:
                arr = np.where(np.isfinite(raw), 0.0, raw)
            elif neg_d >= 293:
                # Every finite float64 has |v| / 10^neg_d < 2^53, so integer quotients fit bit-exactly in float64 without overflow
                arr = raw.copy()
                fin = np.isfinite(raw)
                if fin.any():
                    vals = raw[fin]
                    with localcontext() as ctx:
                        ctx.prec = 64
                        arr[fin] = np.fromiter(
                            (float(Decimal.from_float(float(v)).scaleb(decimals).to_integral_value(rounding=ROUND_HALF_EVEN)) for v in vals),
                            dtype=np.float64,
                            count=len(vals),
                        )
            else:
                arr = raw.copy()
                step = 10.0 ** neg_d
                limit = (2.0 ** (53 if neg_d == 292 else 54)) * step
                need_round = np.isfinite(raw) & (np.abs(raw) < limit)
                if need_round.any():
                    vals = raw[need_round]
                    if neg_d <= 22:
                        scaled = vals / step
                        frac = scaled - np.floor(scaled)
                        near_tie = (np.abs(scaled) >= (2.0 ** 44)) | (np.abs(frac - 0.5) <= 0.004)
                        rounded = np.round(vals, decimals=decimals)
                        if near_tie.any():
                            rounded[near_tie] = np.fromiter(
                                (round(float(v), decimals) for v in vals[near_tie]),
                                dtype=np.float64,
                                count=int(near_tie.sum()),
                            )
                        arr[need_round] = rounded
                    else:
                        arr[need_round] = np.fromiter(
                            (round(float(v), decimals) for v in vals),
                            dtype=np.float64,
                            count=len(vals),
                        )
        else:
            arr = np.round(raw, decimals=0)
    else:
        if decimals >= 0:
            arr = raw.copy()
        else:
            neg_d = -decimals
            if neg_d >= 20:
                arr = np.zeros_like(raw)
            else:
                # Exact integer round-to-even without float64 precision loss above 2^53
                step = 10 ** neg_d
                half = step // 2
                raw_obj = raw.astype(object)
                arr = np.empty_like(raw)
                for idx in np.ndindex(raw.shape):
                    val = int(raw_obj[idx])
                    q, rem = divmod(abs(val), step)
                    if rem > half or (rem == half and (q & 1)):
                        q += 1
                    arr[idx] = -q if val < 0 else q
    if np.issubdtype(arr.dtype, np.floating):
        arr[np.isnan(arr)] = np.nan
    arr[arr == 0] = 0.0
    view = np.ascontiguousarray(arr).view(np.dtype((np.void, arr.dtype.itemsize * arr.shape[1]))).ravel()
    _, counts = np.unique(view, return_counts=True)
    return float(counts[counts > 1].sum() / len(arr))


def fast_average_precision(y_true, y_score):
    if y_true.ndim != 1 or y_score.ndim != 1 or y_true.shape != y_score.shape:
        raise ValueError("y_true and y_score must be 1-D tensors with matching lengths")
    if y_true.is_complex() or y_score.is_complex() or y_score.dtype == torch.bool:
        raise ValueError(f"Expected real numeric y_score and non-complex y_true, got {y_true.dtype} and {y_score.dtype}")
    if torch.isnan(y_score).any():
        raise ValueError("y_score must not contain NaN values")
    scores, order = y_score.sort(descending=True)
    labels = y_true[order].bool()
    if not labels.any():
        return y_score.new_zeros(())
    ends = torch.cat((torch.where(scores[:-1] != scores[1:])[0] + 1, order.new_tensor([len(scores)])))
    counts = labels.cumsum(0)[ends - 1]
    return (counts.diff(prepend=counts.new_zeros(1)) * counts / ends).sum() / counts[-1]


@torch.no_grad()
def evaluate_mean_rank_and_map(dataset, embeddings, num_nodes, batch_size=128, directed=False,
                               geometry="hyperbolic", curvature=1.0, query_limit=0, query_seed=1,
                               *, block_spec=None, has_radius_column=False):
    """Return filtered mean positive rank (edge-weighted) and MAP (query-weighted)."""
    g = normalize_geometry(geometry)
    if g not in SUPPORTED_GEOMETRIES:
        raise ValueError(f"Unknown embedding geometry {geometry!r}")
    if (
        _is_bool(num_nodes) or _is_bool(batch_size)
        or isinstance(num_nodes, (np.timedelta64, np.datetime64)) or isinstance(batch_size, (np.timedelta64, np.datetime64))
        or not isinstance(num_nodes, (int, np.integer)) or not isinstance(batch_size, (int, np.integer))
        or int(num_nodes) != len(embeddings) or int(num_nodes) != dataset.num_nodes or int(batch_size) < 1
    ):
        raise ValueError("Graph and embedding sizes must match and batch size must be positive")
    adjacency = dataset.adjacency(directed)
    curv = curvature if g in ("hyperbolic", "lorentz") else None
    pts = embeddings[:, :-1] if has_radius_column else embeddings
    result = rank_neighbors(pts.detach().cpu().double().numpy(), adjacency, query_rows(adjacency, query_limit, query_seed),
                            curv, batch_size=min(32, batch_size), geometry=g, block_spec=block_spec)
    return result["mean_rank"], result["macro_average_precision"]


def evaluate_model(model, dataset, batch_size=64, directed=None, query_limit=0, query_seed=1):
    curvature = None if model.curvature is None else model.curvature.item()
    block_spec = None
    if model.geometry == "product":
        block_spec = (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
    return evaluate_mean_rank_and_map(
        dataset, model.coordinates().detach(), dataset.num_nodes,
        batch_size, dataset.directed if directed is None else directed,
        model.geometry, curvature, query_limit, query_seed,
        block_spec=block_spec, has_radius_column=getattr(model, "has_radius_column", False),
    )
