"""Geometry-Orthogonal SOTA & Multi-Relational Taxonomy/Ontology Embedding Trainers for OHDSI/context.

All trainers respect the 4 independent geometries (`euclidean`, `poincare`/`hyperbolic`, `lorentz`, `product`):
  - `contrastive` (`pairs="transitive"`, presets `transitive_sampled`, `product_manifold`):
      Multi-hop ancestor-masked contrastive distance learning across ALL 4 geometries.
  - `dual_context`:
      Decoupled Dual-Context Metric-Hierarchy (Anc2Vec + stress + radial IC/depth + optional EL++/lexical + optional disk)
      across ALL 4 geometries.
  - `cones` (preset `entailment_cones`):
      Hyperbolic entailment cones in Poincaré ball (Ganea 2018) or Lorentz hyperboloid (MERU, Desai & Nickel ICML 2023).
  - `disks` (preset `hyperbolic_disk`):
      Ball / Disk region containment (`[center, radius]`) in Euclidean (ELEm), Poincaré, or Lorentz (Suzuki ICML 2019).
  - `boxes` (preset `gumbel_boxes`):
      Smooth Gumbel Box embeddings (Dasgupta 2020) + Box²EL / TransBox EL++ role-bump axioms (WWW 2024/2025).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context.export import load_embedding
from context.loss import safe_infonce_loss
from context.methods import (
    ContrastiveConfig,
    allowed_geometries,
    display_geometry,
    normalize_geometry,
    resolve_method_config,
    resolve_method_spec,
    resolve_product_geometry,
)
from context.model import (
    _IsolateBadRows,
    _ScaledL2Norm,
    _cast_back_lowp,
    _check_curvature,
    _clamp_lowp_open_ball,
    _comp_dtype,
    _mul_by_log_scale_safe,
    _poincare_overflow_rows,
    _poincare_u2_clamped,
    _raw_ball_distance,
    _unit_ball_distance,
    _is_bool,
    _is_complex,
    _is_temporal,
    _lorentz_half_diff,
    _mul_by_pos_float_safe,
    _safe_l2,
    _safe_upcast_lowp,
    _scaled_euc_dist,
    _weighted_hypot,
    create_embedding,
    lorentz_distance,
    lorentz_to_poincare,
    poincare_project,
    poincare_to_lorentz,
    safe_clamp,
    safe_clamp_max,
    safe_clamp_min,
    safe_maximum,
    safe_minimum,
    scoped_torch_seed,
    validate_product_spec,
)
from context.optim import ManifoldAdam, lorentz_adam_post_step_, poincare_adam_post_step_
from context.relations import (
    build_sibling_table,
    compute_dag_depth_and_ic,
    load_extra_relationships,
    load_lexical_tokens,
)

SOTA_METHODS = (
    "transitive_sampled",
    "entailment_cones",
    "gumbel_boxes",
    "dual_context",
    "hyperbolic_disk",
    "product_manifold",
)
EULER_GAMMA = 0.5772156649015329


def validate_sota_settings(args):
    spec, _ = resolve_method_spec(args.training_method)
    parent = spec.name
    if parent not in ("contrastive", "dual_context", "cones", "disks", "boxes"):
        raise ValueError(f"Unknown SOTA training_method {args.training_method!r}")
    cfg = resolve_method_config(args)
    geom = normalize_geometry(args.geometry)
    allowed = allowed_geometries(args.training_method)
    if geom not in allowed:
        names = tuple(display_geometry(g) for g in allowed)
        raise ValueError(f"{args.training_method} supports geometries {names}, got {args.geometry!r}")
    if parent in ("cones", "disks") and args.embedding_dim < 2:
        raise ValueError(f"{args.training_method} requires embedding_dim >= 2")
    if parent == "dual_context" and cfg.disk_weight > 0:
        if args.embedding_dim < 2:
            raise ValueError("dual_context with disk_weight > 0 requires embedding_dim >= 2")
        if geom == "product":
            raise ValueError("dual_context with disk_weight > 0 requires euclidean, poincare, or lorentz geometry")
    if parent == "boxes" and (args.embedding_dim < 2 or args.embedding_dim % 2 != 0):
        raise ValueError("boxes (gumbel_boxes) requires an even embedding_dim >= 2 (center + log_delta)")
    if geom == "product":
        _, p_geoms, p_curvs, _ = resolve_product_geometry(args)
        for bg, bc in zip(p_geoms, p_curvs):
            if normalize_geometry(bg) in ("hyperbolic", "lorentz"):
                _check_curvature(bc, dtype=torch.float32)
    for int_f in ("epochs", "batch_size", "embedding_dim", "negative_samples"):
        v = getattr(args, int_f)
        if _is_bool(v) or isinstance(v, (np.timedelta64, np.datetime64)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError("epochs, batch_size, embedding_dim and negative_samples must be positive")
    if (
        _is_bool(args.learning_rate) or _is_complex(args.learning_rate)
        or isinstance(args.learning_rate, (np.timedelta64, np.datetime64))
        or not isinstance(args.learning_rate, (int, float, np.integer, np.floating))
        or not math.isfinite(args.learning_rate) or not (0.0 < float(args.learning_rate) <= 1e35)
    ):
        raise ValueError("learning_rate must be finite, positive, and <= 1e35")
    if geom in ("hyperbolic", "lorentz", "both"):
        _check_curvature(args.curvature, dtype=torch.float32)
    if args.learning_rate > 0.5:
        warnings.warn(
            f"{args.training_method} optimizes with Adam, where learning_rate={args.learning_rate:g} is unusually large "
            "(the default 6.144 is calibrated for Riemannian SGD). Prefer ~0.02–0.03 (dual_context, "
            "contrastive/transitive, boxes, disks) or ~0.008–0.02 (cones).",
            UserWarning,
            stacklevel=2,
        )
    return cfg


# ---------------------------------------------------------------------------
# Geometry-Orthogonal Primitives (Euclidean, Poincaré, Lorentz, Product, Cones, Disks, Boxes)
# ---------------------------------------------------------------------------

def _safe_norm(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Scale-invariant, overflow-free, NaN-safe Euclidean L2 norm with finite zero gradient."""
    del eps
    orig_dtype = x.dtype
    comp = _safe_upcast_lowp(x)
    return _cast_back_lowp(_ScaledL2Norm.apply(comp), orig_dtype)


def _scaled_euc_norm(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute scale * ||x||_2 without float32 overflow or Metal FTZ at extreme scales."""
    if scale == 1.0:
        return _safe_norm(x)
    orig_dtype = x.dtype
    comp = _safe_upcast_lowp(x)
    if comp.shape[-1] == 0:
        return _cast_back_lowp(comp.sum(dim=-1), orig_dtype)
    lo_thr = 1e-140 if comp.dtype == torch.float64 else 1e-15
    finfo = torch.finfo(comp.dtype)
    hi_lim = float(finfo.max) * 0.25 / math.sqrt(max(1, int(comp.shape[-1])))
    tiny = float(finfo.tiny)
    if scale < lo_thr:
        out = _ScaledL2Norm.apply(_mul_by_pos_float_safe(comp, scale))
    elif scale < 1.0:
        fin = torch.isfinite(comp.detach()).all(dim=-1, keepdim=True)
        rmax = comp.detach().abs().amax(dim=-1, keepdim=True)
        need_pre = fin & (rmax > hi_lim)
        out_pre = _ScaledL2Norm.apply(_mul_by_pos_float_safe(torch.where(need_pre, comp, torch.zeros_like(comp)), scale))
        out_post = _mul_by_pos_float_safe(_ScaledL2Norm.apply(torch.where(need_pre, torch.zeros_like(comp), comp)), scale)
        out = torch.where(need_pre.squeeze(-1), out_pre, out_post)
    else:
        fin = torch.isfinite(comp.detach()).all(dim=-1, keepdim=True)
        rmax = comp.detach().abs().amax(dim=-1, keepdim=True)
        log_hi_s = math.log(hi_lim) - math.log(scale)
        can_pre = fin & (rmax > tiny) & (torch.log(safe_clamp_min(rmax, tiny)) <= log_hi_s)
        out_pre = _ScaledL2Norm.apply(_mul_by_pos_float_safe(torch.where(can_pre, comp, torch.zeros_like(comp)), scale))
        out_post = _mul_by_pos_float_safe(_ScaledL2Norm.apply(torch.where(can_pre, torch.zeros_like(comp), comp)), scale)
        out = torch.where(can_pre.squeeze(-1), out_pre, out_post)
    return _cast_back_lowp(out, orig_dtype)


def _scaled_euc_norm_prod(x: torch.Tensor, alpha_m: float, bw: float) -> torch.Tensor:
    """Compute (alpha_m * sqrt(bw)) * ||x||_2 without float64 underflow/overflow."""
    log_s = math.log(float(alpha_m)) + 0.5 * math.log(float(bw))
    if -700.0 <= log_s <= 700.0:
        return _scaled_euc_norm(x, math.exp(log_s))
    return _mul_by_pos_float_safe(_scaled_euc_norm(x, math.sqrt(float(bw))), float(alpha_m))


def _scale_tensor_safe(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Multiply tensor by positive scale without float32 overflow or Metal FTZ at extreme scales."""
    return _mul_by_pos_float_safe(x, scale)


def _product_global_scale(prod_spec, *, comp_dtype: torch.dtype = torch.float32) -> float:
    """Single positive global scalar alpha_M preserving exact product-manifold ranking under unit_scale=True."""
    if prod_spec is None:
        return 1.0
    _, bgeoms, bcurvs, bweights = prod_spec
    curved_scales = [
        math.sqrt(float(bc)) / math.sqrt(float(bw))
        for bg, bc, bw in zip(bgeoms, bcurvs, bweights)
        if normalize_geometry(bg) in ("hyperbolic", "lorentz")
    ]
    if curved_scales:
        alpha = min(curved_scales)
    else:
        max_bw = max((float(bw) for bw in bweights), default=1.0)
        alpha = (1.0 / math.sqrt(max_bw)) if max_bw > 0.0 else 1.0
    max_w_cap = 1e140 if comp_dtype == torch.float64 else 1e30
    max_sqrt_bw = max((math.sqrt(float(bw)) for bw in bweights), default=1.0)
    if max_sqrt_bw > 0.0 and alpha > max_w_cap / max_sqrt_bw:
        alpha = max_w_cap / max_sqrt_bw
    return alpha


def _check_distance_scale(distance_scale) -> float:
    if distance_scale is None or _is_bool(distance_scale) or _is_complex(distance_scale) or _is_temporal(distance_scale) or getattr(distance_scale, "ndim", 0) != 0:
        raise ValueError("distance_scale must be finite and positive")
    try:
        ds = float(distance_scale)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("distance_scale must be finite and positive") from error
    if not math.isfinite(ds) or ds <= 0:
        raise ValueError("distance_scale must be finite and positive")
    return ds


def _poincare_distance(u: torch.Tensor, v: torch.Tensor, c: float, *, unit_scale: bool = False) -> torch.Tensor:
    orig_dtype = torch.result_type(u, v)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(c, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    u_raw = _safe_upcast_lowp(u).to(comp_dtype)
    v_raw = _safe_upcast_lowp(v).to(comp_dtype)
    if u_raw.shape[-1] == 0:
        return _cast_back_lowp((u_raw + v_raw).sum(dim=-1), orig_dtype)
    non_fin = (~torch.isfinite(u_raw.detach())).any(dim=-1) | (~torch.isfinite(v_raw.detach())).any(dim=-1)
    over = _poincare_overflow_rows(u_raw, sqrt_c, keepdim=False) | _poincare_overflow_rows(v_raw, sqrt_c, keepdim=False)
    bad = non_fin | over
    u_c = torch.where(bad.unsqueeze(-1), torch.zeros_like(u_raw), u_raw)
    v_c = torch.where(bad.unsqueeze(-1), torch.zeros_like(v_raw), v_raw)
    m_eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
    du = safe_clamp_min(1.0 - _poincare_u2_clamped(u_c, c, 1.0 - m_eps, keepdim=False), m_eps)
    dv = safe_clamp_min(1.0 - _poincare_u2_clamped(v_c, c, 1.0 - m_eps, keepdim=False), m_eps)
    if (not unit_scale) and c < 1.0:
        out_clean = _raw_ball_distance(_safe_l2(u_c, v_c), du, dv, c)
    else:
        unit_chord = _scaled_euc_dist(u_c, v_c, sqrt_c)
        out_clean = _unit_ball_distance(unit_chord, du, dv, c, unit_scale=unit_scale)
    bad_val = torch.where(non_fin, torch.full_like(out_clean, torch.nan), torch.full_like(out_clean, torch.inf))
    out = _IsolateBadRows.apply(out_clean, bad_val, bad, non_fin, True, u_raw, v_raw)
    return _cast_back_lowp(out, orig_dtype)


def _geom_distance(u: torch.Tensor, v: torch.Tensor, geometry: str, curvature: float = 0.05,
                   distance_scale: float = 1.0, prod_spec=None, *, unit_scale: bool = False) -> torch.Tensor:
    g = normalize_geometry(geometry)
    if g == "hyperbolic":
        orig_dtype = torch.result_type(u, v)
        comp_dtype = _comp_dtype(orig_dtype)
        c = _check_curvature(curvature, dtype=comp_dtype)
        u_c = _safe_upcast_lowp(u).to(comp_dtype)
        v_c = _safe_upcast_lowp(v).to(comp_dtype)
        out = _poincare_distance(u_c, v_c, c, unit_scale=unit_scale)
        return _cast_back_lowp(out, orig_dtype)
    if g == "lorentz":
        orig_dtype = torch.result_type(u, v)
        comp_dtype = _comp_dtype(orig_dtype)
        c = _check_curvature(curvature, dtype=comp_dtype)
        u_c = _safe_upcast_lowp(u).to(comp_dtype)
        v_c = _safe_upcast_lowp(v).to(comp_dtype)
        out = lorentz_distance(u_c, v_c, c, unit_scale=unit_scale)
        return _cast_back_lowp(out, orig_dtype)
    if g == "product":
        if prod_spec is None or not isinstance(prod_spec, (list, tuple)) or len(prod_spec) != 4:
            raise ValueError("Product geometry requires prod_spec=(slices, geoms, curvs, weights)")
        orig_dtype = torch.result_type(u, v)
        comp_dtype = _comp_dtype(orig_dtype)
        u_c = _safe_upcast_lowp(u).to(comp_dtype)
        v_c = _safe_upcast_lowp(v).to(comp_dtype)
        slices, bgeoms, bcurvs, bweights = validate_product_spec(*prod_spec, u_c.shape[-1], dtype=comp_dtype)
        alpha_m = _product_global_scale((slices, bgeoms, bcurvs, bweights), comp_dtype=comp_dtype) if unit_scale else 1.0
        terms = []
        for (s, e), bg, bc, bw in zip(slices, bgeoms, bcurvs, bweights):
            ub, vb = u_c[..., s:e], v_c[..., s:e]
            log_w = math.log(alpha_m) + 0.5 * math.log(float(bw))
            if bg == "lorentz":
                if float(bc) >= 1.0:
                    dk_u = lorentz_distance(ub, vb, bc, unit_scale=True)
                    terms.append(_mul_by_log_scale_safe(dk_u, log_w - 0.5 * math.log(float(bc))))
                else:
                    dk = lorentz_distance(ub, vb, bc, unit_scale=False)
                    terms.append(_mul_by_log_scale_safe(dk, log_w))
            elif bg == "hyperbolic":
                if float(bc) >= 1.0:
                    dk_u = _poincare_distance(ub, vb, bc, unit_scale=True)
                    terms.append(_mul_by_log_scale_safe(dk_u, log_w - 0.5 * math.log(float(bc))))
                else:
                    dk = _poincare_distance(ub, vb, bc, unit_scale=False)
                    terms.append(_mul_by_log_scale_safe(dk, log_w))
            else:
                if -700.0 <= log_w <= 700.0:
                    terms.append(_scaled_euc_dist(ub, vb, math.exp(log_w)))
                else:
                    terms.append(_mul_by_pos_float_safe(_scaled_euc_dist(ub, vb, math.sqrt(float(bw))), alpha_m))
        return _cast_back_lowp(_weighted_hypot(terms), orig_dtype)
    if g == "euclidean":
        ds = _check_distance_scale(distance_scale)
        orig_dtype = torch.result_type(u, v)
        comp_dtype = _comp_dtype(orig_dtype)
        u_c = _safe_upcast_lowp(u).to(comp_dtype)
        v_c = _safe_upcast_lowp(v).to(comp_dtype)
        out = _scaled_euc_dist(u_c, v_c, ds)
        return _cast_back_lowp(out, orig_dtype)
    raise ValueError(f"Unsupported geometry {geometry!r}")


def _project_ball_(weight: torch.Tensor, c: float, max_scaled_norm: float = 0.985, root_idx: int | None = None):
    with torch.no_grad():
        weight.copy_(poincare_project(weight, c, max_scaled=max_scaled_norm))
        if root_idx is not None:
            weight[root_idx].zero_()


def _scale_poincare_grad_(weight: torch.Tensor, c: float):
    """Exact Poincaré conformal Riemannian metric gradient scaling: ((1 - c||x||^2)^2 / 4)."""
    if weight.grad is None:
        return
    with torch.no_grad():
        u2 = safe_clamp_max((math.sqrt(c) * weight.data).square().sum(dim=-1, keepdim=True), 1.0 - 1e-4)
        weight.grad.mul_(((1.0 - u2) ** 2) * 0.25)


def _scale_geom_grad_(weight: torch.Tensor, geometry: str, curvature: float | None, riemannian_grad: bool, prod_spec=None):
    if not riemannian_grad or weight.grad is None:
        return
    g = normalize_geometry(geometry)
    if g == "hyperbolic" and curvature is not None:
        _scale_poincare_grad_(weight, float(curvature))
    elif g == "product" and prod_spec is not None:
        slices, bgeoms, bcurvs, _ = prod_spec
        with torch.no_grad():
            for (s, e), bg, bc in zip(slices, bgeoms, bcurvs):
                if bg == "hyperbolic":
                    blk = weight.data[:, s:e]
                    u2 = safe_clamp_max((math.sqrt(bc) * blk).square().sum(dim=-1, keepdim=True), 1.0 - 1e-4)
                    weight.grad[:, s:e].mul_(((1.0 - u2) ** 2) * 0.25)


def _step_geom_adam_(
    weight: torch.Tensor,
    prev: torch.Tensor,
    geometry: str,
    curvature: float | None,
    riemannian_grad: bool,
    anchor: int | None = None,
    prod_spec=None,
    max_lorentz_scaled: float = 30.0,
) -> None:
    """Apply curvature-invariant post-Adam manifold retraction across Poincaré, Lorentz, Product, and Euclidean spaces."""
    g = normalize_geometry(geometry)
    with torch.no_grad():
        if g == "hyperbolic" and curvature is not None:
            poincare_adam_post_step_(weight, prev, float(curvature), max_scaled=0.985, root_idx=anchor, riemannian_grad=riemannian_grad)
        elif g == "lorentz" and curvature is not None:
            lorentz_adam_post_step_(weight, prev, float(curvature), max_scaled_norm=max_lorentz_scaled, root_idx=anchor)
        elif g == "product" and prod_spec is not None:
            slices, bgeoms, bcurvs, _ = prod_spec
            for (s, e), bg, bc in zip(slices, bgeoms, bcurvs):
                if bg == "hyperbolic":
                    poincare_adam_post_step_(weight[:, s:e], prev[:, s:e], float(bc), max_scaled=0.985, riemannian_grad=riemannian_grad)
                elif bg == "lorentz":
                    lorentz_adam_post_step_(weight[:, s:e], prev[:, s:e], float(bc), max_scaled_norm=max_lorentz_scaled)
            if anchor is not None:
                weight[anchor].zero_()
        elif anchor is not None:
            weight[anchor].zero_()


def _project_geom_(weight: torch.Tensor, geometry: str, curvature: float | None, anchor: int | None = None,
                   prod_spec=None, max_lorentz_norm: float = 40.0):
    g = normalize_geometry(geometry)
    if g == "hyperbolic" and curvature is not None:
        _project_ball_(weight, float(curvature), 0.985, anchor)
    elif g == "lorentz":
        with torch.no_grad():
            if anchor is not None:
                weight[anchor].zero_()
            c_val = float(curvature) if curvature is not None else 1.0
            weight.copy_(poincare_project(weight, c_val, max_scaled=max_lorentz_norm))
    elif g == "product" and prod_spec is not None:
        slices, bgeoms, bcurvs, _ = prod_spec
        with torch.no_grad():
            for (s, e), bg, bc in zip(slices, bgeoms, bcurvs):
                blk = weight[:, s:e]
                if bg == "hyperbolic":
                    blk.copy_(poincare_project(blk, float(bc), max_scaled=0.985))
                elif bg == "lorentz":
                    blk.copy_(poincare_project(blk, float(bc), max_scaled=max_lorentz_norm))
            if anchor is not None:
                weight[anchor].zero_()
    elif anchor is not None:
        with torch.no_grad():
            weight[anchor].zero_()


def cone_energy(parent: torch.Tensor, child: torch.Tensor, curvature: float = 0.05, aperture: float = 0.1) -> torch.Tensor:
    """Poincaré Hyperbolic Entailment Cone energy E(parent, child) >= 0 (Ganea et al., ICML 2018)."""
    orig_dtype = torch.result_type(parent, child)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    if _is_bool(aperture) or _is_complex(aperture) or _is_temporal(aperture) or aperture is None or getattr(aperture, "ndim", 0) != 0:
        raise ValueError("aperture must lie in (0, 1)")
    try:
        aperture = float(aperture)
    except (TypeError, ValueError) as error:
        raise ValueError("aperture must lie in (0, 1)") from error
    if not math.isfinite(aperture) or not (0.0 < aperture < 1.0):
        raise ValueError("aperture must lie in (0, 1)")
    parent_raw = _safe_upcast_lowp(parent).to(comp_dtype)
    child_raw = _safe_upcast_lowp(child).to(comp_dtype)
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
    tiny = float(torch.finfo(comp_dtype).tiny)
    if parent_raw.shape[-1] == 0:
        return _cast_back_lowp((parent_raw + child_raw).sum(dim=-1), orig_dtype)

    # Scale-first norm & direction before multiplying by sqrt(c) so unprojected huge norms (e.g. 1e35, 1e300@c=1e150) never overflow
    bad_row = (~torch.isfinite(parent_raw.detach())).any(dim=-1) | (~torch.isfinite(child_raw.detach())).any(dim=-1)
    p_fin = torch.where(bad_row.unsqueeze(-1), torch.zeros_like(parent_raw), parent_raw)
    c_fin = torch.where(bad_row.unsqueeze(-1), torch.zeros_like(child_raw), child_raw)
    sp_raw = p_fin.abs().amax(dim=-1, keepdim=True)
    sc_raw = c_fin.abs().amax(dim=-1, keepdim=True)
    zero_p = sp_raw <= tiny
    zero_c = sc_raw <= tiny
    safe_sp_raw = torch.where(zero_p, torch.ones_like(sp_raw), sp_raw).detach()
    safe_sc_raw = torch.where(zero_c, torch.ones_like(sc_raw), sc_raw).detach()
    p_s = p_fin / safe_sp_raw
    c_s = c_fin / safe_sc_raw
    p_s_nz = torch.where(zero_p, torch.ones_like(p_s), p_s)
    c_s_nz = torch.where(zero_c, torch.ones_like(c_s), c_s)
    np_s = torch.linalg.vector_norm(p_s_nz, dim=-1)
    nc_s = torch.linalg.vector_norm(c_s_nz, dim=-1)
    zp_hat = torch.where(zero_p, torch.zeros_like(p_s), p_s / np_s.unsqueeze(-1))

    log_zp = torch.log(safe_sp_raw.squeeze(-1)) + log_half_c + torch.log(safe_clamp_min(np_s.detach(), tiny))
    log_zc = torch.log(safe_sc_raw.squeeze(-1)) + log_half_c + torch.log(safe_clamp_min(nc_s.detach(), tiny))
    huge_p = (~zero_p.squeeze(-1)) & (log_zp > 2.0)
    huge_c = (~zero_c.squeeze(-1)) & (log_zc > 2.0)
    huge_any = huge_p | huge_c

    # Safe normal-range coordinates:
    # Only zero p_std / zp_norm when huge_p (NOT huge_any) so interior-parent + huge-child preserves
    # exact parent radius zp_norm, one_m_p_raw, psi, and non-zero parent gradients.
    p_std = torch.where(huge_p.unsqueeze(-1), torch.zeros_like(p_fin), p_fin)
    c_std = torch.where(huge_any.unsqueeze(-1), torch.zeros_like(c_fin), c_fin)
    zp = p_std * sqrt_c
    zc = c_std * sqrt_c
    zp_norm = torch.where(zero_p.squeeze(-1) | huge_p, torch.zeros_like(np_s), np_s * torch.exp(safe_clamp_max(torch.log(safe_sp_raw.squeeze(-1)) + log_half_c, 30.0)))
    zp_sq = zp_norm * zp_norm
    zc_sq = torch.sum(zc * zc, dim=-1)

    # Compute clamped_psi WITHOUT dividing by tiny zp_norm (eliminates -1/zp_norm^2 -> -inf -> 0*(-inf)=NaN)
    one_m_p_raw = 1.0 - zp_sq
    clamped_psi = zero_p.squeeze(-1) | ((~huge_p) & (aperture * one_m_p_raw >= (1.0 - eps) * zp_norm))
    zp_norm_safe = torch.where(clamped_psi | huge_p, torch.ones_like(zp_norm), safe_clamp_min(zp_norm, tiny))
    sin_psi_safe = torch.where(
        clamped_psi | huge_p,
        torch.zeros_like(zp_norm),
        aperture * safe_clamp_min(one_m_p_raw, 0.0) / zp_norm_safe,
    )
    psi = torch.where(
        clamped_psi,
        torch.full_like(sin_psi_safe, math.pi / 2.0),
        torch.where(huge_p, torch.zeros_like(sin_psi_safe), torch.asin(safe_clamp(sin_psi_safe, eps, 1.0 - eps))),
    )

    # Standard cancellation-free Poincaré cone cosine on normal range (~huge_any):
    #   <p_hat, c>(1+|p|^2) - |p|(1+|c|^2) == <c - p, p_hat>(1 - |p|^2) - |p|*|c - p|^2
    #   1 + |p|^2|c|^2 - 2<p, c>           == (1 - |p|^2)(1 - |c|^2) + |c - p|^2
    diff = zc - zp
    diff_norm = _safe_l2(zc, zp)
    diff_sq = torch.sum(diff * diff, dim=-1)
    d_par = torch.sum(diff * zp_hat, dim=-1)
    one_m_p = safe_clamp_min(one_m_p_raw, 0.0)
    one_m_c = safe_clamp_min(1.0 - zc_sq, 0.0)
    num_hat = d_par * one_m_p - zp_norm * diff_sq
    rad_sq = one_m_p * one_m_c + diff_sq
    nz_rad = (rad_sq.detach() > 0) | torch.isnan(rad_sq.detach())
    den_hat = diff_norm * torch.where(nz_rad, torch.sqrt(torch.where(nz_rad, rad_sq, torch.ones_like(rad_sq))), torch.zeros_like(rad_sq))
    nz_den = (den_hat.detach() > tiny) | torch.isnan(den_hat.detach())
    cos_std = torch.where(nz_den, num_hat / torch.where(nz_den, den_hat, torch.ones_like(den_hat)), torch.zeros_like(num_hat))

    # Overflow-free exact exterior limit when huge_any:
    # Since max(||zp||, ||zc||) > e^2 > 1, one_m_p * one_m_c == 0 identically => rad_sq == diff_sq, den_hat == diff_sq:
    #   - If huge_p: one_m_p == 0 => cos_raw = -||zp|| < -7.4 (clamped to -1)
    #   - If ~huge_p and huge_c: cos_raw = (<diff_hat, zp_hat> * one_m_p) / diff_norm - zp_norm
    s_pc = safe_maximum(safe_sp_raw, safe_sc_raw).detach()
    diff_h_s = (c_fin / s_pc) - (p_fin / s_pc)
    dh_norm_s = _ScaledL2Norm.apply(diff_h_s)
    dh_nz = dh_norm_s.detach() > tiny
    safe_dh = torch.where(dh_nz, dh_norm_s, torch.ones_like(dh_norm_s))
    diff_hat = torch.where(dh_nz.unsqueeze(-1), diff_h_s / safe_dh.unsqueeze(-1), torch.zeros_like(diff_h_s))
    log_diff_z = torch.log(s_pc.squeeze(-1)) + log_half_c + torch.log(safe_dh)
    inv_diff_z = torch.where(dh_nz, torch.exp(safe_clamp_max(-log_diff_z, 30.0)), torch.zeros_like(log_diff_z))
    cos_huge = torch.where(
        huge_p,
        torch.full_like(cos_std, -1.0),
        (diff_hat * zp_hat).sum(dim=-1) * one_m_p * inv_diff_z - zp_norm,
    )

    cos_raw = torch.where(huge_any, cos_huge, cos_std)
    if torch.is_grad_enabled():
        xi = torch.acos(safe_clamp(cos_raw, -1.0 + eps, 1.0 - eps))
    else:
        xi = torch.acos(safe_clamp(cos_raw, -1.0, 1.0))
    out_clean = safe_clamp_min(xi - psi, 0.0)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_row, bad_row, True, parent_raw, child_raw)
    return _cast_back_lowp(out, orig_dtype)


def lorentz_cone_energy(parent: torch.Tensor, child: torch.Tensor, curvature: float = 0.05, aperture: float = 0.1) -> torch.Tensor:
    """MERU Lorentzian Entailment Cone energy E(parent, child) >= 0 (Desai & Nickel, ICML 2023)."""
    orig_dtype = torch.result_type(parent, child)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    if _is_bool(aperture) or _is_complex(aperture) or _is_temporal(aperture) or aperture is None or getattr(aperture, "ndim", 0) != 0:
        raise ValueError("aperture must lie in (0, 1)")
    try:
        aperture = float(aperture)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("aperture must lie in (0, 1)") from error
    if not math.isfinite(aperture) or not (0.0 < aperture < 1.0):
        raise ValueError("aperture must lie in (0, 1)")
    parent_raw = _safe_upcast_lowp(parent).to(comp_dtype)
    child_raw = _safe_upcast_lowp(child).to(comp_dtype)
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
    tiny = float(torch.finfo(comp_dtype).tiny)
    if parent_raw.shape[-1] == 0:
        return _cast_back_lowp((parent_raw + child_raw).sum(dim=-1), orig_dtype)

    bad_row = (~torch.isfinite(parent_raw.detach())).any(dim=-1) | (~torch.isfinite(child_raw.detach())).any(dim=-1)
    parent = torch.where(bad_row.unsqueeze(-1), torch.zeros_like(parent_raw), parent_raw)
    child = torch.where(bad_row.unsqueeze(-1), torch.zeros_like(child_raw), child_raw)

    # Full dynamic amax scaling in dimensionless unit-curvature coordinates (zero inv_c / 1/su_big Metal FTZ!)
    su_raw = parent.abs().amax(dim=-1, keepdim=True).detach()
    sv_raw = child.abs().amax(dim=-1, keepdim=True).detach()
    zero_u = su_raw <= tiny
    zero_v = sv_raw <= tiny
    zero_u_1 = zero_u.squeeze(-1)
    zero_v_1 = zero_v.squeeze(-1)
    su = torch.where(zero_u, torch.ones_like(su_raw), su_raw)
    sv = torch.where(zero_v, torch.ones_like(sv_raw), sv_raw)
    p_s = torch.where(zero_u, torch.zeros_like(parent), parent / su)
    c_s = torch.where(zero_v, torch.zeros_like(child), child / sv)
    u_s_sq = p_s.square().sum(dim=-1)
    v_s_sq = c_s.square().sum(dim=-1)
    nu_s = torch.sqrt(torch.where(zero_u_1, torch.ones_like(u_s_sq), u_s_sq))
    nv_s = torch.sqrt(torch.where(zero_v_1, torch.ones_like(v_s_sq), v_s_sq))
    su_1 = su.squeeze(-1)
    sv_1 = sv.squeeze(-1)
    p_hat = torch.where(zero_u, torch.zeros_like(p_s), p_s / nu_s.unsqueeze(-1))
    c_hat = torch.where(zero_v, torch.zeros_like(c_s), c_s / nv_s.unsqueeze(-1))

    log_su_c = torch.log(su_1) + log_half_c
    log_sv_c = torch.log(sv_1) + log_half_c
    log_sc_ru = log_su_c + torch.log(safe_clamp_min(nu_s, tiny))
    log_sc_rv = log_sv_c + torch.log(safe_clamp_min(nv_s, tiny))
    mid_u = (log_su_c >= -30.0) & (log_su_c <= 30.0)
    mid_v = (log_sv_c >= -30.0) & (log_sv_c <= 30.0)
    su_mid = torch.where(mid_u, su_1, torch.ones_like(su_1))
    sv_mid = torch.where(mid_v, sv_1, torch.ones_like(sv_1))
    inv_su_c = torch.where(mid_u, 1.0 / safe_clamp_min(su_mid * sqrt_c, tiny), torch.exp(safe_clamp_max(-log_su_c, 30.0)))
    inv_sv_c = torch.where(mid_v, 1.0 / safe_clamp_min(sv_mid * sqrt_c, tiny), torch.exp(safe_clamp_max(-log_sv_c, 30.0)))
    tl_s = torch.sqrt(inv_su_c.square() + u_s_sq)
    tr_s = torch.sqrt(inv_sv_c.square() + v_s_sq)

    # Overflow-free & cancellation-free inner-ball half-aperture saturation (pi/2) with zero asin boundary grad blowup
    sin_aper_mid = (2.0 * aperture) * inv_su_c / safe_clamp_min(nu_s, tiny)
    sin_aper_exp = torch.exp(safe_clamp_max(math.log(2.0 * aperture) - log_sc_ru, 30.0))
    sin_aper_raw = torch.where(
        zero_u_1,
        torch.full_like(nu_s, 2.0),
        torch.where(mid_u, sin_aper_mid, sin_aper_exp),
    )
    clamped_aper = zero_u_1 | (sin_aper_raw >= (1.0 - eps))
    sin_aper_safe = torch.where(clamped_aper, torch.zeros_like(sin_aper_raw), sin_aper_raw)
    aper = torch.where(
        clamped_aper,
        torch.full_like(sin_aper_raw, math.pi / 2.0),
        torch.asin(safe_clamp(sin_aper_safe, -1.0 + eps, 1.0 - eps)),
    )

    # Hysteresis 3-regime split (eliminates 0.1/sqrt(c) cancellation, tiny-coord underflow, and Metal FTZ):
    # (B) both_near: max(sqrt(c)*r_u, sqrt(c)*r_v) <= 1.0  (exact scaled Cartesian)
    # (A) use_polar: min(sqrt(c)*r_u, sqrt(c)*r_v) > 0.1 and not both_near
    # (C) mixed:     one <= 0.1 and the other > 1.0         (guaranteed delta >= 0.41, zero cancellation)
    very_far_u = (~zero_u_1) & (log_sc_ru.detach() > 0.0)
    very_far_v = (~zero_v_1) & (log_sc_rv.detach() > 0.0)
    far_u = (~zero_u_1) & (log_sc_ru.detach() > math.log(0.1))
    far_v = (~zero_v_1) & (log_sc_rv.detach() > math.log(0.1))
    both_near = (~very_far_u) & (~very_far_v)
    use_polar = far_u & far_v & (~both_near)

    # (A) Polar regime: fully dimensionless via log_su_c, tl_s, nu_s
    ru_s = torch.where(far_u, nu_s, torch.ones_like(nu_s))
    rv_s = torch.where(far_v, nv_s, torch.ones_like(nv_s))
    half_diff = _lorentz_half_diff(su_1, ru_s, tl_s, sv_1, rv_s, tr_s, tiny)
    ang_unit = _safe_l2(p_hat, c_hat)
    log_ang_pref = math.log(0.5) + 0.5 * (
        log_su_c + torch.log(safe_clamp_min(ru_s, tiny))
        + log_sv_c + torch.log(safe_clamp_min(rv_s, tiny))
    )
    ang_nz = (ang_unit.detach() > tiny) | torch.isnan(ang_unit.detach())
    safe_ang = torch.where(ang_nz, ang_unit, torch.ones_like(ang_unit))
    log_ang_exact = torch.where(
        ang_nz,
        log_ang_pref + torch.log(safe_ang),
        torch.full_like(log_ang_pref, -1e30),
    )
    log_k = safe_clamp_min(safe_maximum(half_diff.detach().abs(), log_ang_exact.detach()) - 10.0, 0.0).detach()
    use_exp_rad = log_k > 0
    s_rad_small = torch.sinh(torch.where(use_exp_rad, torch.zeros_like(half_diff), half_diff))
    s_rad_exp = 0.5 * (
        torch.exp(safe_clamp_max(half_diff - log_k, 30.0))
        - torch.exp(safe_clamp_max(-half_diff - log_k, 30.0))
    )
    s_rad_k = torch.where(use_exp_rad, s_rad_exp, s_rad_small)
    s_ang_k = torch.where(ang_nz, torch.exp(safe_clamp_max(log_ang_exact - log_k, 30.0)), torch.zeros_like(log_ang_pref))
    scale_pk = safe_maximum(s_rad_k.abs(), s_ang_k).detach()
    nz_p = (scale_pk > 0) | torch.isnan(scale_pk)
    safe_spk = torch.where(nz_p, scale_pk, torch.ones_like(scale_pk))
    s_rad_s = torch.where(nz_p, s_rad_k / safe_spk, torch.zeros_like(s_rad_k))
    s_ang_s = torch.where(nz_p, s_ang_k / safe_spk, torch.zeros_like(s_ang_k))
    s_ang_sq_s = s_ang_s.square()
    half_delta_s = torch.where(nz_p, s_rad_s.square() + s_ang_sq_s, torch.ones_like(s_rad_s))
    log_inv_sp = -log_k - torch.log(safe_spk)
    log_m_i = safe_clamp_min(log_inv_sp, 0.0).detach()
    a_mi = torch.exp(-log_m_i)
    b_mi = torch.exp(safe_clamp_max(log_inv_sp - log_m_i, 30.0))
    tx_over_ru = tl_s / safe_clamp_min(ru_s, tiny)
    rad_hyp_m = _weighted_hypot([a_mi * s_rad_s, b_mi])
    cos_num_polar_m = -s_rad_s * rad_hyp_m - (tx_over_ru * a_mi) * s_ang_sq_s
    den_polar_m = torch.sqrt(half_delta_s) * _weighted_hypot([a_mi * torch.sqrt(half_delta_s), b_mi])
    ratio_polar = torch.where(nz_p, cos_num_polar_m / den_polar_m, torch.zeros_like(cos_num_polar_m))

    # (B) Near-origin regime (max(sqrt(c)*r) <= 1.0): exact scaled atan2(sin, cos) — zero cancellation, zero underflow, zero acos 1-ULP loss!
    zero_p = torch.zeros_like(parent)
    zero_c = torch.zeros_like(child)
    p_cart = torch.where(both_near.unsqueeze(-1), parent, zero_p)
    c_cart = torch.where(both_near.unsqueeze(-1), child, zero_c)
    u_n = p_cart * sqrt_c
    v_n = c_cart * sqrt_c
    u_n_sq = u_n.square().sum(dim=-1)
    v_n_sq = v_n.square().sum(dim=-1)
    tx_n = torch.sqrt(1.0 + u_n_sq)
    ty_n = torch.sqrt(1.0 + v_n_sq)
    ru_n = torch.where(zero_u_1 | (~both_near), torch.zeros_like(u_n_sq), _ScaledL2Norm.apply(u_n))
    diff_c = (u_n - v_n) if sqrt_c >= 1.0 else (p_cart - c_cart)
    sd_c = diff_c.detach().abs().amax(dim=-1, keepdim=True)
    bad_c = (~torch.isfinite(diff_c.detach())).any(dim=-1)
    nz_c = (sd_c > 0) & (~bad_c.unsqueeze(-1))
    safe_sd_c = torch.where(nz_c, sd_c, torch.ones_like(sd_c))
    diff_cs = torch.where(nz_c, diff_c / safe_sd_c, zero_p)
    dt_cs = (diff_cs * (u_n + v_n)).sum(dim=-1) / (tx_n + ty_n)
    nz_c1 = nz_c.squeeze(-1)
    # Exact identities divided by (sqrt(c)*sd_c):
    #   cos_num_cart_s = -tx_n * <p_hat, diff_cs> + ru_n * dt_cs
    #   sin_num_cart_s = ||diff_cs - <p_hat, diff_cs> * p_hat||  (satisfies cos^2 + sin^2 == sinh^2(d)/(c*sd_c^2) identically!)
    p_hat_cart = torch.where(both_near.unsqueeze(-1), p_hat, zero_p)
    diff_par = (p_hat_cart * diff_cs).sum(dim=-1)
    diff_perp = diff_cs - diff_par.unsqueeze(-1) * p_hat_cart
    sin_num_cart_s = _ScaledL2Norm.apply(diff_perp)
    cos_num_cart_s = -tx_n * diff_par + ru_n * dt_cs
    safe_cos_c = torch.where(nz_c1, cos_num_cart_s, torch.zeros_like(cos_num_cart_s))
    safe_sin_c = torch.where(nz_c1, sin_num_cart_s, torch.ones_like(sin_num_cart_s))
    ext_cart = torch.where(
        nz_c1,
        torch.atan2(safe_sin_c, safe_cos_c),
        torch.full_like(cos_num_cart_s, math.pi / 2.0),
    )
    ext_cart = torch.where(bad_c, diff_c.sum(dim=-1), ext_cart)

    # (C) Mixed regime (one <= 0.1, one > 1.0): fully dimensionless, guaranteed delta_dir_s >= 0.41
    u_sm = torch.where((~far_u).unsqueeze(-1), parent, zero_p) * sqrt_c
    v_sm = torch.where((~far_v).unsqueeze(-1), child, zero_c) * sqrt_c
    t_un = torch.where(~far_u, torch.sqrt(1.0 + u_sm.square().sum(dim=-1)), torch.zeros_like(tl_s))
    t_vn = torch.where(~far_v, torch.sqrt(1.0 + v_sm.square().sum(dim=-1)), torch.zeros_like(tr_s))
    ru_sm = torch.where((~far_u) & (~zero_u_1), _ScaledL2Norm.apply(u_sm), torch.zeros_like(tl_s))
    pf_s = torch.where(very_far_u.unsqueeze(-1), p_s, zero_p)
    cf_s = torch.where(very_far_v.unsqueeze(-1), c_s, zero_c)
    tlf_s = torch.where(very_far_u, tl_s, torch.zeros_like(tl_s))
    trf_s = torch.where(very_far_v, tr_s, torch.zeros_like(tr_s))
    log_sm_u = torch.where(very_far_u, log_su_c, torch.where(very_far_v, log_sv_c, torch.zeros_like(log_su_c))).detach()
    inv_sm_u = torch.exp(safe_clamp_max(-log_sm_u, 30.0))
    prod_t_m = tlf_s * t_vn + t_un * trf_s
    dot_m = (pf_s * v_sm).sum(dim=-1) + (u_sm * cf_s).sum(dim=-1)
    delta_dir_s = safe_clamp_min(prod_t_m - dot_m - inv_sm_u, 0.0)
    p_hat_mix = torch.where((~both_near & ~use_polar).unsqueeze(-1), p_hat, zero_p)
    cos_num_mix_s = torch.where(
        very_far_u,
        tlf_s * (p_hat_mix * v_sm).sum(dim=-1) - nu_s * t_vn,
        t_un * (p_hat_mix * cf_s).sum(dim=-1) - ru_sm * trf_s,
    )
    nz_m = (delta_dir_s.detach() > 0) | torch.isnan(delta_dir_s.detach())
    safe_dm = torch.where(nz_m, delta_dir_s, torch.ones_like(delta_dir_s))
    den_mix_s = torch.where(nz_m, torch.sqrt(safe_dm * (safe_dm + 2.0 * inv_sm_u)), torch.ones_like(delta_dir_s))
    ratio_mix = torch.where(nz_m, cos_num_mix_s / den_mix_s, torch.zeros_like(cos_num_mix_s))

    ratio_non_cart = torch.where(use_polar, ratio_polar, ratio_mix)
    if torch.is_grad_enabled():
        cos_val_nc = safe_clamp(ratio_non_cart, -1.0 + eps, 1.0 - eps)
    else:
        cos_val_nc = safe_clamp(ratio_non_cart, -1.0, 1.0)
    ext = torch.where(both_near, ext_cart, torch.acos(cos_val_nc))
    out_clean = safe_clamp_min(ext - aper, 0.0)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_row, bad_row, True, parent_raw, child_raw)
    return _cast_back_lowp(out, orig_dtype)


def disk_subsumption_margin(
    parent: torch.Tensor,
    child: torch.Tensor,
    curvature: float = 0.05,
    *,
    geometry: str = "lorentz",
    distance_scale: float = 1.0,
) -> torch.Tensor:
    """Ball / Disk inclusion margin r_p - (d_M(z_p, z_c) + r_c) in Euclidean, Poincaré, or Lorentz space. Positive = contained."""
    g = normalize_geometry(geometry)
    if g not in ("euclidean", "hyperbolic", "lorentz"):
        raise ValueError(f"disk_subsumption_margin supports euclidean, poincare, or lorentz geometry, got {geometry!r}")
    ds = _check_distance_scale(distance_scale)
    if g in ("hyperbolic", "lorentz"):
        curvature = _check_curvature(curvature)
    if parent.ndim < 1 or child.ndim < 1 or parent.shape[-1] < 2 or child.shape[-1] < 2:
        raise ValueError("Disk coordinates must have trailing dimension >= 2 (center + radius)")
    orig_dtype = torch.result_type(parent, child)
    comp_dtype = _comp_dtype(orig_dtype)
    p_c = _safe_upcast_lowp(parent).to(comp_dtype)
    c_c = _safe_upcast_lowp(child).to(comp_dtype)
    d = _geom_distance(p_c[..., :-1], c_c[..., :-1], geometry=g, curvature=curvature, distance_scale=ds)
    out = p_c[..., -1] - (d + c_c[..., -1])
    return _cast_back_lowp(out, orig_dtype)


def _cone_inner_radius(aperture: float) -> float:
    return (math.sqrt(1.0 + 4.0 * aperture * aperture) - 1.0) / (2.0 * aperture) + 0.005


def _project_cones_(weight: torch.Tensor, c: float, r_min: float, r_max: float = 0.985, root_idx: int | None = None):
    with torch.no_grad():
        orig_dtype = weight.dtype
        w_c = _safe_upcast_lowp(weight)
        s = math.sqrt(c)
        eff_rmax = float(r_max)
        if orig_dtype in (torch.float16, torch.bfloat16) and eff_rmax < 1.0:
            eff_rmax = min(eff_rmax, 1.0 - 2.0 * float(torch.finfo(orig_dtype).eps))
        min_n, max_n = r_min / s, eff_rmax / s
        tiny = float(torch.finfo(w_c.dtype).tiny) * 16.0
        scale_w = w_c.abs().amax(dim=-1, keepdim=True)
        is_zero = scale_w <= tiny
        if is_zero.any():
            fallback = torch.zeros_like(w_c)
            fallback[:, 0] = min_n
            w_c = torch.where(is_zero, fallback, w_c)
            scale_w = w_c.abs().amax(dim=-1, keepdim=True)
        safe_sw = safe_clamp_min(scale_w, tiny)
        x_s = w_c / safe_sw
        n_s = torch.linalg.vector_norm(x_s, dim=-1, keepdim=True)
        too_big = (n_s * safe_sw > max_n) if max_n >= 1.0 else (n_s > max_n / safe_sw)
        too_small = (n_s * safe_sw < min_n) if min_n >= 1.0 else (n_s < min_n / safe_sw)
        out = torch.where(too_big, (max_n / n_s) * x_s, torch.where(too_small, (min_n / n_s) * x_s, w_c))
        if root_idx is not None:
            v = out[root_idx]
            sv = v.abs().amax()
            if float(sv.item()) <= tiny:
                v.zero_()
                v[0] = min_n
            else:
                v_s = v / sv
                vn_s = torch.linalg.vector_norm(v_s)
                out[root_idx] = (min_n / safe_clamp_min(vn_s, tiny)) * v_s
        res = _cast_back_lowp(out, orig_dtype)
        if orig_dtype in (torch.float16, torch.bfloat16) and float(r_max) < 1.0:
            res = _clamp_lowp_open_ball(res, c)
        weight.copy_(res)


def _project_lorentz_cones_(weight: torch.Tensor, r_lo: float, max_norm: float):
    """Ensure every Lorentz cone point lies in [r_lo, max_norm], replacing zero vectors cleanly without overflow."""
    with torch.no_grad():
        orig_dtype = weight.dtype
        w_c = _safe_upcast_lowp(weight)
        tiny = float(torch.finfo(w_c.dtype).tiny) * 16.0
        scale_w = w_c.abs().amax(dim=-1, keepdim=True)
        is_zero = scale_w <= tiny
        if is_zero.any():
            fallback = torch.zeros_like(w_c)
            fallback[:, 0] = r_lo
            w_c = torch.where(is_zero, fallback, w_c)
            scale_w = w_c.abs().amax(dim=-1, keepdim=True)
        safe_sw = safe_clamp_min(scale_w, tiny)
        x_s = w_c / safe_sw
        n_s = torch.linalg.vector_norm(x_s, dim=-1, keepdim=True)
        too_big = (n_s * safe_sw > max_norm) if max_norm >= 1.0 else (n_s > max_norm / safe_sw)
        too_small = (n_s * safe_sw < r_lo) if r_lo >= 1.0 else (n_s < r_lo / safe_sw)
        out = torch.where(too_big, (max_norm / n_s) * x_s, torch.where(too_small, (r_lo / n_s) * x_s, w_c))
        weight.copy_(_cast_back_lowp(out, orig_dtype))


def split_box_coordinates(embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exported `(..., 2*D)` `[center, log_delta]` Gumbel box tensor into `(box_min, box_max)`."""
    if embeddings.shape[-1] < 2 or embeddings.shape[-1] % 2 != 0:
        raise ValueError("Gumbel box embeddings must have an even trailing dimension")
    half = embeddings.shape[-1] // 2
    center = embeddings[..., :half]
    delta = torch.exp(safe_clamp(embeddings[..., half:], -10.0, 6.0))
    return center - delta, center + delta


def _stable_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Overflow-free logaddexp avoiding PyTorch 2.5 MPS naive exp(a) + exp(b) overflow."""
    m = safe_maximum(a, b)
    return m + torch.log1p(torch.exp(-torch.abs(a - b)))


def _check_box_param(value, name: str, comp_dtype: torch.dtype, *, mult_bound: float = 1.0) -> float:
    if value is None or _is_bool(value) or _is_complex(value) or _is_temporal(value) or getattr(value, "ndim", 0) != 0:
        raise ValueError(f"{name} must be finite and positive")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be finite and positive")
    finfo = torch.finfo(comp_dtype)
    if v < finfo.tiny or (v * mult_bound) > finfo.max or (1.0 / v) > finfo.max:
        raise ValueError(f"{name}={v!r} overflows/underflows {comp_dtype}")
    return v


def box_intersection(
    min_a: torch.Tensor, max_a: torch.Tensor, min_b: torch.Tensor, max_b: torch.Tensor, beta: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = torch.promote_types(torch.result_type(min_a, max_a), torch.result_type(min_b, max_b))
    comp_dtype = _comp_dtype(orig_dtype)
    beta = _check_box_param(beta, "beta", comp_dtype, mult_bound=80.0)
    lo_a = _safe_upcast_lowp(min_a).to(comp_dtype)
    hi_a = _safe_upcast_lowp(max_a).to(comp_dtype)
    lo_b = _safe_upcast_lowp(min_b).to(comp_dtype)
    hi_b = _safe_upcast_lowp(max_b).to(comp_dtype)
    # Overflow-free Gumbel min/max with MPS NaN propagation (preserves exact (0.5, 0.5) tie grad)
    cap_diff = 80.0 * beta
    m_lo = safe_maximum(lo_a, lo_b)
    n_lo = safe_minimum(lo_a, lo_b)
    diff_lo = safe_clamp_max(m_lo - n_lo, cap_diff)
    min_int = m_lo + beta * torch.log1p(torch.exp(-diff_lo / beta))
    m_hi = safe_maximum(hi_a, hi_b)
    n_hi = safe_minimum(hi_a, hi_b)
    diff_hi = safe_clamp_max(m_hi - n_hi, cap_diff)
    max_int = n_hi - beta * torch.log1p(torch.exp(-diff_hi / beta))
    return _cast_back_lowp(min_int, orig_dtype), _cast_back_lowp(max_int, orig_dtype)


class _ClampedSpanOverTemp(torch.autograd.Function):
    """Per-box scaled overflow/subnormal-free clamped (hi - lo) / temp with exact finite backward +-1/temp."""

    @staticmethod
    def forward(ctx, lo: torch.Tensor, hi: torch.Tensor, temp: float, cap_u: float) -> torch.Tensor:
        bad = (~torch.isfinite(lo)) | (~torch.isfinite(hi))
        lo_f = torch.where(bad, torch.zeros_like(lo), lo)
        hi_f = torch.where(bad, torch.zeros_like(hi), hi)
        sc = safe_clamp_min(safe_maximum(lo_f.abs(), hi_f.abs()), 1.0)
        span_s = (hi_f / sc) - (lo_f / sc)
        log_cap_u = math.log(cap_u)
        log_st = torch.log(sc) - math.log(temp)
        can_mul = log_st <= log_cap_u
        safe_st = torch.exp(torch.where(can_mul, log_st, torch.zeros_like(log_st)))
        span_abs = span_s.abs()
        span_nz = span_abs > 0
        log_mag = torch.log(torch.where(span_nz, span_abs, torch.ones_like(span_abs))) + log_st
        over_cap = span_nz & (log_mag > log_cap_u)
        val_direct = torch.where(can_mul, span_s * safe_st, torch.zeros_like(span_s))
        val_sat = torch.sign(span_s) * cap_u
        val_mid = torch.where(
            span_nz & (~over_cap),
            torch.sign(span_s) * torch.exp(safe_clamp_max(torch.where(span_nz & (~over_cap), log_mag, torch.zeros_like(log_mag)), log_cap_u)),
            torch.zeros_like(span_s),
        )
        raw = torch.where(can_mul, val_direct, torch.where(over_cap, val_sat, val_mid))
        y = safe_clamp(raw, -cap_u, cap_u)
        out = torch.where(bad, hi - lo, y)
        in_range = (~bad) & (raw.abs() < cap_u)
        ctx.save_for_backward(in_range, bad)
        ctx.temp = temp
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        in_range, bad = ctx.saved_tensors
        inv_t = 1.0 / ctx.temp
        g_cap = 1e290 if grad_out.dtype == torch.float64 else 1e35
        fmax = float(torch.finfo(grad_out.dtype).max)
        fin_g = torch.isfinite(grad_out)
        bound = g_cap * ctx.temp
        in_g = fin_g if bound >= fmax else (fin_g & (grad_out.abs() <= bound))
        g_safe = torch.where(in_g, grad_out, torch.zeros_like(grad_out))
        g_scaled = torch.where(in_g, g_safe * inv_t, torch.sign(grad_out) * g_cap)
        g_scaled = torch.where(fin_g, g_scaled, grad_out)
        g_hi = torch.where(bad, grad_out, torch.where(in_range, g_scaled, torch.zeros_like(grad_out)))
        return -g_hi, g_hi, None, None


def box_log_probability(
    parent_min: torch.Tensor,
    parent_max: torch.Tensor,
    child_min: torch.Tensor,
    child_max: torch.Tensor,
    beta: float = 0.05,
    temp: float = 0.25,
) -> torch.Tensor:
    orig_dtype = torch.promote_types(
        torch.result_type(parent_min, parent_max), torch.result_type(child_min, child_max)
    )
    comp_dtype = _comp_dtype(orig_dtype)
    beta = _check_box_param(beta, "beta", comp_dtype, mult_bound=80.0)
    temp = _check_box_param(temp, "temp", comp_dtype, mult_bound=1.0)
    p_lo_raw = _safe_upcast_lowp(parent_min).to(comp_dtype)
    p_hi_raw = _safe_upcast_lowp(parent_max).to(comp_dtype)
    c_lo_raw = _safe_upcast_lowp(child_min).to(comp_dtype)
    c_hi_raw = _safe_upcast_lowp(child_max).to(comp_dtype)
    if p_lo_raw.shape[-1] == 0:
        return _cast_back_lowp((p_lo_raw + p_hi_raw + c_lo_raw + c_hi_raw).sum(dim=-1) - 1e-7, orig_dtype)
    bad_row = (
        (~torch.isfinite(p_lo_raw.detach())).any(dim=-1)
        | (~torch.isfinite(p_hi_raw.detach())).any(dim=-1)
        | (~torch.isfinite(c_lo_raw.detach())).any(dim=-1)
        | (~torch.isfinite(c_hi_raw.detach())).any(dim=-1)
    )
    bad_exp = bad_row.unsqueeze(-1)
    p_lo = torch.where(bad_exp, torch.zeros_like(p_lo_raw), p_lo_raw)
    p_hi = torch.where(bad_exp, torch.ones_like(p_hi_raw), p_hi_raw)
    c_lo = torch.where(bad_exp, torch.zeros_like(c_lo_raw), c_lo_raw)
    c_hi = torch.where(bad_exp, torch.ones_like(c_hi_raw), c_hi_raw)
    min_int, max_int = box_intersection(p_lo, p_hi, c_lo, c_hi, beta=beta)

    # Per-dimension overflow-free log-volume difference (handles huge coords & extreme beta/temp without 0*inf=NaN)
    sc = safe_clamp_min(
        safe_maximum(safe_maximum(min_int.abs(), max_int.abs()), safe_maximum(c_lo.abs(), c_hi.abs())),
        1.0,
    ).detach()
    big_sc = 1e140 if comp_dtype == torch.float64 else 1e15
    cap_u = 1e290 if comp_dtype == torch.float64 else 1e30
    log_cap_u = math.log(cap_u)
    log_temp = math.log(temp)
    log_gamma_shift = math.log(2.0 * EULER_GAMMA) + math.log(beta) - log_temp
    gamma_shift = cap_u if log_gamma_shift >= log_cap_u else math.exp(log_gamma_shift)

    span_int_s = (max_int / sc) - (min_int / sc)
    span_c_s = (c_hi / sc) - (c_lo / sc)
    g_s = (2.0 * EULER_GAMMA * beta) / sc
    adj_int_s = span_int_s - g_s
    adj_c_s = span_c_s - g_s
    log_sc_over_temp = torch.log(sc) - log_temp
    is_huge_pos = ((sc > big_sc) | (log_sc_over_temp > math.log(big_sc))) & (adj_int_s > 1e-6) & (adj_c_s > 1e-6)

    def _dim_log_sp(lo: torch.Tensor, hi: torch.Tensor, mask_skip: torch.Tensor) -> torch.Tensor:
        lo_m = torch.where(mask_skip, torch.zeros_like(lo), lo)
        hi_m = torch.where(mask_skip, torch.ones_like(hi), hi)
        term1 = _ClampedSpanOverTemp.apply(lo_m, hi_m, temp, cap_u)
        u_raw = term1 - gamma_shift
        u = safe_clamp(u_raw, -cap_u, cap_u)
        # Switch at -10 (where softplus(-10)=4.54e-5 on CPU & MPS); asymptotic u - 0.5*exp(u) + (5/24)*exp(2u) is C^1 to <2e-14
        u_hi = safe_clamp_min(u, -10.0)
        u_lo = safe_clamp_max(u, -10.0)
        return torch.where(
            u > -10.0,
            torch.log(F.softplus(u_hi)),
            u - 0.5 * torch.exp(u_lo) + (5.0 / 24.0) * torch.exp(2.0 * u_lo),
        )

    dim_diff_std = _dim_log_sp(min_int, max_int, is_huge_pos) - _dim_log_sp(c_lo, c_hi, is_huge_pos)
    dim_diff_huge = torch.log(safe_clamp_min(adj_int_s, 1e-30)) - torch.log(safe_clamp_min(adj_c_s, 1e-30))
    dim_diff = torch.where(is_huge_pos, dim_diff_huge, dim_diff_std)
    out_clean = safe_clamp_max(torch.sum(dim_diff, dim=-1), -1e-7)
    out = _IsolateBadRows.apply(
        out_clean, torch.full_like(out_clean, torch.nan), bad_row, bad_row, True, p_lo_raw, p_hi_raw, c_lo_raw, c_hi_raw
    )
    return _cast_back_lowp(out, orig_dtype)


# ---------------------------------------------------------------------------
# Transitive Closure & Shared Sampling Utilities
# ---------------------------------------------------------------------------

def transitive_closure_pairs(dataset):
    """Build exact DAG transitive closure, hop distances, multi-hop split, blocked negative index, and min-depth."""
    n = dataset.num_nodes
    edges = dataset.edges_list.cpu().numpy().astype(np.int64)
    parents = [[] for _ in range(n)]
    children = [[] for _ in range(n)]
    for p, c in edges:
        parents[int(c)].append(int(p))
        children[int(p)].append(int(c))

    in_deg = [len(parents[i]) for i in range(n)]
    queue = deque(i for i in range(n) if in_deg[i] == 0)
    topo = []
    min_depth = np.zeros(n, dtype=np.int32)
    while queue:
        u = queue.popleft()
        topo.append(u)
        for v in children[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                min_depth[v] = min(min_depth[p] for p in parents[v]) + 1
                queue.append(v)
    if len(topo) != n:
        raise ValueError("Transitive-closure SOTA methods require a directed acyclic parent-to-child graph")

    anc_hops: list[dict[int, int]] = [{} for _ in range(n)]
    for u in topo:
        acc: dict[int, int] = {}
        for p in parents[u]:
            acc[p] = 1
            for a, h in anc_hops[p].items():
                nh = h + 1
                prev = acc.get(a)
                if prev is None or nh < prev:
                    acc[a] = nh
        anc_hops[u] = acc

    tc_anc, tc_desc, tc_hop_list = [], [], []
    for desc in range(n):
        hops_d = anc_hops[desc]
        if hops_d:
            for anc in sorted(hops_d):
                tc_anc.append(anc)
                tc_desc.append(desc)
                tc_hop_list.append(hops_d[anc])

    direct_p = edges[:, 0] if len(edges) else np.empty(0, dtype=np.int64)
    direct_c = edges[:, 1] if len(edges) else np.empty(0, dtype=np.int64)
    tc_anc_arr = np.asarray(tc_anc, dtype=np.int64)
    tc_desc_arr = np.asarray(tc_desc, dtype=np.int64)
    tc_hop = np.asarray(tc_hop_list, dtype=np.int32)

    keys_fwd = tc_anc_arr * n + tc_desc_arr
    is_direct = tc_hop == 1

    keys_rev = tc_desc_arr * n + tc_anc_arr
    self_keys = np.arange(n, dtype=np.int64) * (n + 1)
    blocked_sorted = np.unique(np.concatenate([keys_fwd, keys_rev, self_keys]))
    blocked_src = blocked_sorted // n
    blocked_counts = np.bincount(blocked_src, minlength=n)
    has_neg = blocked_counts < n

    return {
        "n": n,
        "min_depth": min_depth,
        "direct_p": direct_p,
        "direct_c": direct_c,
        "tc_anc": tc_anc_arr,
        "tc_desc": tc_desc_arr,
        "tc_hop": tc_hop,
        "mh_anc": tc_anc_arr[~is_direct],
        "mh_desc": tc_desc_arr[~is_direct],
        "mh_hop": tc_hop[~is_direct],
        "blocked_sorted": blocked_sorted,
        "has_neg": has_neg,
    }


def _sample_masked_negatives(sources: np.ndarray, n_nodes: int, n_neg: int, blocked_sorted: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    negs = rng.integers(0, n_nodes, size=(len(sources), n_neg), dtype=np.int64)
    if n_nodes <= 1:
        return negs
    keys = sources[:, None] * n_nodes + negs
    pos = np.searchsorted(blocked_sorted, keys)
    bad = (pos < len(blocked_sorted)) & (blocked_sorted[np.minimum(pos, len(blocked_sorted) - 1)] == keys)
    for _ in range(6):
        if not np.any(bad):
            break
        n_bad = int(np.sum(bad))
        negs[bad] = rng.integers(0, n_nodes, size=n_bad, dtype=np.int64)
        bad_rows, bad_cols = np.where(bad)
        keys_b = sources[bad_rows] * n_nodes + negs[bad_rows, bad_cols]
        pos_b = np.searchsorted(blocked_sorted, keys_b)
        still_bad = (pos_b < len(blocked_sorted)) & (blocked_sorted[np.minimum(pos_b, len(blocked_sorted) - 1)] == keys_b)
        bad[bad_rows[~still_bad], bad_cols[~still_bad]] = False
    if np.any(bad):
        all_nodes = np.arange(n_nodes, dtype=np.int64)
        bad_rows, bad_cols = np.where(bad)
        cache = {}
        for r, c_idx in zip(bad_rows.tolist(), bad_cols.tolist()):
            src = int(sources[r])
            pool = cache.get(src)
            if pool is None:
                lo = int(np.searchsorted(blocked_sorted, src * n_nodes, side="left"))
                hi = int(np.searchsorted(blocked_sorted, (src + 1) * n_nodes, side="left"))
                blocked_targets = blocked_sorted[lo:hi] - src * n_nodes
                mask = np.ones(n_nodes, dtype=bool)
                mask[blocked_targets] = False
                pool = all_nodes[mask]
                cache[src] = pool
            if len(pool):
                negs[r, c_idx] = pool[int(rng.integers(0, len(pool)))]
    return negs


def _inject_masked_siblings(
    sources: np.ndarray,
    negs: np.ndarray,
    n_nodes: int,
    blocked_sorted: np.ndarray,
    sib_table: np.ndarray | None,
    sib_len: np.ndarray | None,
    hard_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace up to `hard_frac` of negative slots with non-blocked sibling hard negatives."""
    if sib_table is None or sib_len is None or hard_frac <= 0.0 or negs.shape[1] == 0:
        return negs
    n_hard = max(1, int(round(negs.shape[1] * hard_frac)))
    lens = sib_len[sources]
    has = lens > 0
    if not np.any(has):
        return negs
    h_rows = np.flatnonzero(has)
    slots = rng.integers(0, lens[h_rows, None], size=(len(h_rows), n_hard))
    cand = sib_table[sources[h_rows, None], slots].astype(np.int64)
    keys = sources[h_rows, None] * n_nodes + cand
    pos = np.searchsorted(blocked_sorted, keys)
    is_blocked = (pos < len(blocked_sorted)) & (blocked_sorted[np.minimum(pos, len(blocked_sorted) - 1)] == keys)
    negs[h_rows, :n_hard] = np.where(is_blocked, negs[h_rows, :n_hard], cand)
    return negs


def _sample_hard_sibling_tensor(anchors: torch.Tensor, n_nodes: int, sib_table: torch.Tensor, sib_len: torch.Tensor, frac: float) -> torch.Tensor:
    unif = torch.randint(0, n_nodes, (len(anchors),), device=anchors.device, dtype=torch.long)
    if frac <= 0.0:
        return unif
    lens = sib_len[anchors]
    use_sib = (lens > 0) & (torch.rand(len(anchors), device=anchors.device) < frac)
    if not use_sib.any():
        return unif
    lens_safe = lens.clamp(min=1)
    slot = torch.minimum(
        (torch.rand(len(anchors), device=anchors.device) * lens_safe.to(torch.float32)).long(),
        (lens_safe - 1).long(),
    )
    sibs = sib_table[anchors, slot].long()
    return torch.where(use_sib, sibs, unif)


def _landmark_basis_for_sota(dataset, root, n_landmarks, seed):
    from context.landmarks import landmark_distances
    budget = max(2, min(int(n_landmarks), dataset.num_nodes))
    return landmark_distances(dataset, root, budget, seed)


def _lhydra_init_coords(dataset, basis, dim, geometry, curvature, root, seed, *, prod_spec=None, edge_length=None, distance_scale=1.0):
    """Initialize coordinates from closed-form LMDS / L-Hydra in ANY of the 4 geometries."""
    from context.args import Args
    from context.landmarks import fit_coordinates

    g = normalize_geometry(geometry)
    ds_eff = float(distance_scale) if g == "euclidean" else 1.0
    gparams = []
    if g == "product" and prod_spec is not None:
        slices, bgeoms, bcurvs, bweights = prod_spec
        gparams = [
            "block_geometries=" + ",".join(bgeoms),
            "block_dims=" + ",".join(str(e - s) for s, e in slices),
            "block_curvatures=" + ",".join(str(x) for x in bcurvs),
            "block_weights=" + ",".join(str(x) for x in bweights),
        ]
    tmp_args = Args(training_method="landmark", geometry=g, geometry_param=gparams, embedding_dim=dim,
                    curvature=curvature or 0.05, euclidean_distance_scale=ds_eff, seed=seed, device="cpu",
                    landmark_edge_length=edge_length,
                    euclidean_root="fixed" if (g == "euclidean" and root is not None) else "trainable")
    mdl, _ = fit_coordinates(basis, tmp_args, root)
    pts = mdl.coordinates().detach().cpu().clone()
    rng = np.random.default_rng(seed)
    lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
    hi_f32 = 1e35
    if g == "product" and prod_spec is not None:
        slices, bgeoms, bcurvs, bweights = prod_spec
        alpha_m = _product_global_scale(prod_spec)
        curved_bws = [float(bw) for bg, bw in zip(bgeoms, bweights) if normalize_geometry(bg) in ("hyperbolic", "lorentz")]
        ref_sw = math.sqrt(max(curved_bws)) if curved_bws else math.sqrt(max(float(bw) for bw in bweights))
        noise = np.empty(pts.shape, dtype=np.float32)
        for (s, e), bg, bc, bw in zip(slices, bgeoms, bcurvs, bweights):
            bg_n = normalize_geometry(bg)
            if bg_n in ("hyperbolic", "lorentz"):
                sc_jit = max(1.0, math.sqrt(bc)) if edge_length is not None else math.sqrt(bc)
                jit_b = max(lo_f32, min(hi_f32, 0.005 / (sc_jit * math.sqrt(max(1, e - s)))))
            else:
                euc_sc_b = max(1e-35, min(1e35, (alpha_m * math.sqrt(float(bw))) if edge_length is None else (math.sqrt(float(bw)) / ref_sw)))
                jit_b = max(lo_f32, min(hi_f32, 0.015 / euc_sc_b))
            noise[:, s:e] = rng.normal(0.0, jit_b, size=(pts.shape[0], e - s)).astype(np.float32)
        pts = pts + torch.from_numpy(noise)
    else:
        if g in ("hyperbolic", "lorentz"):
            sc_jit = max(1.0, math.sqrt(curvature)) if edge_length is not None else math.sqrt(curvature)
            jit = max(lo_f32, min(hi_f32, 0.005 / (sc_jit * math.sqrt(max(1, dim)))))
        else:
            jit = max(lo_f32, min(hi_f32, 0.015 / max(1e-35, min(1e35, ds_eff))))
        pts = pts + torch.from_numpy(rng.normal(0.0, jit, size=pts.shape).astype(np.float32))
    _project_geom_(pts, g, curvature, root, prod_spec=prod_spec)
    return pts


# ---------------------------------------------------------------------------
# 1. Contrastive (pairs="transitive", all 4 geometries!)
# ---------------------------------------------------------------------------

def _run_transitive_sampled(dag, dataset, *, geometry, dim, curvature, root, euclidean_root, distance_scale,
                            epochs, lr, batch_size, n_neg, cfg, device, seed, basis=None, prod_spec=None, rel_bundle=None):
    n = dag["n"]
    geom = normalize_geometry(geometry)
    anchor = None if (geom == "euclidean" and euclidean_root == "trainable") else root
    rng = np.random.default_rng(seed)
    tc_cap = 500_000 if cfg.samples_per_epoch is None else cfg.samples_per_epoch

    if cfg.init_mode == "landmark" or cfg.stress_weight > 0:
        if basis is None:
            basis = _landmark_basis_for_sota(dataset, root, cfg.landmarks, seed)

    alpha_m = _product_global_scale(prod_spec) if (geom == "product" and prod_spec is not None) else 1.0
    ds_eff = float(distance_scale) if geom == "euclidean" else 1.0
    with scoped_torch_seed(seed, device):
        emb = nn.Embedding(n, dim).to(device)
        with torch.no_grad():
            if cfg.init_mode == "landmark" and basis is not None:
                init_pts = _lhydra_init_coords(
                    dataset, basis, dim, geom, curvature, root, seed, prod_spec=prod_spec, distance_scale=ds_eff
                )
                emb.weight.copy_(init_pts.to(device))
            else:
                lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
                hi_f32 = 1e35
                if geom in ("hyperbolic", "lorentz"):
                    sc_i = max(lo_f32, min(hi_f32, 0.005 / (math.sqrt(curvature) * math.sqrt(max(1, dim)))))
                    emb.weight.uniform_(-1.0, 1.0)
                    emb.weight.copy_(_mul_by_pos_float_safe(emb.weight, sc_i))
                elif geom == "product" and prod_spec is not None:
                    slices, bgeoms, bcurvs, bweights = prod_spec
                    for (s, e), bg, bc, bw in zip(slices, bgeoms, bcurvs, bweights):
                        bg_n = normalize_geometry(bg)
                        euc_sc_b = max(1e-35, min(1e35, alpha_m * math.sqrt(float(bw))))
                        sc_b = (
                            max(lo_f32, min(hi_f32, 0.005 / (math.sqrt(bc) * math.sqrt(max(1, e - s)))))
                            if bg_n in ("hyperbolic", "lorentz")
                            else max(lo_f32, min(hi_f32, 1e-3 / euc_sc_b))
                        )
                        blk_u = emb.weight[:, s:e]
                        blk_u.uniform_(-1.0, 1.0)
                        blk_u.copy_(_mul_by_pos_float_safe(blk_u, sc_b))
                else:
                    sc_e = max(lo_f32, min(hi_f32, 1e-3 / max(1e-35, min(1e35, ds_eff))))
                    emb.weight.uniform_(-1.0, 1.0)
                    emb.weight.copy_(_mul_by_pos_float_safe(emb.weight, sc_e))
                _project_geom_(emb.weight, geom, curvature, anchor, prod_spec=prod_spec)
            if anchor is not None:
                emb.weight[anchor].zero_()

    direct_p, direct_c = dag["direct_p"], dag["direct_c"]
    mh_p, mh_c, mh_h = dag["mh_anc"], dag["mh_desc"], dag["mh_hop"]
    if len(mh_h):
        keep_h = mh_h <= cfg.max_hop
        mh_p, mh_c, mh_h = mh_p[keep_h], mh_c[keep_h], mh_h[keep_h]
    blocked = dag["blocked_sorted"]
    has_neg = dag["has_neg"]

    dp_m, dc_m = has_neg[direct_p], has_neg[direct_c]
    mhp_m = has_neg[mh_p] if len(mh_p) else np.empty(0, dtype=bool)
    mhc_m = has_neg[mh_c] if len(mh_c) else np.empty(0, dtype=bool)
    f_dp, f_dc = direct_p[dp_m], direct_c[dp_m]
    r_dp, r_dc = direct_c[dc_m], direct_p[dc_m]
    f_mhp, f_mhc, f_mhh = mh_p[mhp_m], mh_c[mhp_m], mh_h[mhp_m]
    r_mhp, r_mhc, r_mhh = mh_c[mhc_m], mh_p[mhc_m], mh_h[mhc_m]

    if len(f_dp) + len(r_dp) + len(f_mhp) + len(r_mhp) == 0:
        return emb.weight.detach().cpu().numpy().astype(np.float32), []

    lm_rows_t = torch.from_numpy(basis.rows.astype(np.int64)).to(device) if basis is not None else None
    lm_hops_t = torch.from_numpy(basis.hops.T.astype(np.float32)) if basis is not None else None
    sib_table_np, sib_len_np = (build_sibling_table(dataset, seed=seed, blocked_sorted=blocked) if cfg.hard_negative_fraction > 0 else (None, None))
    co_p_t = torch.from_numpy(rel_bundle["co_attr_pairs"].astype(np.int64)).to(device) if (rel_bundle and len(rel_bundle["co_attr_pairs"])) else None
    dist_scale = nn.Parameter(torch.tensor(0.35, device=device))

    opt = ManifoldAdam(
        emb.weight,
        [dist_scale],
        lr=lr,
        geometry=geom,
        curvature=curvature,
        prod_spec=prod_spec,
        riemannian_grad=cfg.riemannian_grad,
        max_poincare_scaled=0.985,
        max_lorentz_scaled=40.0,
        root_idx=anchor,
        clip_grad_norm=2.0,
        euc_block_scale=(ds_eff if geom == "euclidean" else alpha_m),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

    def _dist(a, b):
        return _geom_distance(a, b, geom, curvature, distance_scale, prod_spec=prod_spec, unit_scale=True)

    losses = []
    with scoped_torch_seed(seed, device):
        for _ in range(epochs):
            parts_s = [f_dp, r_dp]
            parts_t = [f_dc, r_dc]
            parts_h = [np.ones(len(f_dp), dtype=np.float32), np.ones(len(r_dp), dtype=np.float32)]
            parts_fwd = [np.ones(len(f_dp), dtype=bool), np.zeros(len(r_dp), dtype=bool)]
            if len(f_mhp):
                if tc_cap > 0 and len(f_mhp) > max(1, tc_cap // 2):
                    idx_f = rng.choice(len(f_mhp), size=max(1, tc_cap // 2), replace=False)
                    parts_s.append(f_mhp[idx_f]); parts_t.append(f_mhc[idx_f])
                    parts_h.append(f_mhh[idx_f].astype(np.float32)); parts_fwd.append(np.ones(len(idx_f), dtype=bool))
                else:
                    parts_s.append(f_mhp); parts_t.append(f_mhc)
                    parts_h.append(f_mhh.astype(np.float32)); parts_fwd.append(np.ones(len(f_mhp), dtype=bool))
            if len(r_mhp):
                if tc_cap > 0 and len(r_mhp) > max(1, tc_cap // 2):
                    idx_r = rng.choice(len(r_mhp), size=max(1, tc_cap // 2), replace=False)
                    parts_s.append(r_mhp[idx_r]); parts_t.append(r_mhc[idx_r])
                    parts_h.append(r_mhh[idx_r].astype(np.float32)); parts_fwd.append(np.zeros(len(idx_r), dtype=bool))
                else:
                    parts_s.append(r_mhp); parts_t.append(r_mhc)
                    parts_h.append(r_mhh.astype(np.float32)); parts_fwd.append(np.zeros(len(r_mhp), dtype=bool))

            src_all = np.concatenate(parts_s)
            dst_all = np.concatenate(parts_t)
            hop_all = np.concatenate(parts_h)
            fwd_all = np.concatenate(parts_fwd)
            perm = rng.permutation(len(src_all))
            src_all, dst_all, hop_all, fwd_all = src_all[perm], dst_all[perm], hop_all[perm], fwd_all[perm]

            total_loss = torch.zeros((), device=device)
            for start in range(0, len(src_all), batch_size):
                sb = src_all[start:start + batch_size]
                db = dst_all[start:start + batch_size]
                hb = torch.from_numpy(hop_all[start:start + batch_size]).to(device)
                fb = torch.from_numpy(fwd_all[start:start + batch_size]).to(device)
                nb = _sample_masked_negatives(sb, n, n_neg, blocked, rng)
                nb = _inject_masked_siblings(sb, nb, n, blocked, sib_table_np, sib_len_np, cfg.hard_negative_fraction, rng)

                s_t = torch.from_numpy(sb).to(device)
                d_t = torch.from_numpy(db).to(device)
                n_t = torch.from_numpy(nb).to(device)
                es, ed, en = emb(s_t), emb(d_t), emb(n_t)

                d_pos = _dist(es, ed)
                d_neg = _dist(es.unsqueeze(1).expand_as(en), en)
                ce = safe_infonce_loss(torch.cat([-d_pos.unsqueeze(1), -d_neg], dim=1), float(cfg.temperature), reduction="none")
                if cfg.hop_weighting == "inverse":
                    wh = 1.0 / safe_clamp_min(hb, 1.0)
                    loss = (ce * wh).sum() / wh.sum()
                else:
                    loss = ce.mean()

                if cfg.target_distance_weight > 0:
                    loss = loss + cfg.target_distance_weight * ((d_pos - F.softplus(dist_scale) * hb) ** 2).mean()
                if cfg.radial_order_weight > 0 and fb.any():
                    if geom == "product" and prod_spec is not None:
                        s0, e0 = prod_spec[0][0]
                        bg0, bc0, bw0 = prod_spec[1][0], prod_spec[2][0], prod_spec[3][0]
                        if bg0 in ("hyperbolic", "lorentz"):
                            rad_scale = math.sqrt(float(bc0))
                            ru = _scaled_euc_norm(es[fb, s0:e0], rad_scale)
                            rv = _scaled_euc_norm(ed[fb, s0:e0], rad_scale)
                        else:
                            ru = _scaled_euc_norm_prod(es[fb, s0:e0], alpha_m, float(bw0))
                            rv = _scaled_euc_norm_prod(ed[fb, s0:e0], alpha_m, float(bw0))
                        r_step = 0.05 if bg0 == "hyperbolic" else 0.1
                    else:
                        rad_scale = math.sqrt(float(curvature)) if geom in ("hyperbolic", "lorentz") else ds_eff
                        ru = _scaled_euc_norm(es[fb], rad_scale)
                        rv = _scaled_euc_norm(ed[fb], rad_scale)
                        r_step = 0.05 if geom == "hyperbolic" else 0.1
                    loss = loss + cfg.radial_order_weight * safe_clamp_min(ru - rv + r_step * hb[fb], 0.0).mean()
                if cfg.stress_weight > 0 and lm_rows_t is not None and lm_hops_t is not None:
                    bn = min(1024, len(sb))
                    ns = s_t[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _dist(emb(ns), emb(lm_rows_t[lcol]))
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()
                if co_p_t is not None and geom == "product" and prod_spec is not None and len(prod_spec[0]) >= 2:
                    s_last, e_last = prod_spec[0][-1]
                    bg_last, bc_last, bw_last = prod_spec[1][-1], prod_spec[2][-1], prod_spec[3][-1]
                    bs_r = min(1024, len(co_p_t))
                    ri = torch.randint(0, len(co_p_t), (bs_r,), device=device)
                    ru_r, rv_r = co_p_t[ri, 0], co_p_t[ri, 1]
                    rn_r = torch.randint(0, n, (bs_r, min(10, n)), device=device)
                    bad_rr = (rn_r == rv_r.unsqueeze(1)) | (rn_r == ru_r.unsqueeze(1))
                    eu_l = emb(ru_r)[:, s_last:e_last]
                    ev_l = emb(rv_r)[:, s_last:e_last]
                    en_l = emb(rn_r)[:, :, s_last:e_last]
                    if bg_last == "euclidean":
                        log_ds_last = math.log(float(alpha_m)) + 0.5 * math.log(float(bw_last))
                        if -700.0 <= log_ds_last <= 700.0:
                            ds_last = math.exp(log_ds_last)
                            dp_r = _scaled_euc_dist(eu_l, ev_l, ds_last)
                            dn_r = _scaled_euc_dist(eu_l.unsqueeze(1).expand_as(en_l), en_l, ds_last)
                        else:
                            s_bw_l = math.sqrt(float(bw_last))
                            dp_r = _mul_by_pos_float_safe(_scaled_euc_dist(eu_l, ev_l, s_bw_l), float(alpha_m))
                            dn_r = _mul_by_pos_float_safe(_scaled_euc_dist(eu_l.unsqueeze(1).expand_as(en_l), en_l, s_bw_l), float(alpha_m))
                    else:
                        dp_r = _geom_distance(eu_l, ev_l, bg_last, bc_last, distance_scale=1.0, unit_scale=True)
                        dn_r = _geom_distance(eu_l.unsqueeze(1).expand_as(en_l), en_l, bg_last, bc_last, distance_scale=1.0, unit_scale=True)
                    loss = loss + 0.6 * safe_infonce_loss(torch.cat([-dp_r.unsqueeze(1), -dn_r], dim=1), 0.28, bad_neg=bad_rr)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += loss.detach() * len(sb)
            sched.step()
            avg_loss = float(total_loss.item()) / len(src_all)
            if not math.isfinite(avg_loss):
                raise FloatingPointError("Non-finite contrastive (transitive) loss")
            losses.append(avg_loss)

    return emb.weight.detach().cpu().numpy().astype(np.float32), losses


# ---------------------------------------------------------------------------
# 2. Dual-Context Metric-Hierarchy (ALL 4 geometries + optional disk radius!)
# ---------------------------------------------------------------------------

def _run_dual_context(dag, dataset, args, cfg, root, device, rel_bundle=None, lex_bundle=None, prod_spec=None):
    n, d = dag["n"], args.embedding_dim
    geom = normalize_geometry(args.geometry)
    has_disk = cfg.disk_weight > 0.0 and geom in ("euclidean", "hyperbolic", "lorentz")
    coord_dim = d - 1 if has_disk else d
    c = float(args.curvature) if geom in ("hyperbolic", "lorentz") else None

    min_depth, ic = compute_dag_depth_and_ic(dataset)
    basis = _landmark_basis_for_sota(dataset, root, cfg.landmarks, args.seed) if (cfg.stress_weight > 0 or geom in ("hyperbolic", "lorentz")) else None
    sib_table, sib_len = build_sibling_table(dataset, seed=args.seed, blocked_sorted=dag["blocked_sorted"])
    sib_table_t = torch.from_numpy(sib_table).to(device)
    sib_len_t = torch.from_numpy(sib_len).to(device)

    anc_all, desc_all, hop_all = dag["tc_anc"], dag["tc_desc"], dag["tc_hop"]
    if len(hop_all):
        keep = hop_all <= cfg.max_hop
        anc_all, desc_all, hop_all = anc_all[keep], desc_all[keep], hop_all[keep]
    e1_u = torch.from_numpy(dag["direct_p"]).to(device)
    e1_v = torch.from_numpy(dag["direct_c"]).to(device)

    if not len(anc_all):
        out = np.zeros((n, d), dtype=np.float32)
        if has_disk:
            out[:, -1] = 1.0
        return out, []

    alpha_m = _product_global_scale(prod_spec) if (geom == "product" and prod_spec is not None) else 1.0
    dist_mult = float(args.euclidean_distance_scale) if geom == "euclidean" else 1.0
    with scoped_torch_seed(args.seed, device):
        rng = np.random.default_rng(args.seed)
        if geom == "lorentz" and basis is not None:
            z0 = _lhydra_init_coords(dataset, basis, coord_dim, "lorentz", c, root, args.seed)
            mean_n = float(_safe_norm(z0).mean().item())
            target_n = 0.5 / math.sqrt(c)
            if mean_n > target_n and math.isfinite(mean_n):
                z0 = _mul_by_pos_float_safe(z0, target_n / mean_n)
            emb = nn.Parameter(z0.to(device))
        elif geom == "hyperbolic":
            lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
            sc_h = max(lo_f32, min(1e35, 0.02 / (math.sqrt(c) * math.sqrt(max(1, coord_dim)))))
            z0 = _mul_by_pos_float_safe(torch.randn(n, coord_dim), sc_h)
            _project_ball_(z0, c, 0.95, None)
            emb = nn.Parameter(z0.to(device))
        elif geom == "product" and prod_spec is not None:
            lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
            z0 = torch.empty(n, coord_dim)
            slices, bgeoms, bcurvs, bweights = prod_spec
            for (s, e), bg, bc, bw in zip(slices, bgeoms, bcurvs, bweights):
                bg_n = normalize_geometry(bg)
                euc_sc_b = max(1e-35, min(1e35, alpha_m * math.sqrt(float(bw))))
                sc_b = (
                    max(lo_f32, min(1e35, 0.05 / (math.sqrt(bc) * math.sqrt(max(1, e - s)))))
                    if bg_n in ("hyperbolic", "lorentz")
                    else max(lo_f32, min(1e35, 0.05 / euc_sc_b))
                )
                z0[:, s:e] = _mul_by_pos_float_safe(torch.randn(n, e - s), sc_b)
            _project_geom_(z0, "product", None, None, prod_spec=prod_spec)
            emb = nn.Parameter(z0.to(device))
        else:
            lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
            sc_e = max(lo_f32, min(1e35, 0.12 / max(1e-35, min(1e35, dist_mult))))
            emb = nn.Parameter(_mul_by_pos_float_safe(torch.randn(n, coord_dim, device=device), sc_e))

        anc_ctx = nn.Parameter(torch.randn(n, coord_dim, device=device) * 0.1)
        ic_head = nn.Linear(coord_dim, 2).to(device)
        dist_scale = nn.Parameter(torch.tensor(0.35, device=device))
        params = [emb, anc_ctx, dist_scale] + list(ic_head.parameters())

        if has_disk:
            init_r = safe_clamp_min(4.5 - 0.30 * torch.from_numpy(min_depth.astype(np.float32)).to(device), 0.2)
            raw_r = nn.Parameter(torch.log(torch.expm1(init_r)))
            params.append(raw_r)
        else:
            raw_r = None

        triples_t = co_p_t = dir_p_t = attr_ctx = None
        if rel_bundle is not None:
            if len(rel_bundle["triples"]):
                triples_t = torch.from_numpy(rel_bundle["triples"].astype(np.int64)).to(device)
                attr_ctx = nn.Parameter(torch.randn(rel_bundle["n_attrs"], coord_dim, device=device) * 0.1)
                params.append(attr_ctx)
            if len(rel_bundle["co_attr_pairs"]):
                co_p_t = torch.from_numpy(rel_bundle["co_attr_pairs"].astype(np.int64)).to(device)
            if len(rel_bundle["direct_pairs"]):
                dir_p_t = torch.from_numpy(rel_bundle["direct_pairs"][:, :2].astype(np.int64)).to(device)

        lex_p_t = lex_ctx = None
        if lex_bundle is not None and len(lex_bundle["pairs"]):
            lex_p_t = torch.from_numpy(lex_bundle["pairs"].astype(np.int64)).to(device)
            lex_ctx = nn.Parameter(torch.randn(lex_bundle["n_vocab"], coord_dim, device=device) * 0.1)
            params.append(lex_ctx)

        ic_t = torch.from_numpy(ic.astype(np.float32)).to(device)
        depth_norm = torch.from_numpy((min_depth / max(1.0, float(min_depth.max()))).astype(np.float32)).to(device)
        lm_rows_t = torch.from_numpy(basis.rows.astype(np.int64)).to(device) if basis is not None else None
        lm_hops_t = torch.from_numpy(basis.hops.T.astype(np.float32)) if basis is not None else None

        opt = ManifoldAdam(
            emb,
            [p for p in params if p is not emb],
            lr=args.learning_rate,
            geometry=geom,
            curvature=c,
            prod_spec=prod_spec,
            riemannian_grad=cfg.riemannian_grad,
            max_poincare_scaled=0.985,
            max_lorentz_scaled=30.0,
            root_idx=None,
            clip_grad_norm=2.0,
            euc_block_scale=(dist_mult if geom == "euclidean" else alpha_m),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.learning_rate * 0.08)
        cap = 1_200_000 if cfg.samples_per_epoch is None else cfg.samples_per_epoch
        n_neg = min(max(4, args.negative_samples), max(4, n - 1))

        d_scale_c = math.sqrt(c) if geom in ("hyperbolic", "lorentz") else 1.0
        feat_scale_s = d_scale_c if geom in ("hyperbolic", "lorentz") else dist_mult
        if geom == "product" and prod_spec is not None:
            prod_feat_scales = []
            for (s_b, e_b), bg_b, bc_b, bw_b in zip(prod_spec[0], prod_spec[1], prod_spec[2], prod_spec[3]):
                if bg_b in ("hyperbolic", "lorentz"):
                    prod_feat_scales.append((s_b, e_b, math.sqrt(float(bc_b)), None))
                else:
                    log_sb = math.log(alpha_m) + 0.5 * math.log(float(bw_b))
                    sc_eff = math.exp(log_sb) if log_sb > -700.0 else 0.0
                    prod_feat_scales.append((s_b, e_b, sc_eff, (alpha_m, math.sqrt(float(bw_b)))))
        else:
            prod_feat_scales = None

        def _dist(u_v, v_v):
            return _geom_distance(u_v, v_v, geom, c or 0.05, dist_mult, prod_spec=prod_spec, unit_scale=True)

        def _unit_feat(x_v):
            if prod_feat_scales is not None:
                parts = []
                for s_b, e_b, sc_b, pair_b in prod_feat_scales:
                    xb = x_v[..., s_b:e_b]
                    if sc_b > 0.0:
                        parts.append(_scale_tensor_safe(xb, sc_b))
                    else:
                        a_b, sw_b = pair_b
                        parts.append(_scale_tensor_safe(_scale_tensor_safe(xb, a_b), sw_b))
                return torch.cat(parts, dim=-1)
            return _scale_tensor_safe(x_v, feat_scale_s)

        losses = []
        for _ in range(args.epochs):
            if cap > 0 and len(anc_all) > cap:
                sel = rng.choice(len(anc_all), size=cap, replace=False)
                a_ep, d_ep, h_ep = anc_all[sel], desc_all[sel], hop_all[sel]
            else:
                perm = rng.permutation(len(anc_all))
                a_ep, d_ep, h_ep = anc_all[perm], desc_all[perm], hop_all[perm]

            a_t = torch.from_numpy(a_ep).to(device)
            d_t = torch.from_numpy(d_ep).to(device)
            h_t = torch.from_numpy(h_ep.astype(np.float32)).to(device)
            total_loss = torch.zeros((), device=device)

            for start in range(0, len(a_t), args.batch_size):
                a = a_t[start:start + args.batch_size]
                des = d_t[start:start + args.batch_size]
                h = h_t[start:start + args.batch_size]
                negs = torch.randint(0, n, (len(des), n_neg), device=device)
                ed, ea, en = emb[des], emb[a], emb[negs]

                loss = torch.zeros((), device=device)
                bad_neg = (negs == a.unsqueeze(1)) | (negs == des.unsqueeze(1))
                ed_u = _unit_feat(ed)
                if cfg.ancestor_weight > 0:
                    lp = (ed_u * anc_ctx[a]).sum(dim=-1, keepdim=True)
                    ln = (ed_u.unsqueeze(1) * anc_ctx[negs]).sum(dim=-1)
                    loss = loss + cfg.ancestor_weight * safe_infonce_loss(torch.cat([lp, ln], dim=1), 1.0, bad_neg=bad_neg)

                if cfg.local_weight > 0:
                    dp = _dist(ed, ea)
                    dn = _dist(ed.unsqueeze(1).expand_as(en), en)
                    wh = 1.0 / safe_clamp_min(h, 1.0)
                    loss_mh = (
                        safe_infonce_loss(torch.cat([-dp.unsqueeze(1), -dn], dim=1), float(cfg.temperature), bad_neg=bad_neg, reduction="none") * wh
                    ).sum() / wh.sum()
                    bs1 = min(2048, len(e1_u))
                    ei = torch.randint(0, len(e1_u), (bs1,), device=device)
                    u1, v1 = e1_u[ei], e1_v[ei]
                    n1 = torch.randint(0, n, (bs1, n_neg), device=device)
                    bad_n1 = (n1 == u1.unsqueeze(1)) | (n1 == v1.unsqueeze(1))
                    d1p = _dist(emb[v1], emb[u1])
                    d1n = _dist(emb[v1].unsqueeze(1).expand_as(emb[n1]), emb[n1])
                    loss_1h = safe_infonce_loss(torch.cat([-d1p.unsqueeze(1), -d1n], dim=1), float(cfg.temperature), bad_neg=bad_n1)
                    loss = loss + cfg.local_weight * (0.55 * loss_mh + 0.45 * loss_1h)

                if cfg.stress_weight > 0 and lm_rows_t is not None and lm_hops_t is not None:
                    bn = min(1024, len(des))
                    ns = des[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _dist(emb[ns], emb[lm_rows_t[lcol]])
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()

                if cfg.depth_weight > 0:
                    loss_ic = F.mse_loss(ic_head(ed_u), torch.stack([ic_t[des], depth_norm[des]], dim=-1))
                    sd = 0.8 * depth_norm[des] + 0.2 * ic_t[des]
                    sa = 0.8 * depth_norm[a] + 0.2 * ic_t[a]
                    if geom == "product" and prod_spec is not None:
                        slices_p, bgeoms_p, bcurvs_p, bweights_p = prod_spec
                        loss_rad = torch.zeros((), device=device)
                        for (s_b, e_b), bg_b, bc_b, bw_b in zip(slices_p, bgeoms_p, bcurvs_p, bweights_p):
                            if bg_b == "hyperbolic":
                                sc_b = math.sqrt(float(bc_b))
                                loss_rad = loss_rad + (
                                    F.smooth_l1_loss(_scaled_euc_norm(ed[:, s_b:e_b], sc_b), 0.1 + 0.75 * sd)
                                    + F.smooth_l1_loss(_scaled_euc_norm(ea[:, s_b:e_b], sc_b), 0.1 + 0.75 * sa)
                                )
                            elif bg_b == "lorentz":
                                sc_b = math.sqrt(float(bc_b))
                                frac = math.sqrt(float(e_b - s_b) / max(1.0, float(coord_dim)))
                                loss_rad = loss_rad + (
                                    F.smooth_l1_loss(_scaled_euc_norm(ed[:, s_b:e_b], sc_b), frac * (0.35 + 1.15 * sd))
                                    + F.smooth_l1_loss(_scaled_euc_norm(ea[:, s_b:e_b], sc_b), frac * (0.35 + 1.15 * sa))
                                )
                            else:
                                frac = math.sqrt(float(e_b - s_b) / max(1.0, float(coord_dim)))
                                loss_rad = loss_rad + (
                                    F.smooth_l1_loss(_scaled_euc_norm_prod(ed[:, s_b:e_b], alpha_m, float(bw_b)), frac * (1.0 + 3.2 * sd))
                                    + F.smooth_l1_loss(_scaled_euc_norm_prod(ea[:, s_b:e_b], alpha_m, float(bw_b)), frac * (1.0 + 3.2 * sa))
                                )
                        loss_rad = loss_rad / max(1, len(slices_p))
                    elif geom == "hyperbolic":
                        sc_c = math.sqrt(c)
                        loss_rad = F.smooth_l1_loss(_scaled_euc_norm(ed, sc_c), 0.1 + 0.75 * sd) + F.smooth_l1_loss(_scaled_euc_norm(ea, sc_c), 0.1 + 0.75 * sa)
                    elif geom == "lorentz":
                        sc_c = math.sqrt(c)
                        loss_rad = F.smooth_l1_loss(_scaled_euc_norm(ed, sc_c), 0.35 + 1.15 * sd) + F.smooth_l1_loss(_scaled_euc_norm(ea, sc_c), 0.35 + 1.15 * sa)
                    else:
                        loss_rad = F.smooth_l1_loss(_scaled_euc_norm(ed, dist_mult), 1.0 + 3.2 * sd) + F.smooth_l1_loss(_scaled_euc_norm(ea, dist_mult), 1.0 + 3.2 * sa)
                    loss = loss + cfg.depth_weight * (loss_ic + 0.7 * loss_rad)

                if has_disk and raw_r is not None:
                    sib_neg = _sample_hard_sibling_tensor(a, n, sib_table_t, sib_len_t, 0.5)
                    valid_sn = ((sib_neg != des) & (sib_neg != a)).float()
                    ra, rd, rn = F.softplus(raw_r[a]) + 1e-4, F.softplus(raw_r[des]) + 1e-4, F.softplus(raw_r[sib_neg]) + 1e-4
                    d_ad = _dist(ea, ed)
                    d_an = _dist(ea, emb[sib_neg])
                    neg_term = (safe_clamp_min((ra - (d_an + rn)) + cfg.disk_margin, 0.0) * valid_sn).sum() / safe_clamp_min(valid_sn.sum(), 1.0)
                    loss_disk = (
                        safe_clamp_min(0.1 - (ra - (d_ad + rd)), 0.0).mean()
                        + 0.5 * safe_clamp_min((rd - (d_ad + ra)) + cfg.disk_margin, 0.0).mean()
                        + 0.5 * neg_term
                    )
                    loss = loss + cfg.disk_weight * loss_disk

                if triples_t is not None and attr_ctx is not None and cfg.relation_weight > 0:
                    bs_r = min(2048, len(triples_t))
                    ti = torch.randint(0, len(triples_t), (bs_r,), device=device)
                    t_cf, t_a = triples_t[ti, 0], triples_t[ti, 2]
                    t_an = torch.randint(0, rel_bundle["n_attrs"], (bs_r, min(12, rel_bundle["n_attrs"])), device=device)
                    ecf = _unit_feat(emb[t_cf])
                    lp_r = (ecf * attr_ctx[t_a]).sum(dim=-1, keepdim=True)
                    ln_r = (ecf.unsqueeze(1) * attr_ctx[t_an]).sum(dim=-1)
                    loss = loss + cfg.relation_weight * safe_infonce_loss(torch.cat([lp_r, ln_r], dim=1), 1.0, bad_neg=(t_an == t_a.unsqueeze(1)))

                if cfg.relation_pair_weight > 0:
                    active_pools = [p_arr for p_arr in (co_p_t, dir_p_t) if p_arr is not None and len(p_arr)]
                    if active_pools:
                        pool_w = cfg.relation_pair_weight / len(active_pools)
                        for p_arr in active_pools:
                            bs_p = min(1024, len(p_arr))
                            ri = torch.randint(0, len(p_arr), (bs_p,), device=device)
                            ru, rv = p_arr[ri, 0], p_arr[ri, 1]
                            rn_p = torch.randint(0, n, (bs_p, min(10, n)), device=device)
                            bad_rp = (rn_p == rv.unsqueeze(1)) | (rn_p == ru.unsqueeze(1))
                            dpr = _dist(emb[ru], emb[rv])
                            dnr = _dist(emb[ru].unsqueeze(1).expand_as(emb[rn_p]), emb[rn_p])
                            loss = loss + pool_w * safe_infonce_loss(torch.cat([-dpr.unsqueeze(1), -dnr], dim=1), 0.35, bad_neg=bad_rp)

                if lex_p_t is not None and lex_ctx is not None and cfg.lexical_weight > 0:
                    bs_l = min(2048, len(lex_p_t))
                    li = torch.randint(0, len(lex_p_t), (bs_l,), device=device)
                    l_cf, l_tok = lex_p_t[li, 0], lex_p_t[li, 1]
                    l_tn = torch.randint(0, lex_bundle["n_vocab"], (bs_l, min(12, lex_bundle["n_vocab"])), device=device)
                    ecf = _unit_feat(emb[l_cf])
                    lp_l = (ecf * lex_ctx[l_tok]).sum(dim=-1, keepdim=True)
                    ln_l = (ecf.unsqueeze(1) * lex_ctx[l_tn]).sum(dim=-1)
                    loss = loss + cfg.lexical_weight * safe_infonce_loss(torch.cat([lp_l, ln_l], dim=1), 1.0, bad_neg=(l_tn == l_tok.unsqueeze(1)))

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += loss.detach() * len(des)
            sched.step()
            avg_loss = float(total_loss.item()) / len(a_t)
            if not math.isfinite(avg_loss):
                raise FloatingPointError("Non-finite dual_context loss")
            losses.append(avg_loss)

    with torch.no_grad():
        if has_disk and raw_r is not None:
            rad_export = (F.softplus(raw_r.detach()) + 1e-4) / d_scale_c
            pts = torch.cat([emb.detach(), rad_export.unsqueeze(1)], dim=-1).cpu().numpy().astype(np.float32)
        else:
            pts = emb.detach().cpu().numpy().astype(np.float32)
    return pts, losses


# ---------------------------------------------------------------------------
# 3. Entailment Cones (Poincaré Ganea 2018 OR Lorentz MERU 2023)
# ---------------------------------------------------------------------------

def _run_entailment_cones(dag, dataset, args, cfg, root, device):
    n, d = dag["n"], args.embedding_dim
    c = float(args.curvature)
    geom = normalize_geometry(args.geometry)
    K = float(cfg.aperture)
    margin = float(cfg.margin)
    dist_w = float(cfg.distance_weight)
    rng = np.random.default_rng(args.seed)

    basis = _landmark_basis_for_sota(dataset, root, cfg.landmarks, args.seed) if (cfg.init_mode == "landmark" or cfg.stress_weight > 0) else None

    if args.init_embedding is not None:
        loaded = load_embedding(args.init_embedding)
        lmeta = loaded["metadata"]
        if lmeta.get("representation_format") == "disk_center_plus_radius":
            raise ValueError("init_embedding for cones cannot be a disk representation with a trailing radius column")
        init_pts = loaded["embeddings"].float()
        if init_pts.shape != (n, d):
            raise ValueError(f"init_embedding shape {tuple(init_pts.shape)} does not match ({n}, {d})")
        # Verify and align concept_ids row order against the training graph
        loaded_ids = loaded["concept_ids"].tolist() if isinstance(loaded["concept_ids"], torch.Tensor) else list(loaded["concept_ids"])
        if loaded_ids != list(dataset.concept_ids):
            id_map = {str(cid): idx for idx, cid in enumerate(loaded_ids)}
            try:
                order_idx = [id_map[str(cid)] for cid in dataset.concept_ids]
            except KeyError as exc:
                raise ValueError("init_embedding concept_ids do not cover the training graph concepts") from exc
            init_pts = init_pts[order_idx]
        lgeom = normalize_geometry(lmeta["geometry"])
        if lgeom not in ("hyperbolic", "lorentz"):
            raise ValueError(f"init_embedding for cones must have poincare/hyperbolic or lorentz geometry, got {lmeta['geometry']!r}")
        c_init = float(lmeta.get("effective_curvature_magnitude") or c)
        # Convert via exact isometry at c_init, then rescale cleanly if target curvature c differs
        if lgeom == "hyperbolic":
            pts_l = poincare_to_lorentz(init_pts, curvature=c_init)
        else:
            pts_l = init_pts
        if not math.isclose(c_init, c, rel_tol=1e-9, abs_tol=0.0):
            pts_l = _mul_by_pos_float_safe(pts_l, math.exp(0.5 * (math.log(c_init) - math.log(c))))
        init_pts = lorentz_to_poincare(pts_l, curvature=c) if geom == "hyperbolic" else pts_l
        init_pts = init_pts.numpy().astype(np.float32)
    elif cfg.init_mode == "landmark" and basis is not None:
        init_pts = _lhydra_init_coords(dataset, basis, d, geom, c, root, args.seed).numpy().astype(np.float32)
    elif cfg.init_mode == "transitive":
        warm_epochs = max(5, min(20, args.epochs // 2))
        warm_cfg = ContrastiveConfig(pairs="transitive", temperature=cfg.temperature, samples_per_epoch=cfg.samples_per_epoch)
        init_pts, _ = _run_transitive_sampled(
            dag, dataset, geometry=geom, dim=d, curvature=c, root=root, euclidean_root="fixed",
            distance_scale=1.0, epochs=warm_epochs, lr=max(args.learning_rate, 0.02),
            batch_size=args.batch_size, n_neg=args.negative_samples, cfg=warm_cfg, device=device, seed=args.seed,
        )
    else:
        sc_cone = 0.35 / (math.sqrt(c) * math.sqrt(max(1, d)))
        init_pts = rng.normal(0.0, sc_cone, size=(n, d)).astype(np.float32)

    with scoped_torch_seed(args.seed, device):
        emb = nn.Embedding(n, d).to(device)
        with torch.no_grad():
            emb.weight.copy_(torch.from_numpy(init_pts).to(device))
            if geom == "hyperbolic":
                r_min = _cone_inner_radius(K)
                norms = _safe_norm(emb.weight)
                max_init = 0.85 / math.sqrt(c)
                max_norm_val = float(norms.max().item()) if norms.numel() else 0.0
                if max_norm_val > max_init and math.isfinite(max_norm_val):
                    emb.weight.copy_(_mul_by_pos_float_safe(emb.weight, max_init / max_norm_val))
                _project_cones_(emb.weight, c, r_min, 0.985, root)
            else:
                r_lo = (2.15 * K) / math.sqrt(c)
                max_cone_l = max(40.0 / math.sqrt(c), 4.0 * r_lo)
                _project_lorentz_cones_(emb.weight, r_lo, max_cone_l)

    anc_all, desc_all = dag["tc_anc"], dag["tc_desc"]
    if not len(anc_all):
        return emb.weight.detach().cpu().numpy().astype(np.float32), []

    blocked = dag["blocked_sorted"]
    has_neg = dag["has_neg"]
    sib_table, sib_len = build_sibling_table(dataset, seed=args.seed, blocked_sorted=blocked)
    sib_table_t = torch.from_numpy(sib_table).to(device)
    sib_len_t = torch.from_numpy(sib_len).to(device)
    lm_rows_t = torch.from_numpy(basis.rows.astype(np.int64)).to(device) if basis is not None else None
    lm_hops_t = torch.from_numpy(basis.hops.T.astype(np.float32)) if basis is not None else None
    tc_cap = 500_000 if cfg.samples_per_epoch is None else cfg.samples_per_epoch

    dist_scale = nn.Parameter(torch.tensor(0.35, device=device))
    opt = ManifoldAdam(
        emb.weight,
        [dist_scale],
        lr=args.learning_rate,
        geometry=geom,
        curvature=c,
        riemannian_grad=cfg.riemannian_grad,
        max_poincare_scaled=0.985,
        max_lorentz_scaled=None,
        root_idx=None,
        clip_grad_norm=2.0,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.learning_rate * 0.1)
    r_min_p = _cone_inner_radius(K)
    r_lo_l = (2.1 * K) / math.sqrt(c)
    losses = []

    with scoped_torch_seed(args.seed, device):
        for _ in range(args.epochs):
            if tc_cap > 0 and len(anc_all) > tc_cap:
                sel = rng.choice(len(anc_all), size=tc_cap, replace=False)
                anc, desc = anc_all[sel], desc_all[sel]
            else:
                perm = rng.permutation(len(anc_all))
                anc, desc = anc_all[perm], desc_all[perm]

            total_loss = torch.zeros((), device=device)
            for start in range(0, len(anc), args.batch_size):
                p_np = anc[start:start + args.batch_size]
                c_np = desc[start:start + args.batch_size]
                p_t = torch.from_numpy(p_np).to(device)
                c_t = torch.from_numpy(c_np).to(device)
                ep, ec = emb(p_t), emb(c_t)

                if geom == "lorentz":
                    e_pos = lorentz_cone_energy(ep, ec, curvature=c, aperture=K)
                    e_rev = lorentz_cone_energy(ec, ep, curvature=c, aperture=K)
                else:
                    e_pos = cone_energy(ep, ec, curvature=c, aperture=K)
                    e_rev = cone_energy(ec, ep, curvature=c, aperture=K)
                loss = e_pos.mean() + 0.5 * safe_clamp_min(margin - e_rev, 0.0).mean()

                neg_cone = _sample_hard_sibling_tensor(p_t, n, sib_table_t, sib_len_t, cfg.hard_negative_fraction)
                valid_mask_cn = (neg_cone != c_t) & (neg_cone != p_t)
                safe_neg = torch.where(valid_mask_cn, neg_cone, c_t)
                en_c = emb(safe_neg)
                e_neg = lorentz_cone_energy(ep, en_c, curvature=c, aperture=K) if geom == "lorentz" else cone_energy(ep, en_c, curvature=c, aperture=K)
                valid_cn = valid_mask_cn.float()
                loss = loss + 0.5 * (safe_clamp_min(margin - e_neg, 0.0) * valid_cn).sum() / safe_clamp_min(valid_cn.sum(), 1.0)

                if dist_w > 0.0:
                    valid_mask = has_neg[p_np]
                    if np.any(valid_mask):
                        vp_np = p_np[valid_mask]
                        vc_np = c_np[valid_mask]
                        neg_np = _sample_masked_negatives(vp_np, n, min(12, args.negative_samples), blocked, rng)
                        vp = emb(torch.from_numpy(vp_np).to(device))
                        vc = emb(torch.from_numpy(vc_np).to(device))
                        vn = emb(torch.from_numpy(neg_np).to(device))
                        dp = _geom_distance(vp, vc, geom, c, unit_scale=True)
                        dn = _geom_distance(vp.unsqueeze(1).expand_as(vn), vn, geom, c, unit_scale=True)
                        loss = loss + dist_w * safe_infonce_loss(torch.cat([-dp.unsqueeze(1), -dn], dim=1), float(cfg.temperature))

                if cfg.stress_weight > 0 and lm_rows_t is not None and lm_hops_t is not None:
                    bn = min(1024, len(p_np))
                    ns = c_t[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _geom_distance(emb(ns), emb(lm_rows_t[lcol]), geom, c, unit_scale=True)
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if geom == "hyperbolic":
                    _project_cones_(emb.weight, c, r_min_p, 0.985, root)
                else:
                    max_cone_l = max(40.0 / math.sqrt(c), 4.0 * r_lo_l)
                    _project_lorentz_cones_(emb.weight, r_lo_l, max_cone_l)
                total_loss += loss.detach() * len(p_np)
            sched.step()
            avg_loss = float(total_loss.item()) / len(anc)
            if not math.isfinite(avg_loss):
                raise FloatingPointError("Non-finite cones loss")
            losses.append(avg_loss)

    return emb.weight.detach().cpu().numpy().astype(np.float32), losses


# ---------------------------------------------------------------------------
# 4. Ball / Disk Containment (Euclidean ELEm, Poincaré, OR Lorentz Suzuki 2019!)
# ---------------------------------------------------------------------------

def _run_disks(dag, dataset, args, cfg, root, device):
    n, d = dag["n"], args.embedding_dim
    geom = normalize_geometry(args.geometry)  # "euclidean" | "hyperbolic" | "lorentz"
    c = float(args.curvature) if geom in ("hyperbolic", "lorentz") else 0.05
    min_depth = dag["min_depth"]
    basis = _landmark_basis_for_sota(dataset, root, cfg.landmarks, args.seed) if (cfg.init_mode == "landmark" or cfg.stress_weight > 0) else None
    sib_table, sib_len = build_sibling_table(dataset, seed=args.seed, blocked_sorted=dag["blocked_sorted"])
    sib_table_t = torch.from_numpy(sib_table).to(device)
    sib_len_t = torch.from_numpy(sib_len).to(device)

    anc_all, desc_all, hop_all = dag["tc_anc"], dag["tc_desc"], dag["tc_hop"]
    if len(hop_all):
        keep = hop_all <= cfg.max_hop
        anc_all, desc_all, hop_all = anc_all[keep], desc_all[keep], hop_all[keep]
    if not len(anc_all):
        out = np.zeros((n, d), dtype=np.float32)
        out[:, -1] = 1.0
        return out, []

    dist_mult = float(args.euclidean_distance_scale) if geom == "euclidean" else 1.0
    d_scale_c = math.sqrt(c) if geom in ("hyperbolic", "lorentz") else 1.0
    with scoped_torch_seed(args.seed, device):
        rng = np.random.default_rng(args.seed)
        if cfg.init_mode == "landmark" and basis is not None:
            z0 = _lhydra_init_coords(dataset, basis, d - 1, geom, c, root, args.seed, distance_scale=dist_mult)
        else:
            lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
            if geom == "hyperbolic":
                scale0 = max(lo_f32, min(1e35, 0.02 / (math.sqrt(c) * math.sqrt(max(1, d - 1)))))
            elif geom == "lorentz":
                scale0 = max(lo_f32, min(1e35, 0.1 / (math.sqrt(c) * math.sqrt(max(1, d - 1)))))
            else:
                scale0 = max(lo_f32, min(1e35, 0.1 / max(1e-35, min(1e35, dist_mult))))
            z0 = _mul_by_pos_float_safe(torch.randn(n, d - 1), scale0)
            _project_geom_(z0, geom, c if geom in ("hyperbolic", "lorentz") else None, None)
        centers = nn.Parameter(z0.to(device))
        init_r = safe_clamp_min(5.0 - 0.35 * torch.from_numpy(min_depth.astype(np.float32)).to(device), 0.2)
        raw_r = nn.Parameter(torch.log(torch.expm1(init_r)))
        dist_scale = nn.Parameter(torch.tensor(0.35, device=device))

        lm_rows_t = torch.from_numpy(basis.rows.astype(np.int64)).to(device) if basis is not None else None
        lm_hops_t = torch.from_numpy(basis.hops.T.astype(np.float32)) if basis is not None else None
        opt = ManifoldAdam(
            centers,
            [raw_r, dist_scale],
            lr=args.learning_rate,
            geometry=geom,
            curvature=c if geom in ("hyperbolic", "lorentz") else None,
            riemannian_grad=cfg.riemannian_grad,
            max_poincare_scaled=0.985,
            max_lorentz_scaled=40.0,
            root_idx=None,
            clip_grad_norm=2.0,
            euc_block_scale=dist_mult,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.learning_rate * 0.1)
        cap = 950_000 if cfg.samples_per_epoch is None else cfg.samples_per_epoch
        n_neg = min(max(4, args.negative_samples), max(4, n - 1))
        losses = []

        for _ in range(args.epochs):
            if cap > 0 and len(anc_all) > cap:
                sel = rng.choice(len(anc_all), size=cap, replace=False)
                p_ep, c_ep, h_ep = anc_all[sel], desc_all[sel], hop_all[sel]
            else:
                perm = rng.permutation(len(anc_all))
                p_ep, c_ep, h_ep = anc_all[perm], desc_all[perm], hop_all[perm]
            p_t = torch.from_numpy(p_ep).to(device)
            c_t = torch.from_numpy(c_ep).to(device)
            h_t = torch.from_numpy(h_ep.astype(np.float32)).to(device)
            total_loss = torch.zeros((), device=device)

            for start in range(0, len(p_t), args.batch_size):
                p = p_t[start:start + args.batch_size]
                ch = c_t[start:start + args.batch_size]
                h = h_t[start:start + args.batch_size]
                negs = torch.randint(0, n, (len(p), n_neg), device=device)
                disk_neg = _sample_hard_sibling_tensor(p, n, sib_table_t, sib_len_t, cfg.hard_negative_fraction)

                zp, zc, zn0 = centers[p], centers[ch], centers[disk_neg]
                rp, rc, rn0 = F.softplus(raw_r[p]) + 1e-4, F.softplus(raw_r[ch]) + 1e-4, F.softplus(raw_r[disk_neg]) + 1e-4
                d_pc = _geom_distance(zp, zc, geom, c, dist_mult, unit_scale=True)
                d_pn0 = _geom_distance(zp, zn0, geom, c, dist_mult, unit_scale=True)
                valid_dn = ((disk_neg != ch) & (disk_neg != p)).float()
                neg_disk_term = (safe_clamp_min((rp - (d_pn0 + rn0)) + cfg.margin, 0.0) * valid_dn).sum() / safe_clamp_min(valid_dn.sum(), 1.0)

                loss = (
                    safe_clamp_min(0.1 - (rp - (d_pc + rc)), 0.0).mean()
                    + 0.5 * safe_clamp_min((rc - (d_pc + rp)) + cfg.margin, 0.0).mean()
                    + 0.5 * neg_disk_term
                )
                if cfg.distance_weight > 0:
                    bad_neg = (negs == ch.unsqueeze(1)) | (negs == p.unsqueeze(1))
                    d_negs = _geom_distance(zp.unsqueeze(1).expand_as(centers[negs]), centers[negs], geom, c, dist_mult, unit_scale=True)
                    wh = 1.0 / safe_clamp_min(h, 1.0)
                    loss_nce = (
                        safe_infonce_loss(torch.cat([-d_pc.unsqueeze(1), -d_negs], dim=1), float(cfg.temperature), bad_neg=bad_neg, reduction="none") * wh
                    ).sum() / wh.sum()
                    loss = loss + cfg.distance_weight * loss_nce
                if cfg.stress_weight > 0 and lm_rows_t is not None and lm_hops_t is not None:
                    bn = min(1024, len(p))
                    ns = ch[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _geom_distance(centers[ns], centers[lm_rows_t[lcol]], geom, c, dist_mult, unit_scale=True)
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += loss.detach() * len(p)
            sched.step()
            avg_loss = float(total_loss.item()) / len(p_t)
            if not math.isfinite(avg_loss):
                raise FloatingPointError("Non-finite disks loss")
            losses.append(avg_loss)

    with torch.no_grad():
        rad_export = (F.softplus(raw_r.detach()) + 1e-4) / d_scale_c
        pts = torch.cat([centers.detach(), rad_export.unsqueeze(1)], dim=-1).cpu().numpy().astype(np.float32)
    return pts, losses


# ---------------------------------------------------------------------------
# 5. Gumbel Boxes & Box²EL / TransBox (WWW 2024 / 2025)
# ---------------------------------------------------------------------------

def _run_gumbel_boxes(dag, dataset, args, cfg, root, device, rel_bundle=None):
    n, d = dag["n"], args.embedding_dim
    box_dim = d // 2
    beta, temp = float(cfg.beta), float(cfg.temp)
    rng = np.random.default_rng(args.seed)
    min_depth = dag["min_depth"]
    max_depth = max(1, int(min_depth.max()))
    basis = _landmark_basis_for_sota(dataset, root, cfg.landmarks, args.seed) if cfg.stress_weight > 0 else None

    with scoped_torch_seed(args.seed, device):
        centers = nn.Embedding(n, box_dim).to(device)
        log_delta = nn.Embedding(n, box_dim).to(device)
        with torch.no_grad():
            centers.weight.uniform_(-1.0, 1.0)
            centers.weight.mul_(0.2)
            depth_scale = (1.5 - 1.1 * (min_depth / max_depth)).astype(np.float32)
            log_delta.weight.copy_(torch.from_numpy(depth_scale[:, None]).expand(n, box_dim).to(device))

    params = [centers.weight, log_delta.weight]
    dist_scale = nn.Parameter(torch.tensor(0.3, device=device))
    params.append(dist_scale)

    with scoped_torch_seed(args.seed + 17, device):
        if rel_bundle is not None and len(rel_bundle["triples"]):
            triples_t = torch.from_numpy(rel_bundle["triples"].astype(np.int64)).to(device)
            co_p_t = torch.from_numpy(rel_bundle["co_attr_pairs"].astype(np.int64)).to(device) if len(rel_bundle["co_attr_pairs"]) else None
            attr_centers = nn.Parameter(torch.randn(rel_bundle["n_attrs"], box_dim, device=device) * 0.1)
            attr_log_delta = nn.Parameter(torch.full((rel_bundle["n_attrs"], box_dim), 0.1, device=device))
            role_bumps = nn.Parameter(torch.randn(rel_bundle["n_roles"], box_dim, device=device) * 0.15)
            params.extend([attr_centers, attr_log_delta, role_bumps])
        else:
            triples_t = None
            co_p_t = None

    def _box(idx: torch.Tensor):
        mu = centers(idx)
        delta = F.softplus(log_delta(idx)) + 1e-4
        return mu - delta, mu + delta

    anc_all, desc_all = dag["tc_anc"], dag["tc_desc"]
    if not len(anc_all):
        mu_np = centers.weight.detach().cpu().numpy().astype(np.float32)
        d_np = (F.softplus(log_delta.weight.detach().cpu()) + 1e-4).numpy().astype(np.float32)
        return np.concatenate([mu_np, np.log(d_np)], axis=1).astype(np.float32), []

    blocked = dag["blocked_sorted"]
    has_neg = dag["has_neg"]
    sib_table_np, sib_len_np = (build_sibling_table(dataset, seed=args.seed, blocked_sorted=blocked) if cfg.hard_negative_fraction > 0 else (None, None))
    lm_rows_t = torch.from_numpy(basis.rows.astype(np.int64)).to(device) if basis is not None else None
    lm_hops_t = torch.from_numpy(basis.hops.T.astype(np.float32)) if basis is not None else None
    tc_cap = 500_000 if cfg.samples_per_epoch is None else cfg.samples_per_epoch
    opt = torch.optim.Adam(params, lr=args.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.learning_rate * 0.1)
    losses = []

    with scoped_torch_seed(args.seed, device):
        for _ in range(args.epochs):
            if tc_cap > 0 and len(anc_all) > tc_cap:
                sel = rng.choice(len(anc_all), size=tc_cap, replace=False)
                anc, desc = anc_all[sel], desc_all[sel]
            else:
                perm = rng.permutation(len(anc_all))
                anc, desc = anc_all[perm], desc_all[perm]

            total_loss = torch.zeros((), device=device)
            for start in range(0, len(anc), args.batch_size):
                p_np = anc[start:start + args.batch_size]
                c_np = desc[start:start + args.batch_size]
                p_t = torch.from_numpy(p_np).to(device)
                c_t = torch.from_numpy(c_np).to(device)

                lo_p, hi_p = _box(p_t)
                lo_c, hi_c = _box(c_t)
                lp_pos = box_log_probability(lo_p, hi_p, lo_c, hi_c, beta, temp)
                lp_rev = box_log_probability(lo_c, hi_c, lo_p, hi_p, beta, temp)
                loss = (-lp_pos).mean() - 0.5 * torch.log(safe_clamp_min(-torch.expm1(lp_rev), 1e-7)).mean()

                valid_mask = has_neg[p_np]
                if np.any(valid_mask):
                    vp_np = p_np[valid_mask]
                    neg_np = _sample_masked_negatives(vp_np, n, args.negative_samples, blocked, rng)
                    neg_np = _inject_masked_siblings(vp_np, neg_np, n, blocked, sib_table_np, sib_len_np, cfg.hard_negative_fraction, rng)
                    lo_pv, hi_pv = _box(torch.from_numpy(vp_np).to(device))
                    lo_nv, hi_nv = _box(torch.from_numpy(neg_np).to(device))
                    lp_neg = box_log_probability(
                        lo_pv.unsqueeze(1).expand_as(lo_nv), hi_pv.unsqueeze(1).expand_as(hi_nv),
                        lo_nv, hi_nv, beta, temp,
                    )
                    loss = loss - torch.log(safe_clamp_min(-torch.expm1(lp_neg), 1e-7)).mean()

                    if cfg.center_metric_weight > 0:
                        cp = centers(torch.from_numpy(vp_np).to(device))
                        cc = centers(torch.from_numpy(c_np[valid_mask]).to(device))
                        cn = centers(torch.from_numpy(neg_np).to(device))
                        d_pos = _safe_norm(cp - cc).unsqueeze(-1)
                        d_neg = _safe_norm(cp.unsqueeze(1) - cn)
                        loss = loss + cfg.center_metric_weight * safe_infonce_loss(
                            torch.cat([-d_pos, -d_neg], dim=1), float(cfg.temperature)
                        )

                if cfg.stress_weight > 0 and lm_rows_t is not None and lm_hops_t is not None:
                    bn = min(1024, len(p_np))
                    ns = c_t[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _safe_norm(centers(ns) - centers(lm_rows_t[lcol]))
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()

                if triples_t is not None and cfg.relation_weight > 0:
                    bs_el = min(2048, len(triples_t))
                    ti = torch.randint(0, len(triples_t), (bs_el,), device=device)
                    t_cf, t_r, t_a = triples_t[ti, 0], triples_t[ti, 1], triples_t[ti, 2]
                    t_na = torch.randint(0, rel_bundle["n_attrs"], (bs_el,), device=device)
                    mu_cf = centers(t_cf) + role_bumps[t_r]
                    d_cf = F.softplus(log_delta(t_cf)) + 1e-4
                    d_a = F.softplus(attr_log_delta[t_a]) + 1e-4
                    d_na = F.softplus(attr_log_delta[t_na]) + 1e-4
                    lp_el_p = box_log_probability(attr_centers[t_a] - d_a, attr_centers[t_a] + d_a, mu_cf - d_cf, mu_cf + d_cf, beta, temp)
                    lp_el_n = box_log_probability(attr_centers[t_na] - d_na, attr_centers[t_na] + d_na, mu_cf - d_cf, mu_cf + d_cf, beta, temp)
                    valid_na = (t_na != t_a).float()
                    neg_el_term = (safe_clamp_min(lp_el_n + 2.5, 0.0) * valid_na).sum() / safe_clamp_min(valid_na.sum(), 1.0)
                    loss = loss + cfg.relation_weight * ((-lp_el_p).mean() + 0.5 * neg_el_term)

                if co_p_t is not None and cfg.relation_pair_weight > 0:
                    bs_co = min(1024, len(co_p_t))
                    ci = torch.randint(0, len(co_p_t), (bs_co,), device=device)
                    cu, cv = co_p_t[ci, 0], co_p_t[ci, 1]
                    cn_co = torch.randint(0, n, (bs_co, min(8, n)), device=device)
                    bad_co = (cn_co == cv.unsqueeze(1)) | (cn_co == cu.unsqueeze(1))
                    d_cp = _safe_norm(centers(cu) - centers(cv)).unsqueeze(-1)
                    d_cn = _safe_norm(centers(cu).unsqueeze(1) - centers(cn_co))
                    loss = loss + cfg.relation_pair_weight * safe_infonce_loss(
                        torch.cat([-d_cp, -d_cn], dim=1), 0.30, bad_neg=bad_co
                    )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
                total_loss += loss.detach() * len(p_np)
            sched.step()
            avg_loss = float(total_loss.item()) / len(anc)
            if not math.isfinite(avg_loss):
                raise FloatingPointError("Non-finite boxes loss")
            losses.append(avg_loss)

    mu_np = centers.weight.detach().cpu().numpy().astype(np.float32)
    delta_np = (F.softplus(log_delta.weight.detach().cpu()) + 1e-4).numpy().astype(np.float32)
    return np.concatenate([mu_np, np.log(delta_np)], axis=1).astype(np.float32), losses


# ---------------------------------------------------------------------------
# Unified Geometry-Orthogonal SOTA Dispatcher
# ---------------------------------------------------------------------------

def fit_sota(dataset, args, root, stage, *, closure=None):
    """Fit any neural/DAG SOTA parent method across its compatible independent geometries."""
    del stage
    if dataset.num_nodes == 0:
        raise ValueError("A nonempty graph is required")
    spec, _ = resolve_method_spec(args.training_method)
    parent = spec.name
    cfg = resolve_method_config(args)
    geom = normalize_geometry(args.geometry)
    prod_spec = resolve_product_geometry(args) if geom == "product" else None
    prod_kwargs = (
        dict(block_slices=prod_spec[0], block_geoms=prod_spec[1], block_curvatures=prod_spec[2], block_weights=prod_spec[3])
        if prod_spec is not None else {}
    )
    dag = transitive_closure_pairs(dataset) if closure is None else closure
    device = torch.device(args.device)
    n, d = dataset.num_nodes, args.embedding_dim

    hub_cap = getattr(cfg, "hub_cap", 2500)
    rel_bundle = (
        load_extra_relationships(getattr(args, "extra_relationships", None), dataset.concept_ids, hub_cap=hub_cap, seed=args.seed)
        if parent in ("contrastive", "dual_context", "boxes") else None
    )
    lex_bundle = (
        load_lexical_tokens(getattr(args, "synonyms_file", None), dataset.concept_ids)
        if parent == "dual_context" else None
    )

    if parent == "contrastive":
        points, losses = _run_transitive_sampled(
            dag, dataset, geometry=geom, dim=d, curvature=float(args.curvature), root=root,
            euclidean_root=args.euclidean_root, distance_scale=float(args.euclidean_distance_scale),
            epochs=args.epochs, lr=args.learning_rate, batch_size=args.batch_size,
            n_neg=args.negative_samples, cfg=cfg, device=device, seed=args.seed,
            prod_spec=prod_spec, rel_bundle=rel_bundle,
        )
        if not np.isfinite(points).all():
            raise FloatingPointError("contrastive (transitive) produced nonfinite coordinates")
        anchor = None if (geom == "euclidean" and args.euclidean_root == "trainable") else root
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(n, d, geom, args.curvature, anchor, args.euclidean_distance_scale, **prod_kwargs)
        with torch.no_grad():
            model.coordinates().copy_(torch.from_numpy(points))
        algo = (
            "Product-space multi-hop contrastive embedding (Gu et al., ICLR 2019)"
            if geom == "product"
            else "Transitive-closure ancestor-masked contrastive embedding (Nickel & Kiela 2017/2018)"
        )
        details = {
            "algorithm": algo,
            "transitive_closure_pairs": int(len(dag["tc_anc"])),
            "ancestor_masked_negatives": True,
            "has_extra_relations": rel_bundle is not None,
            "epochs": args.epochs,
            "final_loss": round(float(losses[-1]), 6) if losses else None,
            "compute_device": str(device),
            "method_params": asdict(cfg),
        }
        return model.eval(), details

    if parent == "cones":
        points, losses = _run_entailment_cones(dag, dataset, args, cfg, root, device)
        if not np.isfinite(points).all():
            raise FloatingPointError("cones produced nonfinite coordinates")
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(n, d, geom, args.curvature, None, args.euclidean_distance_scale)
        with torch.no_grad():
            model.coordinates().copy_(torch.from_numpy(points))
        algo = "MERU Lorentzian Entailment Cones (Desai & Nickel, ICML 2023)" if geom == "lorentz" else "Hyperbolic Entailment Cones (Ganea et al., ICML 2018)"
        details = {
            "algorithm": algo,
            "representation_format": "lorentz_entailment_cone" if geom == "lorentz" else "hyperbolic_entailment_cone",
            "cone_aperture": float(cfg.aperture),
            "cone_margin": float(cfg.margin),
            "cone_distance_weight": float(cfg.distance_weight),
            "transitive_closure_pairs": int(len(dag["tc_anc"])),
            "epochs": args.epochs,
            "final_loss": round(float(losses[-1]), 6) if losses else None,
            "compute_device": str(device),
            "method_params": asdict(cfg),
        }
        return model.eval(), details

    if parent == "boxes":
        points, losses = _run_gumbel_boxes(dag, dataset, args, cfg, root, device, rel_bundle=rel_bundle)
        if not np.isfinite(points).all():
            raise FloatingPointError("boxes produced nonfinite coordinates")
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(n, d, "euclidean", args.curvature, None, 1.0)
        with torch.no_grad():
            model.coordinates().copy_(torch.from_numpy(points))
        algo = "Box²EL / TransBox EL++ Gumbel Boxes (WWW 2024/2025)" if rel_bundle else "Smooth Gumbel Box Embeddings (Dasgupta et al., NeurIPS 2020)"
        details = {
            "algorithm": algo,
            "representation_format": "gumbel_box_center_log_delta",
            "box_dim": d // 2,
            "box_beta": float(cfg.beta),
            "box_temp": float(cfg.temp),
            "has_extra_relations": rel_bundle is not None,
            "transitive_closure_pairs": int(len(dag["tc_anc"])),
            "epochs": args.epochs,
            "final_loss": round(float(losses[-1]), 6) if losses else None,
            "compute_device": str(device),
            "method_params": asdict(cfg),
        }
        return model.eval(), details

    if parent == "disks":
        points, losses = _run_disks(dag, dataset, args, cfg, root, device)
        if not np.isfinite(points).all():
            raise FloatingPointError("disks produced nonfinite coordinates")
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(n, d, geom, args.curvature, None, args.euclidean_distance_scale, has_radius_column=True)
        with torch.no_grad():
            model.coordinates().copy_(torch.from_numpy(points))
        algo = (
            "Euclidean Ball / ELEm Disk Embeddings (Kulmanov et al., IJCAI 2019)"
            if geom == "euclidean"
            else f"Hyperbolic Disk Embeddings ({display_geometry(geom)}, Suzuki et al., ICML 2019)"
        )
        details = {
            "algorithm": algo,
            "representation_format": "disk_center_plus_radius",
            "transitive_closure_pairs": int(len(dag["tc_anc"])),
            "epochs": args.epochs,
            "final_loss": round(float(losses[-1]), 6) if losses else None,
            "compute_device": str(device),
            "method_params": asdict(cfg),
        }
        return model.eval(), details

    # parent == "dual_context"
    has_disk = cfg.disk_weight > 0.0 and geom in ("euclidean", "hyperbolic", "lorentz")
    points, losses = _run_dual_context(dag, dataset, args, cfg, root, device, rel_bundle=rel_bundle, lex_bundle=lex_bundle, prod_spec=prod_spec)
    if not np.isfinite(points).all():
        raise FloatingPointError("dual_context produced nonfinite coordinates")
    with torch.random.fork_rng(devices=[]):
        model = create_embedding(n, d, geom, args.curvature, None, args.euclidean_distance_scale,
                                 has_radius_column=has_disk, **prod_kwargs)
    with torch.no_grad():
        model.coordinates().copy_(torch.from_numpy(points))
    details = {
        "algorithm": "Decoupled Dual-Context Metric-Hierarchy Embedding",
        "representation_format": "disk_center_plus_radius" if has_disk else f"dual_context_{display_geometry(geom)}",
        "has_extra_relations": rel_bundle is not None,
        "has_lexical_tokens": lex_bundle is not None,
        "transitive_closure_pairs": int(len(dag["tc_anc"])),
        "epochs": args.epochs,
        "final_loss": round(float(losses[-1]), 6) if losses else None,
        "compute_device": str(device),
        "method_params": asdict(cfg),
    }
    return model.eval(), details
