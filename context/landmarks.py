import math
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np
import scipy
import torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from context.loss import safe_infonce_loss
from context.methods import normalize_geometry, resolve_method_config, resolve_product_geometry
from context.model import _div_by_pos_float_safe, _is_bool, _mul_by_log_scale_safe, _safe_l2, _weighted_hypot, create_embedding, lorentz_distance, poincare_project, safe_clamp_max, safe_clamp_min, scoped_torch_seed


def _is_int_scalar(v) -> bool:
    return (
        not _is_bool(v)
        and not isinstance(v, (np.timedelta64, np.datetime64))
        and isinstance(v, (int, np.integer))
    )
from context.optim import ManifoldAdam


@dataclass
class LandmarkDistances:
    rows: np.ndarray
    hops: np.ndarray
    components: int

    @cached_property
    def distance_profiles(self):
        order = np.lexsort(self.hops)
        starts = np.zeros(len(order), dtype=bool)
        starts[0] = True
        for row in self.hops:
            sorted_hops = row[order]
            starts[1:] |= sorted_hops[1:] != sorted_hops[:-1]
        positions = np.flatnonzero(starts)
        representatives = order[positions]
        counts = np.diff(np.append(positions, len(order)))
        group = np.empty(len(order), dtype=np.intp)
        group[order] = np.cumsum(starts) - 1
        return representatives, group, counts


def landmark_distances(dataset, root, count, seed):
    n = dataset.num_nodes
    if not _is_int_scalar(count) or n == 0 or int(count) < 2:
        raise ValueError("Landmark fitting requires a nonempty graph and a landmark budget of at least two")
    count = int(count)
    if root is not None:
        if not _is_int_scalar(root) or not (0 <= int(root) < n):
            raise ValueError("Landmark root must be None or a valid integer node index")
        root = int(root)
    adjacency = dataset.adjacency(False)
    components, membership = connected_components(adjacency, directed=False)
    if components > 1:
        incoming = np.bincount(dataset.edges_list[:, 1].cpu().numpy(), minlength=n)
        degree = np.diff(adjacency.indptr)
        order = np.lexsort((np.arange(n), -degree, incoming != 0, membership))
        first = np.r_[True, np.diff(membership[order]) != 0]
        representatives = order[first]
        if root is not None:
            representatives[membership[root]] = root
        bridges = csr_matrix((np.ones(components, dtype=bool), (representatives, np.zeros(components, dtype=int))),
                             shape=(n, 1))
        adjacency = bmat([[adjacency, bridges], [bridges.T, None]], format="csr")
    if not _is_int_scalar(seed) or not (0 <= int(seed) < (1 << 63)):
        raise ValueError("Landmark seed must be a non-negative 64-bit integer")
    priority = np.random.default_rng(int(seed)).permutation(n)
    pivot = int(priority[0]) if root is None else root
    rows = np.empty(min(count, n), dtype=np.intp)
    hops = np.empty((len(rows), n), dtype=np.int32)
    nearest = np.full(n, np.iinfo(np.int32).max, dtype=np.int32)
    for i in range(len(rows)):
        rows[i] = pivot
        hops[i] = dijkstra(adjacency, directed=True, indices=pivot, unweighted=True)[:n]
        np.minimum(nearest, hops[i], out=nearest)
        pivot = int(priority[np.argmax(nearest[priority])])
    return LandmarkDistances(rows, hops, int(components))


def _spectral_projection(distances, dimensions, curvature):
    if curvature is None:
        squared = np.square(distances)
        center = squared.mean(axis=0)
        gram = -.5 * (squared - center - center[:, None] + center.mean())
    else:
        gram = np.cosh(math.sqrt(curvature) * distances)
        center = None
    values, vectors = np.linalg.eigh(gram)
    tolerance = len(values) * np.finfo(float).eps * np.max(np.abs(values))
    if curvature is None:
        axes = np.flatnonzero(values > tolerance)[::-1][:dimensions]
        projection = -.5 * vectors[:, axes] / np.sqrt(values[axes])
    else:
        axes = np.flatnonzero(values < -tolerance)[:dimensions]
        projection = -vectors[:, axes] / np.sqrt(-values[axes])
    return center, projection


def _spatial_coordinates(hops, edge_length, center, projection, curvature):
    distances = np.asarray(hops, dtype=np.float64) * edge_length
    if curvature is None:
        features = np.square(distances) - center
    else:
        features = np.cosh(math.sqrt(curvature) * distances)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        coordinates = features @ projection
    if not np.isfinite(coordinates).all():
        raise ValueError("Nonfinite landmark projection. Reduce landmark_edge_length.")
    return coordinates


def _lorentz_boost_origin(spatial, root):
    """Apply Lorentz isometry moving `root` (in unit-curvature spatial coords) to the origin."""
    if root is None:
        return spatial
    time = np.sqrt(1.0 + np.einsum("ij,ij->i", spatial, spatial))
    root_time = math.sqrt(1.0 + float(np.einsum("i,i->", root, root)))
    return spatial + (np.einsum("ij,j->i", spatial, root) / (1.0 + root_time) - time)[:, None] * root


def _poincare_coordinates(spatial, root, curvature):
    spatial = _lorentz_boost_origin(spatial, root)
    time = np.sqrt(1.0 + np.einsum("ij,ij->i", spatial, spatial))
    return spatial / ((1.0 + time)[:, None] * math.sqrt(curvature))


def _lorentz_coordinates(spatial, root, curvature):
    spatial = _lorentz_boost_origin(spatial, root)
    return spatial / math.sqrt(curvature)


def _refine_hydra_plus(model, dataset, basis, cfg, args, root):
    """Hydra+ (Keller-Ressel 2020): local 1-hop contrastive InfoNCE + landmark stress refinement."""
    device = torch.device(args.device)
    n = dataset.num_nodes
    geom = model.geometry
    c = float(model.curvature.item()) if model.curvature is not None else None
    edges = dataset.edges_list.cpu().numpy()
    if not len(edges):
        return
    src_np = np.concatenate([edges[:, 0], edges[:, 1]]).astype(np.int64)
    dst_np = np.concatenate([edges[:, 1], edges[:, 0]]).astype(np.int64)
    src_t = torch.from_numpy(src_np).to(device)
    dst_t = torch.from_numpy(dst_np).to(device)
    lm_rows_t = torch.from_numpy(basis.rows.astype(np.int64)).to(device)
    lm_hops_t = torch.from_numpy(basis.hops.T.astype(np.float32))  # (N, L) kept on CPU

    from context.sota import _geom_distance, _product_global_scale

    prod_spec = (
        (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
        if geom == "product"
        else None
    )
    if not _is_int_scalar(args.seed) or not (0 <= int(args.seed) < (1 << 63)):
        raise ValueError("seed must be a non-negative 64-bit integer")
    seed_i = int(args.seed)
    alpha_m = _product_global_scale(prod_spec) if prod_spec is not None else 1.0
    max_hops_ref = int(basis.hops.max())
    flat_curved_single = (
        geom in ("hyperbolic", "lorentz")
        and cfg.edge_length is not None
        and (max_hops_ref * math.sqrt(c) * cfg.edge_length < 1e-3)
    )
    curved_bws_p = (
        [float(bw) for bg, bw in zip(model.block_geoms, model.block_weights) if bg in ("hyperbolic", "lorentz")]
        if geom == "product"
        else []
    )
    ref_sw_p = (
        math.sqrt(max(curved_bws_p))
        if curved_bws_p
        else (math.sqrt(max(float(bw) for bw in model.block_weights)) if geom == "product" else 1.0)
    )
    flat_curved_prod = (
        geom == "product"
        and cfg.edge_length is not None
        and any(
            bg in ("hyperbolic", "lorentz") and (max_hops_ref * math.sqrt(float(bc)) * cfg.edge_length < 1e-3)
            for bg, bc in zip(model.block_geoms, model.block_curvatures)
        )
    )
    if (flat_curved_single or flat_curved_prod) and float(cfg.edge_length) < 1e-30:
        raise ValueError("landmark_edge_length must be >= 1e-30 for float32 Hydra+ refinement")
    rng = np.random.default_rng(seed_i)
    w_init = model.coordinates().detach().cpu().clone()
    if cfg.jitter > 0:
        lo_f32 = float(torch.finfo(torch.float32).tiny) * 16.0
        if geom == "product":
            for (s, e), bg, bc, bw in zip(model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights):
                rms_b = float(w_init[:, s:e].double().square().mean().sqrt().item()) if w_init[:, s:e].numel() else 0.0
                if bg in ("hyperbolic", "lorentz"):
                    nat_j = (0.5 * cfg.jitter) / (math.sqrt(bc) * math.sqrt(max(1, e - s)))
                    j_blk = min(nat_j, cfg.jitter * rms_b) if (cfg.edge_length is not None and rms_b > 0.0) else nat_j
                else:
                    if flat_curved_prod:
                        euc_sc_b = max(1e-30, min(1e30, math.sqrt(float(bw)) / ref_sw_p))
                        j_blk = min(cfg.jitter / euc_sc_b, cfg.jitter * rms_b) if rms_b > 0.0 else (cfg.jitter / euc_sc_b)
                    else:
                        euc_sc_b = max(1e-30, min(1e30, alpha_m * math.sqrt(float(bw))))
                        j_blk = cfg.jitter / euc_sc_b
                if cfg.edge_length is not None and rms_b > 0.0:
                    j_blk = min(j_blk, 0.25 * rms_b)
                    j_blk = min(1e35, max(lo_f32, j_blk) if lo_f32 <= 0.25 * rms_b else j_blk)
                else:
                    j_blk = max(lo_f32, min(1e35, j_blk))
                w_init[:, s:e] = w_init[:, s:e] + torch.from_numpy(rng.normal(0.0, j_blk, size=(n, e - s)).astype(np.float32))
        elif geom in ("hyperbolic", "lorentz"):
            nat_j = (0.5 * cfg.jitter) / (math.sqrt(c) * math.sqrt(max(1, w_init.shape[1])))
            rms_c = float(w_init.double().square().mean().sqrt().item()) if w_init.numel() else 0.0
            if cfg.edge_length is not None and rms_c > 0.0:
                jit_scale = min(nat_j, cfg.jitter * rms_c, 0.25 * rms_c)
                jit_scale = min(1e35, max(lo_f32, jit_scale) if lo_f32 <= 0.25 * rms_c else jit_scale)
            else:
                jit_scale = max(lo_f32, min(1e35, nat_j))
            w_init = w_init + torch.from_numpy(rng.normal(0.0, jit_scale, size=w_init.shape).astype(np.float32))
        else:
            d_sc = max(1e-35, min(1e35, float(getattr(model, "distance_scale", 1.0))))
            rms_e = float(w_init.double().square().mean().sqrt().item()) if w_init.numel() else 0.0
            if cfg.edge_length is not None and rms_e > 0.0:
                jit_scale = min(cfg.jitter / d_sc, 0.25 * rms_e)
                jit_scale = min(1e35, max(lo_f32, jit_scale) if lo_f32 <= 0.25 * rms_e else jit_scale)
            else:
                jit_scale = max(lo_f32, min(1e35, cfg.jitter / d_sc))
            w_init = w_init + torch.from_numpy(rng.normal(0.0, jit_scale, size=w_init.shape).astype(np.float32))
        if root is not None and model.root_concept_index is not None:
            w_init[root].zero_()
        if geom == "hyperbolic":
            w_init = poincare_project(w_init, c, max_scaled=0.985)
        elif geom == "lorentz":
            w_init = poincare_project(w_init, c, max_scaled=40.0)
        elif geom == "product":
            for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                blk = w_init[:, s:e]
                if bg == "hyperbolic":
                    blk.copy_(poincare_project(blk, bc, max_scaled=0.985))
                elif bg == "lorentz":
                    blk.copy_(poincare_project(blk, bc, max_scaled=40.0))

    sib_table_t = sib_len_t = None
    if cfg.hard_negative_fraction > 0:
        from context.relations import build_sibling_table
        st_np, sl_np = build_sibling_table(dataset, seed=seed_i)
        sib_table_t = torch.from_numpy(st_np).to(device)
        sib_len_t = torch.from_numpy(sl_np).to(device)

    emb = nn.Parameter(w_init.to(device))
    dist_scale = nn.Parameter(torch.tensor(0.35, device=device))
    anchor = model.root_concept_index
    dist_mult = float(getattr(model, "distance_scale", 1.0))
    prod_spec_dist = prod_spec
    pure_euc_el = (
        cfg.edge_length is not None
        and (geom == "euclidean" or (geom == "product" and not curved_bws_p))
    )
    euc_el_log_scale = 0.0
    if flat_curved_single:
        el_f = float(cfg.edge_length)
        opt = ManifoldAdam(
            emb,
            [dist_scale],
            lr=cfg.refine_lr,
            geometry="euclidean",
            curvature=None,
            prod_spec=None,
            riemannian_grad=False,
            root_idx=anchor,
            clip_grad_norm=2.0,
            euc_block_scale=(2.0 if geom == "hyperbolic" else 1.0) / el_f,
        )
    elif flat_curved_prod:
        el_f = float(cfg.edge_length)
        max_cbw = max(curved_bws_p) if curved_bws_p else 1.0
        log_max_cbw = math.log(max_cbw)
        norm_bws = []
        for bw in model.block_weights:
            log_ratio = math.log(float(bw)) - log_max_cbw
            if abs(log_ratio) > math.log(1e60):
                raise ValueError("Product block_weights span exceeds float32 Hydra+ refinement dynamic range")
            norm_bws.append(math.exp(log_ratio))
        prod_spec_dist = (model.block_slices, model.block_geoms, model.block_curvatures, norm_bws)
        opt_geoms = []
        opt_curvs = []
        opt_bws = []
        for bg, bc, bw_n in zip(model.block_geoms, model.block_curvatures, norm_bws):
            if bg in ("hyperbolic", "lorentz") and (max_hops_ref * math.sqrt(float(bc)) * el_f < 1e-3):
                opt_geoms.append("euclidean")
                opt_curvs.append(0.0)
                opt_bws.append((4.0 if bg == "hyperbolic" else 1.0) * max(bw_n, float(bc) * el_f * el_f))
            else:
                opt_geoms.append(bg)
                opt_curvs.append(bc)
                opt_bws.append(bw_n)
        opt_prod_spec = (model.block_slices, opt_geoms, opt_curvs, opt_bws)
        opt = ManifoldAdam(
            emb,
            [dist_scale],
            lr=cfg.refine_lr,
            geometry="product",
            curvature=None,
            prod_spec=opt_prod_spec,
            riemannian_grad=True,
            max_poincare_scaled=0.985,
            max_lorentz_scaled=40.0,
            root_idx=anchor,
            clip_grad_norm=2.0,
            euc_block_scale=1.0 / el_f,
        )
    elif pure_euc_el:
        el_f = float(cfg.edge_length)
        if geom == "euclidean":
            euc_el_log_scale = math.log(dist_mult) - math.log(el_f)
            if abs(euc_el_log_scale) > math.log(1e35):
                raise ValueError("euclidean_distance_scale / landmark_edge_length ratio exceeds float32 Hydra+ refinement dynamic range")
            euc_opt_scale = math.exp(euc_el_log_scale)
            opt_prod_euc = None
        else:
            if not (1e-35 <= el_f <= 1e35):
                raise ValueError("landmark_edge_length must lie in [1e-35, 1e35] for float32 product Hydra+ refinement")
            max_ebw = max(float(bw) for bw in model.block_weights)
            log_max_ebw = math.log(max_ebw)
            norm_bws_e = []
            for bw in model.block_weights:
                log_r = math.log(float(bw)) - log_max_ebw
                if abs(log_r) > math.log(1e60):
                    raise ValueError("Product block_weights span exceeds float32 Hydra+ refinement dynamic range")
                norm_bws_e.append(math.exp(log_r))
            prod_spec_dist = (model.block_slices, model.block_geoms, model.block_curvatures, norm_bws_e)
            opt_prod_euc = prod_spec_dist
            euc_opt_scale = 1.0 / el_f
        opt = ManifoldAdam(
            emb,
            [dist_scale],
            lr=cfg.refine_lr,
            geometry=geom,
            curvature=None,
            prod_spec=opt_prod_euc,
            riemannian_grad=False,
            root_idx=anchor,
            clip_grad_norm=2.0,
            euc_block_scale=euc_opt_scale,
        )
    else:
        euc_opt_scale = dist_mult if geom == "euclidean" else alpha_m
        opt = ManifoldAdam(
            emb,
            [dist_scale],
            lr=cfg.refine_lr,
            geometry=geom,
            curvature=c if geom in ("hyperbolic", "lorentz") else None,
            prod_spec=prod_spec,
            riemannian_grad=True,
            max_poincare_scaled=0.985,
            max_lorentz_scaled=40.0,
            root_idx=anchor,
            clip_grad_norm=2.0,
            euc_block_scale=euc_opt_scale,
        )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.refine_epochs), eta_min=cfg.refine_lr * 0.1)
    if not _is_int_scalar(args.batch_size) or int(args.batch_size) < 1:
        raise ValueError("batch_size must be a positive integer for landmark Hydra+ refinement")
    if not _is_int_scalar(args.negative_samples) or int(args.negative_samples) < 1:
        raise ValueError("negative_samples must be a positive integer for landmark Hydra+ refinement")
    n_neg = min(max(4, int(args.negative_samples)), max(4, n - 1))
    bs = min(int(args.batch_size), len(src_np))

    def _pair_dist(u_v, v_v):
        if flat_curved_single:
            d = _geom_distance(u_v, v_v, geom, c or 0.05, dist_mult, prod_spec=None, unit_scale=False)
            return _div_by_pos_float_safe(d, float(cfg.edge_length))
        if flat_curved_prod:
            d = _geom_distance(u_v, v_v, "product", 0.05, dist_mult, prod_spec=prod_spec_dist, unit_scale=False)
            return _div_by_pos_float_safe(d, float(cfg.edge_length))
        if pure_euc_el:
            if geom == "euclidean":
                d = _geom_distance(u_v, v_v, "euclidean", 0.05, 1.0, prod_spec=None, unit_scale=False)
                return _mul_by_log_scale_safe(d, euc_el_log_scale)
            d = _geom_distance(u_v, v_v, "product", 0.05, 1.0, prod_spec=prod_spec_dist, unit_scale=False)
            return _div_by_pos_float_safe(d, float(cfg.edge_length))
        return _geom_distance(u_v, v_v, geom, c or 0.05, dist_mult, prod_spec=prod_spec, unit_scale=True)

    with scoped_torch_seed(seed_i, device):
        for _ in range(cfg.refine_epochs):
            perm = torch.randperm(len(src_t), device=device)
            for start in range(0, len(src_t), bs):
                idx = perm[start:start + bs]
                u, v = src_t[idx], dst_t[idx]
                negs = torch.randint(0, n, (len(u), n_neg), device=device)
                if sib_table_t is not None and sib_len_t is not None:
                    n_hard = max(1, int(round(n_neg * cfg.hard_negative_fraction)))
                    lens = sib_len_t[u]
                    has = lens > 0
                    if has.any():
                        lens_c = lens.clamp(min=1).unsqueeze(1)
                        slot = (torch.rand((len(u), n_hard), device=device) * lens_c).long().clamp(max=sib_table_t.shape[1] - 1)
                        slot = torch.minimum(slot, lens_c - 1)
                        hids = sib_table_t[u.unsqueeze(1), slot].long()
                        negs[:, :n_hard] = torch.where(has.unsqueeze(1), hids, negs[:, :n_hard])
                bad_neg = (negs == v.unsqueeze(1)) | (negs == u.unsqueeze(1))
                eu, ev, en = emb[u], emb[v], emb[negs]
                dp = _pair_dist(eu, ev)
                dn = _pair_dist(eu.unsqueeze(1).expand_as(en), en)
                loss = safe_infonce_loss(torch.cat([-dp.unsqueeze(1), -dn], dim=1), float(cfg.temperature), bad_neg=bad_neg)
                if cfg.stress_weight > 0:
                    bn = min(1024, len(u))
                    ns = u[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _pair_dist(emb[ns], emb[lm_rows_t[lcol]])
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite landmark Hydra+ refinement loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if flat_curved_single:
                    with torch.no_grad():
                        emb.data.copy_(poincare_project(emb.data, c, max_scaled=0.985 if geom == "hyperbolic" else 40.0))
                        if anchor is not None:
                            emb.data[anchor].zero_()
                elif flat_curved_prod:
                    with torch.no_grad():
                        for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                            if bg == "hyperbolic":
                                emb.data[:, s:e].copy_(poincare_project(emb.data[:, s:e], float(bc), max_scaled=0.985))
                            elif bg == "lorentz":
                                emb.data[:, s:e].copy_(poincare_project(emb.data[:, s:e], float(bc), max_scaled=40.0))
                        if anchor is not None:
                            emb.data[anchor].zero_()
            sched.step()

    with torch.no_grad():
        model.coordinates().copy_(emb.detach().cpu())


def _fit_single_block_landmark(basis, dim, geom, curvature, anchor, length, distance_scale):
    """Compute closed-form landmark coordinates for one homogeneous block (euclidean, hyperbolic, or lorentz)."""
    curv = float(curvature) if geom in ("hyperbolic", "lorentz") else None
    max_hops = int(basis.hops.max())
    if length is None:
        unit_len = (6.0 / max(1, max_hops)) if curv else 1.0
        blk_len = (unit_len / math.sqrt(curv)) if curv else 1.0
    else:
        blk_len = length
        unit_len = (math.sqrt(curv) * length) if curv else length
    if not math.isfinite(blk_len) or blk_len <= 0 or not math.isfinite(unit_len) or unit_len <= 0:
        raise ValueError("landmark_edge_length must be finite and positive")
    flat_limit = (curv is not None) and (max_hops * unit_len < 1e-3)
    spec_curv = None if (curv is None or flat_limit) else 1.0
    fit_unit_len = 1.0 if flat_limit else unit_len
    representatives, group, counts = basis.distance_profiles
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        center, projection = _spectral_projection(basis.hops[:, basis.rows].astype(float) * fit_unit_len, dim, spec_curv)
        if spec_curv is None and projection.shape[1] == 0 and max_hops > 0:
            raise ValueError("Coordinates underflowed in landmark spectral projection. Increase landmark_edge_length.")
        root_coordinates = None
        if anchor is not None:
            root_coordinates = _spatial_coordinates(basis.hops[:, anchor], fit_unit_len, center, projection, spec_curv)
        unique_coordinates = np.empty((len(representatives), projection.shape[1]), dtype=np.float32)
        had_nonzero = False
        has_scaled_nonzero = False
        max_abs_f32 = 0.0
        for start in range(0, len(representatives), 8192):
            block = slice(start, start + 8192)
            points = _spatial_coordinates(basis.hops[:, representatives[block]].T, fit_unit_len, center, projection, spec_curv)
            if flat_limit:
                # Exact flat-limit Euclidean LMDS avoiding cosh(d) - 1 = O(1e-16) spectral cancellation
                if root_coordinates is not None:
                    points = points - root_coordinates
                if np.any(points != 0.0):
                    had_nonzero = True
                points = points * blk_len
                if geom == "hyperbolic":
                    points = 0.5 * points
            elif geom == "hyperbolic":
                points = _poincare_coordinates(points, root_coordinates, curv)
                if np.any(points != 0.0):
                    had_nonzero = True
            elif geom == "lorentz":
                points = _lorentz_coordinates(points, root_coordinates, curv)
                if np.any(points != 0.0):
                    had_nonzero = True
            else:
                if root_coordinates is not None:
                    points -= root_coordinates
                if np.any(points != 0.0):
                    had_nonzero = True
                points /= distance_scale
            coordinates = points.astype(np.float32)
            if not np.isfinite(coordinates).all() or (geom == "hyperbolic" and
                    np.any(curv * np.square(coordinates.astype(float)).sum(axis=1) >= 1)):
                raise ValueError("Coordinates exceed export precision. Reduce landmark_edge_length.")
            coordinates[coordinates == 0] = 0.0
            if np.any(coordinates != 0.0):
                has_scaled_nonzero = True
                blk_max = float(np.max(np.abs(coordinates)))
                if blk_max > max_abs_f32:
                    max_abs_f32 = blk_max
            unique_coordinates[block] = coordinates
        f32_tiny = float(np.finfo(np.float32).tiny)
        if had_nonzero and (not has_scaled_nonzero or max_abs_f32 < f32_tiny):
            raise ValueError("Coordinates underflowed to zero or subnormal range in float32 precision. Increase landmark_edge_length or adjust euclidean_distance_scale.")
        if anchor is not None:
            unique_coordinates[group[anchor]] = 0.
    return unique_coordinates, projection.shape[1], blk_len, representatives, group, counts


def fit_coordinates(basis, args, root, dataset=None):
    if not _is_int_scalar(args.seed) or not (0 <= int(args.seed) < (1 << 63)):
        raise ValueError("seed must be a non-negative 64-bit integer")
    cfg = resolve_method_config(args, method="landmark")
    geom = normalize_geometry(args.geometry)
    n = basis.hops.shape[1]
    anchor = None if geom == "euclidean" and args.euclidean_root == "trainable" else root
    prod_kwargs = {}
    if geom == "product":
        slices, bgeoms, bcurvs, bweights = resolve_product_geometry(args)
        prod_kwargs = dict(block_slices=slices, block_geoms=bgeoms, block_curvatures=bcurvs, block_weights=bweights)
    with torch.random.fork_rng(devices=[]):
        model = create_embedding(n, args.embedding_dim, geom, args.curvature, anchor, args.euclidean_distance_scale, **prod_kwargs)
    curvature = model.curvature.item() if model.curvature is not None else None
    max_hops = int(basis.hops.max())
    try:
        with torch.no_grad():
            model.coordinates().zero_()
            if geom == "product":
                from context.sota import _product_global_scale
                eff_dims = 0
                representatives, group, counts = basis.distance_profiles
                block_lengths = []
                prod_spec_fit = (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
                alpha_fit = _product_global_scale(prod_spec_fit)
                curved_bws = [float(bw) for bg, bw in zip(model.block_geoms, model.block_weights) if bg in ("hyperbolic", "lorentz")]
                ref_sw = math.sqrt(max(curved_bws)) if curved_bws else math.sqrt(max(float(bw) for bw in model.block_weights))
                has_flat_curved = (
                    cfg.edge_length is not None
                    and any(
                        bg in ("hyperbolic", "lorentz") and (max_hops * math.sqrt(float(bc)) * cfg.edge_length < 1e-3)
                        for bg, bc in zip(model.block_geoms, model.block_curvatures)
                    )
                )
                use_ref_sw = (cfg.edge_length is not None) and (cfg.refine_epochs == 0 or has_flat_curved)
                for (s, e), bg, bc, bw in zip(model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights):
                    euc_ds_b = (
                        max(1e-34, min(1e34, math.sqrt(float(bw)) / ref_sw))
                        if use_ref_sw
                        else max(1e-30, min(1e30, alpha_fit * math.sqrt(float(bw))))
                    )
                    u_blk, r_blk, blk_len, _, _, _ = _fit_single_block_landmark(
                        basis, e - s, bg, bc, anchor, cfg.edge_length, euc_ds_b if bg == "euclidean" else 1.0
                    )
                    block_lengths.append(blk_len)
                    eff_dims += r_blk
                    for start in range(0, n, 32768):
                        block = slice(start, start + 32768)
                        model.coordinates()[block, s:s + r_blk].copy_(torch.from_numpy(u_blk[group[block]]))
                length = cfg.edge_length if cfg.edge_length is not None else (block_lengths[0] if len(set(block_lengths)) == 1 else block_lengths)
                unique_coordinates = model.coordinates().detach().cpu().numpy()[representatives]
                eff_proj_cols = eff_dims
            else:
                unique_coordinates, eff_proj_cols, length, representatives, group, counts = _fit_single_block_landmark(
                    basis, args.embedding_dim, geom, curvature, anchor, cfg.edge_length, getattr(model, "distance_scale", 1.0)
                )
                for start in range(0, n, 32768):
                    block = slice(start, start + 32768)
                    model.coordinates()[block, :eff_proj_cols].copy_(torch.from_numpy(unique_coordinates[group[block]]))
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("Unstable landmark spectrum. Reduce landmark_edge_length.") from error

    if cfg.refine_epochs > 0 and dataset is not None:
        _refine_hydra_plus(model, dataset, basis, cfg, args, root)

    coords_np = model.coordinates().detach().cpu().numpy()
    if eff_proj_cols and cfg.refine_epochs == 0:
        row_type = np.dtype((np.void, unique_coordinates.itemsize * unique_coordinates.shape[1]))
        _, row_groups = np.unique(np.ascontiguousarray(unique_coordinates).view(row_type).ravel(), return_inverse=True)
        multiplicity = np.zeros(row_groups.max() + 1, dtype=np.int64)
        np.add.at(multiplicity, row_groups, counts)
    elif len(coords_np):
        c64 = np.asarray(coords_np, dtype=np.float64).copy()
        if geom == "product":
            for s_b, e_b in model.block_slices:
                blk = c64[:, s_b:e_b]
                b_max = float(np.max(np.abs(blk))) if blk.size else 0.0
                if np.isfinite(b_max) and b_max > 0.0:
                    blk /= b_max
            rounded = np.round(c64, decimals=4)
        else:
            max_abs = float(np.max(np.abs(c64))) if c64.size else 0.0
            if np.isfinite(max_abs) and max_abs > 0.0:
                rounded = np.round(c64 / max_abs, decimals=4)
            else:
                rounded = c64.copy()
        rounded[rounded == 0] = 0.0
        row_type = np.dtype((np.void, rounded.itemsize * rounded.shape[1]))
        _, multiplicity = np.unique(np.ascontiguousarray(rounded).view(row_type).ravel(), return_counts=True)
    else:
        multiplicity = np.array([n])

    algo_map = {"euclidean": "landmark_mds", "hyperbolic": "l_hydra", "lorentz": "l_hydra_lorentz", "product": "product_landmark"}
    algo = algo_map[geom]
    if cfg.refine_epochs > 0:
        algo += "+hydra_plus"
    details = {"distinct_distance_profiles": len(representatives), "distinct_coordinate_rows": len(multiplicity),
               "nodes_sharing_coordinates": int(multiplicity[multiplicity > 1].sum()),
               "largest_tied_group": int(multiplicity.max()), "numpy_version": np.__version__,
               "scipy_version": scipy.__version__, "algorithm": algo,
               "landmark_rows": basis.rows.tolist(), "effective_dimensions": eff_proj_cols,
               "edge_length": length, "maximum_landmark_hops": max_hops, "training_components": basis.components,
               "synthetic_hub_links": basis.components if basis.components > 1 else 0,
               "graph_metric": "undirected shortest path on training edges",
               "compute_device": str(args.device) if cfg.refine_epochs > 0 else "cpu",
               "method_params": asdict(cfg)}
    return model.eval(), details
