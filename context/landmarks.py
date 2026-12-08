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

from context.methods import normalize_geometry, resolve_method_config, resolve_product_geometry
from context.model import _is_bool, create_embedding, lorentz_distance, safe_clamp_max, safe_clamp_min, scoped_torch_seed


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
    if _is_bool(count) or not isinstance(count, (int, np.integer)) or n == 0 or int(count) < 2:
        raise ValueError("Landmark fitting requires a nonempty graph and a landmark budget of at least two")
    count = int(count)
    if root is not None:
        if _is_bool(root) or not isinstance(root, (int, np.integer)) or not (0 <= int(root) < n):
            raise ValueError("Landmark root must be None or a valid integer node index")
        root = int(root)
    adjacency = dataset.adjacency(False)
    components, membership = connected_components(adjacency, directed=False)
    if components > 1:
        incoming = np.bincount(dataset.edges_list[:, 1].numpy(), minlength=n)
        degree = np.diff(adjacency.indptr)
        order = np.lexsort((np.arange(n), -degree, incoming != 0, membership))
        first = np.r_[True, np.diff(membership[order]) != 0]
        representatives = order[first]
        if root is not None:
            representatives[membership[root]] = root
        bridges = csr_matrix((np.ones(components, dtype=bool), (representatives, np.zeros(components, dtype=int))),
                             shape=(n, 1))
        adjacency = bmat([[adjacency, bridges], [bridges.T, None]], format="csr")
    if _is_bool(seed) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("Landmark seed must be a non-negative integer")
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

    rng = np.random.default_rng(args.seed)
    w_init = model.coordinates().detach().cpu().clone()
    if cfg.jitter > 0:
        if geom == "product":
            for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                j_blk = min(cfg.jitter, 0.005 / math.sqrt(bc)) if bg == "hyperbolic" else cfg.jitter
                w_init[:, s:e] = w_init[:, s:e] + torch.from_numpy(rng.normal(0.0, j_blk, size=(n, e - s)).astype(np.float32))
        else:
            jit_scale = cfg.jitter if geom != "hyperbolic" else min(cfg.jitter, 0.005 / math.sqrt(c))
            w_init = w_init + torch.from_numpy(rng.normal(0.0, jit_scale, size=w_init.shape).astype(np.float32))
        if root is not None and model.root_concept_index is not None:
            w_init[root].zero_()
        if geom == "hyperbolic":
            max_n = 0.985 / math.sqrt(c)
            nrm = safe_clamp_min(torch.linalg.vector_norm(w_init, dim=-1, keepdim=True), 1e-12)
            w_init = w_init * safe_clamp_max(max_n / nrm, 1.0)
        elif geom == "lorentz":
            nrm = safe_clamp_min(torch.linalg.vector_norm(w_init, dim=-1, keepdim=True), 1e-12)
            w_init = w_init * safe_clamp_max(40.0 / nrm, 1.0)
        elif geom == "product":
            for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                blk = w_init[:, s:e]
                if bg == "hyperbolic":
                    max_n = 0.985 / math.sqrt(bc)
                    nrm = safe_clamp_min(torch.linalg.vector_norm(blk, dim=-1, keepdim=True), 1e-12)
                    blk.mul_(safe_clamp_max(max_n / nrm, 1.0))
                elif bg == "lorentz":
                    nrm = safe_clamp_min(torch.linalg.vector_norm(blk, dim=-1, keepdim=True), 1e-12)
                    blk.mul_(safe_clamp_max(40.0 / nrm, 1.0))

    sib_table_t = sib_len_t = None
    if cfg.hard_negative_fraction > 0:
        from context.relations import build_sibling_table
        st_np, sl_np = build_sibling_table(dataset, seed=args.seed)
        sib_table_t = torch.from_numpy(st_np).to(device)
        sib_len_t = torch.from_numpy(sl_np).to(device)

    emb = nn.Parameter(w_init.to(device))
    dist_scale = nn.Parameter(torch.tensor(0.35, device=device))
    opt = torch.optim.Adam([emb, dist_scale], lr=cfg.refine_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.refine_epochs), eta_min=cfg.refine_lr * 0.1)
    if _is_bool(args.batch_size) or not isinstance(args.batch_size, (int, np.integer)) or args.batch_size < 1:
        raise ValueError("batch_size must be a positive integer for landmark Hydra+ refinement")
    n_neg = min(max(4, args.negative_samples), max(4, n - 1))
    bs = min(args.batch_size, len(src_np))
    anchor = model.root_concept_index

    def _pair_dist(u_v, v_v):
        if geom == "lorentz":
            return lorentz_distance(u_v, v_v, c)
        if geom == "hyperbolic":
            sqrt_c = math.sqrt(c)
            chord = torch.sqrt(torch.sum((u_v - v_v) ** 2, dim=-1) + 1e-12)
            du = safe_clamp_min(1.0 - c * torch.sum(u_v * u_v, dim=-1), 1e-6)
            dv = safe_clamp_min(1.0 - c * torch.sum(v_v * v_v, dim=-1), 1e-6)
            return (2.0 / sqrt_c) * torch.asinh(sqrt_c * chord / torch.sqrt(du * dv))
        if geom == "product":
            sq = torch.zeros(u_v.shape[:-1], dtype=u_v.dtype, device=u_v.device)
            for (s, e), bg, bc, bw in zip(model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights):
                ub, vb = u_v[..., s:e], v_v[..., s:e]
                if bg == "lorentz":
                    dk = lorentz_distance(ub, vb, bc)
                elif bg == "hyperbolic":
                    sc = math.sqrt(bc)
                    ch = torch.sqrt(torch.sum((ub - vb) ** 2, dim=-1) + 1e-12)
                    du_b = safe_clamp_min(1.0 - bc * torch.sum(ub * ub, dim=-1), 1e-6)
                    dv_b = safe_clamp_min(1.0 - bc * torch.sum(vb * vb, dim=-1), 1e-6)
                    dk = (2.0 / sc) * torch.asinh(sc * ch / torch.sqrt(du_b * dv_b))
                else:
                    dk = torch.sqrt(torch.sum((ub - vb) ** 2, dim=-1) + 1e-12)
                sq = sq + float(bw) * (dk * dk)
            if torch.is_grad_enabled():
                eps = 1e-24 if sq.dtype == torch.float64 else 1e-14
                return torch.sqrt(safe_clamp_min(sq, 0.0) + eps)
            return torch.sqrt(safe_clamp_min(sq, 0.0))
        d_e = torch.sqrt(torch.sum((u_v - v_v) ** 2, dim=-1) + 1e-12)
        sc = float(getattr(model, "distance_scale", 1.0))
        return d_e if sc == 1.0 else d_e * sc

    with scoped_torch_seed(args.seed, device):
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
                logits = torch.cat([-dp.unsqueeze(1), -dn], dim=1) / float(cfg.temperature)
                logits[:, 1:] = logits[:, 1:].masked_fill(bad_neg, -1e9)
                loss = F.cross_entropy(logits, torch.zeros(len(u), dtype=torch.long, device=device))
                if cfg.stress_weight > 0:
                    bn = min(1024, len(u))
                    ns = u[:bn]
                    lcol = torch.randint(0, len(lm_rows_t), (bn,), device=device)
                    true_d = lm_hops_t[ns.cpu(), lcol.cpu()].to(device)
                    pred_d = _pair_dist(emb[ns], emb[lm_rows_t[lcol]])
                    loss = loss + cfg.stress_weight * (((pred_d - F.softplus(dist_scale) * true_d) / safe_clamp_min(true_d, 1.0)) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if geom == "hyperbolic" and emb.grad is not None:
                    with torch.no_grad():
                        sq = safe_clamp_max((emb.data * emb.data).sum(dim=-1, keepdim=True), (1.0 - 1e-4) / c)
                        emb.grad.mul_(((1.0 - c * sq) ** 2) * 0.25)
                elif geom == "product" and emb.grad is not None:
                    with torch.no_grad():
                        for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                            if bg == "hyperbolic":
                                blk = emb.data[:, s:e]
                                sq = safe_clamp_max((blk * blk).sum(dim=-1, keepdim=True), (1.0 - 1e-4) / bc)
                                emb.grad[:, s:e].mul_(((1.0 - bc * sq) ** 2) * 0.25)
                torch.nn.utils.clip_grad_norm_([emb], 2.0)
                opt.step()
                with torch.no_grad():
                    if anchor is not None:
                        emb.data[anchor].zero_()
                    if geom == "hyperbolic":
                        max_n = 0.985 / math.sqrt(c)
                        nrm = safe_clamp_min(torch.linalg.vector_norm(emb.data, dim=-1, keepdim=True), 1e-12)
                        emb.data.mul_(safe_clamp_max(max_n / nrm, 1.0))
                    elif geom == "lorentz":
                        nrm = safe_clamp_min(torch.linalg.vector_norm(emb.data, dim=-1, keepdim=True), 1e-12)
                        emb.data.mul_(safe_clamp_max(40.0 / nrm, 1.0))
                    elif geom == "product":
                        for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                            blk = emb.data[:, s:e]
                            if bg == "hyperbolic":
                                max_n = 0.985 / math.sqrt(bc)
                                nrm = safe_clamp_min(torch.linalg.vector_norm(blk, dim=-1, keepdim=True), 1e-12)
                                blk.mul_(safe_clamp_max(max_n / nrm, 1.0))
                            elif bg == "lorentz":
                                nrm = safe_clamp_min(torch.linalg.vector_norm(blk, dim=-1, keepdim=True), 1e-12)
                                blk.mul_(safe_clamp_max(40.0 / nrm, 1.0))
            sched.step()

    with torch.no_grad():
        model.coordinates().copy_(emb.detach().cpu())


def _fit_single_block_landmark(basis, dim, geom, curvature, anchor, length, distance_scale):
    """Compute closed-form landmark coordinates for one homogeneous block (euclidean, hyperbolic, or lorentz)."""
    curv = float(curvature) if geom in ("hyperbolic", "lorentz") else None
    max_hops = int(basis.hops.max())
    blk_len = length
    if blk_len is None:
        blk_len = min(1., 6 / (math.sqrt(curv) * max(1, max_hops))) if curv else 1.
    if not math.isfinite(blk_len) or blk_len <= 0:
        raise ValueError("landmark_edge_length must be finite and positive")
    n = basis.hops.shape[1]
    representatives, group, counts = basis.distance_profiles
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        center, projection = _spectral_projection(basis.hops[:, basis.rows].astype(float) * blk_len, dim, curv)
        root_coordinates = None
        if anchor is not None:
            root_coordinates = _spatial_coordinates(basis.hops[:, anchor], blk_len, center, projection, curv)
        unique_coordinates = np.empty((len(representatives), projection.shape[1]), dtype=np.float32)
        for start in range(0, len(representatives), 8192):
            block = slice(start, start + 8192)
            points = _spatial_coordinates(basis.hops[:, representatives[block]].T, blk_len, center, projection, curv)
            if geom == "hyperbolic":
                points = _poincare_coordinates(points, root_coordinates, curv)
            elif geom == "lorentz":
                points = _lorentz_coordinates(points, root_coordinates, curv)
            else:
                if root_coordinates is not None:
                    points -= root_coordinates
                points /= distance_scale
            coordinates = points.astype(np.float32)
            if not np.isfinite(coordinates).all() or (geom == "hyperbolic" and
                    np.any(curv * np.square(coordinates.astype(float)).sum(axis=1) >= 1)):
                raise ValueError("Coordinates exceed export precision. Reduce landmark_edge_length.")
            coordinates[coordinates == 0] = 0.0
            unique_coordinates[block] = coordinates
        if anchor is not None:
            unique_coordinates[group[anchor]] = 0.
    return unique_coordinates, projection.shape[1], blk_len, representatives, group, counts


def fit_coordinates(basis, args, root, dataset=None):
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
                eff_dims = 0
                representatives, group, counts = basis.distance_profiles
                block_lengths = []
                for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                    u_blk, r_blk, blk_len, _, _, _ = _fit_single_block_landmark(
                        basis, e - s, bg, bc, anchor, cfg.edge_length, 1.0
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
        rounded = np.round(coords_np, decimals=4)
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
