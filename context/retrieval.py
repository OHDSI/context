import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def edge_index(edges, num_nodes):
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError("Edge index outside the coordinate table")
    result = csr_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(num_nodes, num_nodes))
    result.sort_indices()
    return result


def _is_bool_scalar(value) -> bool:
    if isinstance(value, (bool, np.bool_)) or str(getattr(value, "dtype", "")) in ("bool", "torch.bool"):
        return True
    if isinstance(value, np.ndarray) and value.ndim == 0 and isinstance(value.item(), (bool, np.bool_)):
        return True
    return False


def _is_complex_scalar(value) -> bool:
    if isinstance(value, (complex, np.complexfloating)) or "complex" in str(getattr(value, "dtype", "")):
        return True
    if isinstance(value, np.ndarray) and value.ndim == 0 and isinstance(value.item(), (complex, np.complexfloating)):
        return True
    return False


def _finite_real_scalar(value) -> float:
    if value is None or _is_bool_scalar(value) or _is_complex_scalar(value) or getattr(value, "ndim", 0) != 0:
        raise ValueError("Expected a finite real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Expected a finite real scalar") from error
    if not np.isfinite(out):
        raise ValueError("Expected a finite real scalar")
    return out


def query_rows(adjacency, limit, seed):
    if (
        _is_bool_scalar(limit) or _is_bool_scalar(seed)
        or not isinstance(limit, (int, np.integer)) or not isinstance(seed, (int, np.integer))
    ):
        raise ValueError("Query limit and seed must be non-bool integers")
    limit = int(limit)
    seed = int(seed)
    eligible = np.flatnonzero(np.diff(adjacency.indptr))
    if limit < 0:
        raise ValueError("Query limit must be nonnegative")
    if seed < 0:
        raise ValueError("Query seed must be nonnegative")
    if limit and limit < len(eligible):
        return np.sort(np.random.default_rng(seed).choice(eligible, limit, replace=False))
    return eligible


def _neighbors(adjacency, source):
    start, stop = adjacency.indptr[source:source + 2]
    return adjacency.indices[start:stop]


def _score_counts(scores, thresholds):
    if len(thresholds) == 1:
        return np.count_nonzero(scores < thresholds[0]), np.count_nonzero(scores <= thresholds[0])
    if len(thresholds) <= 12:
        less = np.fromiter((np.count_nonzero(scores < value) for value in thresholds), dtype=np.int64)
        through = np.fromiter((np.count_nonzero(scores <= value) for value in thresholds), dtype=np.int64)
        return less, through
    insertion_left = np.searchsorted(thresholds, scores, side="left")
    insertion_right = np.searchsorted(thresholds, scores, side="right")
    less = np.cumsum(np.bincount(insertion_right, minlength=len(thresholds) + 1))[:-1]
    through = np.cumsum(np.bincount(insertion_left, minlength=len(thresholds) + 1))[:-1]
    return less, through


from context.methods import normalize_geometry


def _lorentz_sinh_half_np(left, right, c, tl=None, tr=None):
    """3-regime cancellation- and overflow-free float64 s = sinh(sqrt(c)*d/2) = sqrt(delta/2) >= 0."""
    inv_c = 1.0 / c
    sqrt_c = np.sqrt(c)
    u_sq = np.einsum("ij,ij->i", left, left)
    v_sq = np.einsum("ij,ij->i", right, right)
    if tl is None:
        tl = np.sqrt(inv_c + u_sq)
    if tr is None:
        tr = np.sqrt(inv_c + v_sq)
    thresh = 1e-2 * inv_c
    far_u = u_sq > thresh
    far_v = v_sq > thresh
    if np.any(far_u) and np.any(far_v):
        ru = np.sqrt(np.maximum(u_sq, thresh))
        rv = np.sqrt(np.maximum(v_sq, thresh))
        a_rad = tl + ru
        b_rad = tr + rv
        u_hat = left / ru[:, None]
        v_hat = right / rv[:, None]
        s_rad = (a_rad[:, None] - b_rad[None, :]) / (2.0 * np.sqrt(a_rad)[:, None] * np.sqrt(b_rad)[None, :])
        ang_unit = np.sqrt(np.maximum(cdist(u_hat, v_hat, metric="sqeuclidean"), 0.0))
        s_ang = (0.5 * sqrt_c * np.sqrt(ru)[:, None] * np.sqrt(rv)[None, :]) * ang_unit
        s_polar = np.hypot(s_rad, s_ang)
        if np.all(far_u) and np.all(far_v):
            return s_polar
    else:
        s_polar = None
    near_u = ~far_u
    near_v = ~far_v
    lc = np.where(near_u[:, None], left, 0.0)
    rc = np.where(near_v[:, None], right, 0.0)
    tlc = np.sqrt(inv_c + np.einsum("ij,ij->i", lc, lc))
    trc = np.sqrt(inv_c + np.einsum("ij,ij->i", rc, rc))
    s_cart = np.sqrt(
        np.maximum(0.25 * c * (cdist(lc, rc, metric="sqeuclidean") - np.square(tlc[:, None] - trc[None, :])), 0.0)
    )
    if s_polar is None and not np.any(far_u) and not np.any(far_v):
        return s_cart
    lf = np.where(far_u[:, None], left, 0.0)
    rf = np.where(far_v[:, None], right, 0.0)
    tlf = np.where(far_u, tl, 0.0)
    trf = np.where(far_v, tr, 0.0)
    tln = np.where(near_u, tl, 0.0)
    trn = np.where(near_v, tr, 0.0)
    dot_mixed = np.einsum("ik,jk->ij", lf, rc) + np.einsum("ik,jk->ij", lc, rf)
    prod_t_mixed = (tlf[:, None] * trn[None, :]) + (tln[:, None] * trf[None, :])
    s_direct = np.sqrt(np.maximum(0.5 * (c * (prod_t_mixed - dot_mixed) - 1.0), 0.0))
    both_far = far_u[:, None] & far_v[None, :]
    both_near = near_u[:, None] & near_v[None, :]
    out = np.where(both_near, s_cart, s_direct)
    if s_polar is not None:
        out = np.where(both_far, s_polar, out)
    return out


def _lorentz_delta_np(left, right, c, tl=None, tr=None):
    """Exact 3-regime float64 delta = 2 * sinh^2(sqrt(c)*d/2) >= 0."""
    s = _lorentz_sinh_half_np(left, right, c, tl, tr)
    return 2.0 * (s * s)


def _euclidean_cdist(left, right):
    scale = max(float(np.max(np.abs(left))) if left.size else 0.0, float(np.max(np.abs(right))) if right.size else 0.0)
    if np.isfinite(scale) and (scale > 1e140 or (0.0 < scale < 1e-140)):
        return cdist(left / scale, right / scale, metric="euclidean") * scale
    return cdist(left, right, metric="euclidean")


def _block_scores(left, right, geometry, curvature, left_meta, right_meta, block_spec=None):
    if geometry == "euclidean":
        return _euclidean_cdist(left, right)
    if geometry == "hyperbolic":
        sc = np.sqrt(float(curvature))
        scores = cdist(left * sc, right * sc, metric="sqeuclidean")
        return scores / right_meta[None, :]
    if geometry == "lorentz":
        return _lorentz_sinh_half_np(left, right, float(curvature), left_meta, right_meta)
    if geometry == "product":
        slices, geoms, curvs, weights = block_spec
        terms = []
        for (s, e), bg, bc, bw in zip(slices, geoms, curvs, weights):
            bg_n = normalize_geometry(bg)
            lb, rb = left[:, s:e], right[:, s:e]
            if bg_n == "euclidean":
                dk = _euclidean_cdist(lb, rb)
            elif bg_n == "hyperbolic":
                c = float(bc)
                sc = np.sqrt(c)
                lu, ru = lb * sc, rb * sc
                ml = np.maximum(1.0 - np.einsum("ij,ij->i", lu, lu), 1e-15)
                mr = np.maximum(1.0 - np.einsum("ij,ij->i", ru, ru), 1e-15)
                chord = cdist(lu, ru, metric="euclidean")
                dk = (2.0 / sc) * np.arcsinh(chord / (np.sqrt(ml)[:, None] * np.sqrt(mr)[None, :]))
            else:  # lorentz
                c = float(bc)
                sc = np.sqrt(c)
                s_val = _lorentz_sinh_half_np(lb, rb, c)
                dk = (2.0 / sc) * np.arcsinh(s_val)
            terms.append(np.sqrt(float(bw)) * dk)
        if len(terms) == 1:
            return terms[0]
        m = np.maximum.reduce(terms)
        nz = m > 0
        safe_m = np.where(nz, m, 1.0)
        sq_s = np.zeros_like(m)
        for t in terms:
            r = np.where(nz, t / safe_m, 0.0)
            sq_s += r * r
        return np.where(nz, safe_m * np.sqrt(sq_s), 0.0)
    raise ValueError(f"Unknown geometry {geometry!r}")


def rank_neighbors(points, targets, queries, curvature=None, known=None, batch_size=32, candidate_block=32768,
                   *, geometry=None, block_spec=None):
    points = np.asarray(points, dtype=np.float64, order="C")
    queries = np.asarray(queries, dtype=np.int64)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("Expected a finite matrix of coordinates")
    if not len(queries) or queries.min() < 0 or queries.max() >= len(points):
        raise ValueError("Eligible query rows are required")
    if (
        _is_bool_scalar(batch_size) or _is_bool_scalar(candidate_block)
        or not isinstance(batch_size, (int, np.integer)) or not isinstance(candidate_block, (int, np.integer))
        or int(batch_size) < 1 or int(candidate_block) < 1
    ):
        raise ValueError("Ranking block sizes must be positive")
    batch_size = int(batch_size)
    candidate_block = int(candidate_block)
    if geometry is None:
        geometry = "hyperbolic" if curvature is not None else "euclidean"
    else:
        geometry = normalize_geometry(geometry)
    aux = None
    if geometry == "hyperbolic":
        try:
            curvature = _finite_real_scalar(curvature)
        except ValueError as error:
            raise ValueError("Curvature must be finite and positive") from error
        if curvature <= 0:
            raise ValueError("Curvature must be finite and positive")
        sc_p = np.sqrt(curvature)
        with np.errstate(over="ignore", invalid="ignore"):
            pu = points * sc_p
            aux = 1.0 - np.einsum("ij,ij->i", pu, pu)
        if not np.isfinite(aux).all() or (aux <= 0).any():
            raise ValueError("Coordinates lie outside the open Poincaré ball")
    elif geometry == "lorentz":
        try:
            curvature = _finite_real_scalar(curvature)
        except ValueError as error:
            raise ValueError("Curvature must be finite and positive") from error
        if curvature <= 0:
            raise ValueError("Curvature must be finite and positive")
        with np.errstate(over="ignore", invalid="ignore"):
            aux = np.sqrt((1.0 / float(curvature)) + np.einsum("ij,ij->i", points, points))
        if not np.isfinite(aux).all():
            raise ValueError("Lorentz coordinates overflow finite float64 hyperboloid time coordinate")
    elif geometry == "product":
        if block_spec is None or not isinstance(block_spec, (list, tuple)) or len(block_spec) != 4:
            raise ValueError("Product geometry retrieval requires block_spec=(slices, geoms, curvs, weights)")
        slices, geoms, curvs, weights = block_spec
        if (
            not isinstance(slices, (list, tuple)) or not isinstance(geoms, (list, tuple))
            or not isinstance(curvs, (list, tuple)) or not isinstance(weights, (list, tuple))
            or not slices or not (len(slices) == len(geoms) == len(curvs) == len(weights))
        ):
            raise ValueError("Product block_spec entries (slices, geoms, curvs, weights) must be non-empty and of equal length")
        norm_slices = []
        norm_curvs = []
        norm_weights = []
        for sl, bg, bc, bw in zip(slices, geoms, curvs, weights):
            if not isinstance(sl, (list, tuple)) or len(sl) != 2:
                raise ValueError(f"Invalid product block slice {sl!r}")
            s, e = sl
            if (
                _is_bool_scalar(s) or _is_bool_scalar(e)
                or not (isinstance(s, (int, np.integer)) and isinstance(e, (int, np.integer)) and 0 <= int(s) < int(e) <= points.shape[1])
            ):
                raise ValueError(f"Product block slice {(s, e)!r} is out of bounds for width {points.shape[1]}")
            norm_slices.append((int(s), int(e)))
            try:
                bw_f = _finite_real_scalar(bw)
            except ValueError as error:
                raise ValueError("Product block weights must be finite and positive") from error
            if bw_f <= 0:
                raise ValueError("Product block weights must be finite and positive")
            norm_weights.append(bw_f)
            if not isinstance(bg, str):
                raise ValueError(f"Unsupported product block geometry {bg!r}")
            bg_n = normalize_geometry(bg)
            if bg_n not in ("euclidean", "hyperbolic", "lorentz"):
                raise ValueError(f"Unsupported product block geometry {bg!r}")
            if bg_n == "euclidean":
                try:
                    bc_f = _finite_real_scalar(bc)
                except ValueError as error:
                    raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}") from error
                if bc_f != 0.0:
                    raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}")
                norm_curvs.append(0.0)
            elif bg_n == "hyperbolic":
                try:
                    bc_f = _finite_real_scalar(bc)
                except ValueError as error:
                    raise ValueError("Poincaré product block curvature must be finite and positive") from error
                if bc_f <= 0:
                    raise ValueError("Poincaré product block curvature must be finite and positive")
                norm_curvs.append(bc_f)
                blk = points[:, int(s):int(e)]
                sc_b = np.sqrt(bc_f)
                with np.errstate(over="ignore", invalid="ignore"):
                    bu = blk * sc_b
                    m_blk = 1.0 - np.einsum("ij,ij->i", bu, bu)
                if not np.isfinite(m_blk).all() or (m_blk <= 0).any():
                    raise ValueError("Poincaré product block coordinates lie outside the open Poincaré ball")
            elif bg_n == "lorentz":
                try:
                    bc_f = _finite_real_scalar(bc)
                except ValueError as error:
                    raise ValueError("Lorentz product block curvature must be finite and positive") from error
                if bc_f <= 0:
                    raise ValueError("Lorentz product block curvature must be finite and positive")
                norm_curvs.append(bc_f)
                blk = points[:, int(s):int(e)]
                with np.errstate(over="ignore", invalid="ignore"):
                    t_blk = np.sqrt((1.0 / bc_f) + np.einsum("ij,ij->i", blk, blk))
                if not np.isfinite(t_blk).all():
                    raise ValueError("Lorentz product block coordinates overflow finite float64 hyperboloid time coordinate")
        sorted_sl = sorted(norm_slices)
        for (_, pe), (cs, _) in zip(sorted_sl, sorted_sl[1:]):
            if pe > cs:
                raise ValueError(f"Product block_slices must not overlap: {norm_slices!r}")
        block_spec = (tuple(norm_slices), tuple(geoms), tuple(norm_curvs), tuple(norm_weights))
    elif geometry != "euclidean":
        raise ValueError(f"Unsupported embedding geometry {geometry!r}")
    edge_rank_sum = macro_rank_sum = ap_sum = 0.0
    positives_count = 0
    for first in range(0, len(queries), batch_size):
        sources = queries[first:first + batch_size]
        groups = []
        for source in sources:
            relevant = _neighbors(targets, source)
            if not len(relevant) or np.any(relevant == source):
                raise ValueError("Each query requires non-self positive targets")
            excluded = np.array([source]) if known is None else np.union1d(
                np.setdiff1d(_neighbors(known, source), relevant, assume_unique=True), [source])
            l_meta = aux[source:source + 1] if aux is not None else None
            r_meta = aux[relevant] if aux is not None else None
            scores = _block_scores(points[source:source + 1], points[relevant], geometry, curvature, l_meta, r_meta, block_spec)[0]
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite retrieval distances")
            thresholds, counts = np.unique(scores, return_counts=True)
            groups.append((thresholds, counts, excluded, np.zeros_like(counts), np.zeros_like(counts)))
        for start in range(0, len(points), candidate_block):
            stop = min(start + candidate_block, len(points))
            l_meta = aux[sources] if aux is not None else None
            r_meta = aux[start:stop] if aux is not None else None
            scores = _block_scores(points[sources], points[start:stop], geometry, curvature, l_meta, r_meta, block_spec)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite retrieval distances")
            for row, (thresholds, _, excluded, less, through) in zip(scores, groups):
                left, right = excluded.searchsorted([start, stop])
                row[excluded[left:right] - start] = np.inf
                below, at_or_below = _score_counts(row, thresholds)
                less += below
                through += at_or_below
        for _, counts, _, less, through in groups:
            positive_through = np.cumsum(counts)
            positives = positive_through[-1]
            midpoint = (less + through + 1) / 2
            filtered_rank = 1 + (less + through - 2 * positive_through + counts) / 2
            edge_rank_sum += counts @ filtered_rank
            macro_rank_sum += (counts @ midpoint) / positives
            ap_sum += (counts @ (positive_through / through)) / positives
            positives_count += positives
    return {"mean_rank": float(edge_rank_sum / positives_count), "macro_average_precision": float(ap_sum / len(queries)),
            "macro_mean_positive_midrank": float(macro_rank_sum / len(queries)), "queries": len(queries),
            "eligible_queries": int(np.count_nonzero(np.diff(targets.indptr))), "candidates": len(points),
            "positive_edges_evaluated": int(positives_count)}


def evaluate(points, geometry, targets, known, queries, curvature=1.0, distance_scale=1.0, *, block_spec=None):
    g = normalize_geometry(geometry)
    try:
        ds = _finite_real_scalar(distance_scale)
    except ValueError as error:
        raise ValueError("Expected a supported geometry and a positive distance scale") from error
    if g not in ("euclidean", "hyperbolic", "lorentz", "product") or ds <= 0:
        raise ValueError("Expected a supported geometry and a positive distance scale")
    curv = curvature if g in ("hyperbolic", "lorentz") else None
    return rank_neighbors(points, edge_index(targets, len(points)), queries,
                          curv, edge_index(known, len(points)), geometry=g, block_spec=block_spec)
