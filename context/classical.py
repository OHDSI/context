from collections import deque
from dataclasses import asdict
import math

import numpy as np
import rustworkx as rx
import scipy
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, aslinearoperator, eigsh, spsolve_triangular
import torch
from torch import nn
from torch.nn import functional as F

from context.methods import normalize_geometry, resolve_method_config, resolve_method_spec
from context.model import _is_bool, create_embedding, safe_clamp_min, scoped_torch_seed
from context.relations import build_sibling_table, compute_dag_depth_and_ic


METHODS = (
    "random", "adjacency_svd", "ic_tc_svd", "laplacian", "fastrp", "ancestor",
    "hope", "deepwalk", "node2vec", "order", "graph_autoencoder",
)


def validate_settings(args):
    spec, _ = resolve_method_spec(args.training_method)
    cfg = resolve_method_config(args)
    parent = spec.name
    allow_gpu = (
        (parent == "order" and cfg.mode == "vendrov")
        or (parent == "autoencoder" and cfg.decoder == "cosine_infonce")
    )
    if normalize_geometry(args.geometry) != "euclidean" or (not allow_gpu and str(args.device) != "cpu"):
        raise ValueError(f"{args.training_method} produces native Euclidean vectors on CPU. Use --geometry euclidean --device cpu.")
    if _is_bool(args.embedding_dim) or isinstance(args.embedding_dim, (np.timedelta64, np.datetime64)) or not isinstance(args.embedding_dim, (int, np.integer)) or args.embedding_dim < 1:
        raise ValueError("embedding_dim must be positive")
    if parent == "order" and cfg.mode == "vendrov" and (
        _is_bool(args.batch_size) or isinstance(args.batch_size, (np.timedelta64, np.datetime64)) or not isinstance(args.batch_size, (int, np.integer)) or args.batch_size < 1
    ):
        raise ValueError("order (mode=vendrov) requires a positive batch_size")
    if parent == "autoencoder" and cfg.decoder == "cosine_infonce" and (
        _is_bool(args.batch_size) or isinstance(args.batch_size, (np.timedelta64, np.datetime64)) or not isinstance(args.batch_size, (int, np.integer)) or args.batch_size < 1
    ):
        raise ValueError("autoencoder (decoder=cosine_infonce) requires a positive batch_size")
    if parent == "svd" and cfg.matrix in ("katz", "ppr") and args.embedding_dim < 2:
        raise ValueError("HOPE / STRAP-PPR requires at least two coordinates and a finite, positive katz_beta")
    if parent == "walks":
        from context.walks import validate_walk_settings
        validate_walk_settings(args)


def _validate_seed(seed) -> int:
    if _is_bool(seed) or isinstance(seed, (np.timedelta64, np.datetime64)) or not isinstance(seed, (int, np.integer)) or not (0 <= int(seed) < (1 << 63)):
        raise ValueError("seed must be a non-negative 64-bit integer")
    return int(seed)


def _random_features(ids, dimensions, seed, ternary=False):
    seed = _validate_seed(seed)
    rng = np.random.default_rng(seed)
    order = np.argsort(np.asarray(ids), kind="stable")
    result = np.empty((len(ids), dimensions), dtype=np.float32)
    for start in range(0, len(ids), 32768):
        block = order[start:start + 32768]
        shape = (len(block), dimensions)
        if ternary:
            draws = rng.integers(6, size=shape, dtype=np.int8)
            result[block] = ((draws == 0).astype(np.float32) - (draws == 1)) * np.float32(math.sqrt(3 / dimensions))
        else:
            result[block] = rng.standard_normal(size=shape, dtype=np.float32) / np.float32(math.sqrt(dimensions))
    return result


def _transition(adjacency):
    degree = np.diff(adjacency.indptr)
    transition = adjacency.astype(np.float32)
    transition.data = np.repeat((1. / np.maximum(1, degree)).astype(np.float32), degree)
    return transition, degree


def _row_l2_norm(mat):
    nrm = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(nrm, 1e-8)


def diffusion(dataset, args):
    _validate_seed(args.seed)
    cfg = resolve_method_config(args)
    fast = cfg.mode == "fastrp"
    adjacency = dataset.adjacency(False) if fast else dataset.adjacency(True).T.tocsr()
    transition, degree = _transition(adjacency)
    identity = _random_features(dataset.concept_ids, args.embedding_dim, args.seed, ternary=fast)
    if fast:
        scales = np.zeros(len(degree), dtype=np.float32)
        nonzero = degree > 0
        scales[nonzero] = (degree[nonzero] / degree.sum()) ** cfg.degree_exponent
        moving = identity * scales[:, None]
        if cfg.hop_weighting == "geometric":
            hop_weights = [0.5 ** h for h in range(cfg.diffusion_steps)]
            total_w = sum(hop_weights)
            hop_weights = [w / total_w for w in hop_weights]
        else:
            hop_weights = [1.0 / cfg.diffusion_steps] * cfg.diffusion_steps
        result = np.zeros_like(moving)
        for w in hop_weights:
            moving = transition @ moving
            term = _row_l2_norm(moving) if cfg.per_hop_normalize else moving
            result += np.float32(w) * term
        id_mix = float(cfg.identity_mix)
        id_term = _row_l2_norm(identity) if cfg.per_hop_normalize else identity
        diffused = (1.0 - id_mix) * result + id_mix * id_term if id_mix > 0 else result
        if cfg.per_hop_normalize:
            diffused = _row_l2_norm(diffused)
        return diffused, {
            "algorithm": "FastRP", "walk_direction": "undirected",
            "hop_weights": hop_weights, "projection_density": 1 / 3,
            "degree_exponent": cfg.degree_exponent, "fastrp_identity_mix": id_mix,
            "hop_weighting": cfg.hop_weighting, "per_hop_normalize": cfg.per_hop_normalize,
            "method_params": asdict(cfg),
        }
    moving = identity
    mass = np.ones(len(identity), dtype=np.float32)
    weighted = np.zeros_like(identity)
    total_mass = np.zeros_like(mass)
    for hop in range(cfg.diffusion_steps):
        moving = transition @ moving
        mass = transition @ mass
        weight = cfg.decay ** hop
        weighted += weight * moving
        total_mass += weight * mass
    np.divide(weighted, total_mass[:, None], out=weighted, where=total_mass[:, None] > 0)
    weighted[total_mass == 0] = identity[total_mass == 0]
    return (1 - cfg.mix) * identity + cfg.mix * weighted, {
        "algorithm": "all-parent diffusion with a concept identity residual", "walk_direction": "child_to_parent",
        "ancestor_mix": cfg.mix, "ancestor_decay": cfg.decay, "diffusion_steps": cfg.diffusion_steps,
        "method_params": asdict(cfg),
    }


def _svd(operator, rank, seed, iterations):
    n = operator.shape[0]
    rank = min(rank, n)
    if n <= 256:
        left, singular, right = np.linalg.svd(operator.matmat(np.eye(n)), full_matrices=False)
    else:
        width = min(n, rank + 8)
        rng = np.random.default_rng(seed)
        probe = rng.normal(size=(n, width))
        def orthogonal(matrix):
            return np.linalg.qr(matrix, mode="reduced")[0]
        basis = orthogonal(operator.matmat(probe))
        for _ in range(iterations):
            basis = orthogonal(operator.matmat(orthogonal(operator.rmatmat(basis))))
        small, singular, right = np.linalg.svd(operator.rmatmat(basis).T, full_matrices=False)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            left = basis @ small
        if not np.isfinite(left).all():
            raise ValueError("Nonfinite singular-vector projection")
    usable = min(rank, int(np.count_nonzero(singular > singular[0] * n * np.finfo(float).eps)))
    left, right = left[:, :usable], right[:usable].T
    signs = np.sign(left[np.argmax(np.abs(left), axis=0), np.arange(usable)])
    scale = np.sqrt(singular[:usable]) * signs
    return left * scale, right * scale


def _directed_graph(n, sources, targets):
    graph = rx.PyDiGraph(multigraph=False)
    graph.add_nodes_from(range(n))
    for start in range(0, len(sources), 32768):
        block = slice(start, start + 32768)
        graph.add_edges_from_no_data(list(zip(sources[block], targets[block])))
    return graph


def _vendrov_order_coordinates(dataset, args, cfg):
    """True learned Vendrov et al. (ICLR 2016) Order Embeddings in R_+^d."""
    from context.sota import transitive_closure_pairs

    seed_i = _validate_seed(args.seed)
    dag = transitive_closure_pairs(dataset)
    n, d = dataset.num_nodes, args.embedding_dim
    device = torch.device(args.device)
    min_depth, _ = compute_dag_depth_and_ic(dataset)
    anc_all = dag["tc_anc"]
    des_all = dag["tc_desc"]
    if not len(anc_all):
        return np.zeros((n, d), dtype=np.float32), {"algorithm": "Vendrov Order Embeddings (ICLR 2016)", "method_params": asdict(cfg)}

    sib_table, sib_len = build_sibling_table(dataset, seed=seed_i, blocked_sorted=dag["blocked_sorted"])
    sib_table_t = torch.from_numpy(sib_table).to(device)
    sib_len_t = torch.from_numpy(sib_len).to(device)

    with scoped_torch_seed(seed_i, device):
        rng = np.random.default_rng(seed_i)
        depth_t = torch.from_numpy(min_depth.astype(np.float32)).to(device)
        raw = nn.Parameter((0.05 * depth_t.unsqueeze(1) + 0.05 * torch.rand(n, d, device=device)).clone())
        opt = torch.optim.Adam([raw], lr=cfg.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.1)
        cap = 900_000 if cfg.samples_per_epoch is None else cfg.samples_per_epoch
        if _is_bool(args.batch_size) or isinstance(args.batch_size, (np.timedelta64, np.datetime64)) or not isinstance(args.batch_size, (int, np.integer)) or args.batch_size < 1:
            raise ValueError("order (mode=vendrov) requires a positive batch_size")
        bs = min(args.batch_size, max(1, min(len(anc_all), cap) if cap > 0 else len(anc_all)))

        for _ in range(cfg.epochs):
            if cap > 0 and len(anc_all) > cap:
                sel = rng.choice(len(anc_all), size=cap, replace=False)
                p_arr, c_arr = anc_all[sel], des_all[sel]
            else:
                p_arr, c_arr = anc_all, des_all
            p_t = torch.from_numpy(p_arr.astype(np.int64)).to(device)
            c_t = torch.from_numpy(c_arr.astype(np.int64)).to(device)
            perm = torch.randperm(len(p_t), device=device)
            for start in range(0, len(p_t), bs):
                idx = perm[start:start + bs]
                p, ch = p_t[idx], c_t[idx]
                negs = torch.randint(0, n, (len(p), 4), device=device)
                if cfg.hard_negative_fraction > 0:
                    n_hard = max(1, int(round(4 * cfg.hard_negative_fraction)))
                    lens = sib_len_t[p]
                    has = lens > 0
                    if has.any():
                        lens_c = lens.clamp(min=1).unsqueeze(1)
                        slot = (torch.rand((len(p), n_hard), device=device) * lens_c).long()
                        slot = torch.minimum(slot, lens_c - 1)
                        hids = sib_table_t[p.unsqueeze(1), slot].long()
                        negs[:, :n_hard] = torch.where(has.unsqueeze(1), hids, negs[:, :n_hard])
                ep_v, ec_v, en_v = F.softplus(raw[p]), F.softplus(raw[ch]), F.softplus(raw[negs])
                e_pos = (safe_clamp_min(ep_v - ec_v, 0.0) ** 2).sum(dim=-1)
                e_rev = (safe_clamp_min(ec_v - ep_v, 0.0) ** 2).sum(dim=-1)
                e_neg = (safe_clamp_min(ep_v.unsqueeze(1) - en_v, 0.0) ** 2).sum(dim=-1)
                valid_neg = ((negs != ch.unsqueeze(1)) & (negs != p.unsqueeze(1))).float()
                neg_loss = (safe_clamp_min(cfg.margin - e_neg, 0.0) * valid_neg).sum() / safe_clamp_min(valid_neg.sum(), 1.0)
                loss = e_pos.mean() + 0.5 * safe_clamp_min(cfg.margin - e_rev, 0.0).mean() + neg_loss
                if cfg.local_pull_weight > 0:
                    loss = loss + cfg.local_pull_weight * ((ep_v - ec_v) ** 2).sum(dim=-1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Vendrov order loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([raw], 2.0)
                opt.step()
            sched.step()
    with torch.no_grad():
        pts = F.softplus(raw).cpu().numpy().astype(np.float32)
    return pts, {
        "algorithm": "Vendrov Order Embeddings (ICLR 2016)",
        "representation_format": "vendrov_order_cone",
        "direction": "parent_to_child",
        "epochs": cfg.epochs,
        "method_params": asdict(cfg),
    }


def order_coordinates(dataset, args):
    seed_i = _validate_seed(args.seed)
    cfg = resolve_method_config(args, method="order")
    if cfg.mode == "vendrov":
        return _vendrov_order_coordinates(dataset, args, cfg)
    adjacency = dataset.adjacency(True)
    graph = _directed_graph(dataset.num_nodes, *adjacency.nonzero())
    if not rx.is_directed_acyclic_graph(graph):
        raise ValueError("Topological rank coordinates require an acyclic graph")
    rng = np.random.default_rng(seed_i)
    ranks = np.arange(dataset.num_nodes, dtype=np.float64) / max(1, dataset.num_nodes - 1)
    points = np.empty((dataset.num_nodes, args.embedding_dim), dtype=np.float32)
    for axis in range(args.embedding_dim):
        priority = rng.permutation(dataset.num_nodes)
        ordered = rx.lexicographical_topological_sort(graph, key=lambda row: str(priority[row]))
        points[ordered, axis] = ranks
    return points, {"algorithm": "random-priority topological rank coordinates", "direction": "parent_to_child",
                    "linear_extensions": args.embedding_dim, "coordinate_range_before_centering": [0, 1],
                    "method_params": asdict(cfg)}


def ic_tc_svd_coordinates(dataset, args, cfg=None):
    """Closed-form Intrinsic Sánchez Information-Content Weighted Transitive-Closure SVD."""
    seed_i = _validate_seed(args.seed)
    if cfg is None:
        cfg = resolve_method_config(args)
    n, d = dataset.num_nodes, args.embedding_dim
    adj_dir = dataset.adjacency(True)
    adj_rev = adj_dir.T.tocsr()
    parents_of = [adj_rev.indices[adj_rev.indptr[i]:adj_rev.indptr[i + 1]].tolist() for i in range(n)]
    children_of = [adj_dir.indices[adj_dir.indptr[i]:adj_dir.indptr[i + 1]].tolist() for i in range(n)]
    _, ic = compute_dag_depth_and_ic(dataset)

    in_deg = np.array([len(p) for p in parents_of], dtype=np.int32)
    q = deque(int(r) for r in np.flatnonzero(in_deg == 0))
    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in children_of[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)
    if len(topo) != n:
        raise ValueError("ic_tc_svd requires a directed acyclic parent-to-child graph")

    rows_l, cols_l = [], []
    anc_sets = [set() for _ in range(n)]
    for u in topo:
        aset = {u}
        for p in parents_of[u]:
            aset.update(anc_sets[p])
        anc_sets[u] = aset
        ordered_anc = sorted(aset)
        rows_l.extend([u] * len(ordered_anc))
        cols_l.extend(ordered_anc)

    rows_arr = np.array(rows_l, dtype=np.int32)
    cols_arr = np.array(cols_l, dtype=np.int32)
    w = np.power(np.maximum(ic[cols_arr].astype(np.float64), 1e-4), cfg.ic_gamma)
    T = sparse.csr_matrix((w, (rows_arr, cols_arr)), shape=(n, n))
    row_norms = np.sqrt(np.asarray(T.multiply(T).sum(axis=1)).ravel())
    T = sparse.diags(1.0 / np.maximum(row_norms, 1e-8)) @ T

    left, _ = _svd(aslinearoperator(T), d, seed_i, cfg.svd_iterations)
    pts = np.zeros((n, d), dtype=np.float32)
    pts[:, :left.shape[1]] = left.astype(np.float32)
    if cfg.ic_norm_scale > 0:
        pts = _row_l2_norm(pts) * ((1.0 - cfg.ic_norm_scale) + cfg.ic_norm_scale * ic[:, None])
    return pts.astype(np.float32), {
        "algorithm": "Intrinsic Sánchez IC-weighted transitive-closure SVD",
        "ic_gamma": cfg.ic_gamma,
        "singular_rank": int(left.shape[1]),
        "transitive_closure_nnz": int(T.nnz),
        "method_params": asdict(cfg),
    }


def katz_operator(adjacency, beta):
    n = adjacency.shape[0]
    sources, targets = adjacency.nonzero()
    order = np.arange(n)
    if np.any(sources >= targets):
        graph = _directed_graph(n, sources, targets)
        try:
            order = np.asarray(rx.topological_sort(graph), dtype=np.intp)
        except rx.DAGHasCycle as error:
            raise ValueError("This taxonomy Katz solver requires a directed acyclic parent-to-child graph") from error
    upper = adjacency[order][:, order].tocsr().astype(np.float64)
    lower = upper.T.tocsr()
    system = (sparse.eye(n, format="csr") - beta * upper).tocsr()
    transpose = system.T.tocsr()

    def apply(block, reverse):
        matrix, triangular = (lower, transpose) if reverse else (upper, system)
        rhs = beta * (matrix @ block[order])
        result = np.empty_like(rhs)
        result[order] = spsolve_triangular(triangular, rhs, lower=reverse, unit_diagonal=True)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite Katz proximity. Reduce katz_beta.")
        return result

    return LinearOperator((n, n), dtype=np.float64, matvec=lambda x: apply(x, False), rmatvec=lambda x: apply(x, True),
                          matmat=lambda x: apply(x, False), rmatmat=lambda x: apply(x, True))


def strap_ppr_operator(adjacency, alpha=0.25, n_steps=8):
    """Bounded degree-normalized forward Personalized PageRank operator (STRAP, Yin & Wei KDD 2019)."""
    n = adjacency.shape[0]
    out_d = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64)
    p_fwd = sparse.diags(1.0 / np.maximum(out_d, 1.0)) @ adjacency.astype(np.float64)
    p_adj = p_fwd.T.tocsr()

    def _run(mat, block):
        out = np.zeros_like(block, dtype=np.float64)
        cur = block.astype(np.float64)
        decay = 1.0
        for _ in range(n_steps):
            cur = mat @ cur
            out += decay * cur
            decay *= (1.0 - alpha)
        return out

    return LinearOperator((n, n), dtype=np.float64,
                          matvec=lambda x: _run(p_fwd, x), rmatvec=lambda x: _run(p_adj, x),
                          matmat=lambda x: _run(p_fwd, x), rmatmat=lambda x: _run(p_adj, x))


def _normalized_2hop_operator(adjacency, two_hop_weight=0.5):
    n = adjacency.shape[0]
    deg = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = sparse.diags(1.0 / np.sqrt(np.maximum(deg, 1.0)))
    a_norm = (inv_sqrt @ adjacency.astype(np.float64) @ inv_sqrt).tocsr()

    def _apply(x):
        ax = a_norm @ x
        return ax if two_hop_weight == 0 else ax + float(two_hop_weight) * (a_norm @ ax)

    return LinearOperator((n, n), dtype=np.float64, matvec=_apply, rmatvec=_apply, matmat=_apply, rmatmat=_apply)


def laplacian_coordinates(adjacency, args):
    seed_i = _validate_seed(args.seed)
    cfg = resolve_method_config(args, method="laplacian")
    n = adjacency.shape[0]
    degree = np.diff(adjacency.indptr)
    active = np.flatnonzero(degree)
    points = np.zeros((n, args.embedding_dim), dtype=np.float32)
    if not len(active):
        return points, {"algorithm": "Laplacian Eigenmaps", "effective_dimensions": 0, "eigenvalues": [], "method_params": asdict(cfg)}
    sub = adjacency[active][:, active]
    count, membership = csgraph.connected_components(sub, directed=False)
    rank = min(args.embedding_dim, len(active) - count)
    if rank <= 0:
        return points, {
            "algorithm": "Laplacian Eigenmaps",
            "effective_dimensions": 0,
            "components_with_edges": int(count),
            "eigenvalues": [],
            "max_eigen_residual": 0.0,
            "method_params": asdict(cfg),
        }
    degrees = degree[active].astype(float)
    inv = sparse.diags(1 / np.sqrt(degrees))
    normalized = (inv @ sub @ inv).tocsr()
    volumes = np.bincount(membership, weights=degrees)
    constants = sparse.csr_matrix((np.sqrt(degrees / volumes[membership]), (np.arange(len(active)), membership)),
                                  shape=(len(active), count))
    def apply(block):
        return normalized @ block - 3 * (constants @ (constants.T @ block))
    if len(active) <= 256:
        eigenvalues, vectors = np.linalg.eigh(apply(np.eye(len(active))))
    else:
        operator = LinearOperator(sub.shape, matvec=apply, matmat=apply, dtype=np.float64)
        try:
            eigenvalues, vectors = eigsh(operator, k=rank, which="LA", tol=cfg.tolerance,
                                         v0=np.random.default_rng(seed_i).normal(size=len(active)),
                                         maxiter=cfg.iterations)
        except ArpackNoConvergence as error:
            raise ValueError(f"Laplacian eigensolver converged on {len(error.eigenvalues)}/{rank} axes. Increase spectral_iterations or relax spectral_tolerance.") from error
    take = np.argsort(eigenvalues)[::-1][:rank]
    values, vectors = eigenvalues[take], vectors[:, take]
    residual = np.linalg.norm(apply(vectors) - vectors * values, axis=0)
    signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(rank)])
    points[active, :rank] = vectors * signs / np.sqrt(degrees[:, None])
    return points, {"algorithm": "Laplacian Eigenmaps", "effective_dimensions": rank, "components_with_edges": int(count),
                    "eigenvalues": (1 - values).tolist(), "max_eigen_residual": float(residual.max()) if residual.size else 0.0,
                    "method_params": asdict(cfg)}


def fit_classical(dataset, args, root, stage):
    _validate_seed(args.seed)
    if (
        _is_bool(args.embedding_dim)
        or isinstance(args.embedding_dim, (np.timedelta64, np.datetime64))
        or not isinstance(args.embedding_dim, (int, np.integer))
        or int(args.embedding_dim) < 1
    ):
        raise ValueError(f"embedding_dim must be a positive integer, got {args.embedding_dim!r}")
    spec, _ = resolve_method_spec(args.training_method)
    cfg = resolve_method_config(args)
    parent, method, n, d = spec.name, args.training_method, dataset.num_nodes, int(args.embedding_dim)
    if n == 0:
        raise ValueError("A nonempty graph is required")
    if parent == "random":
        points = _random_features(dataset.concept_ids, d, args.seed)
        details = {"algorithm": "Gaussian concept-ID control", "uses_edges_for_coordinates": False, "method_params": asdict(cfg)}
    elif parent == "diffusion":
        points, details = diffusion(dataset, args)
    elif parent == "order":
        points, details = order_coordinates(dataset, args)
    elif parent == "autoencoder":
        from context.autoencoder import autoencoder_coordinates
        points, details = autoencoder_coordinates(dataset, args, stage)
    elif parent == "laplacian":
        points, details = laplacian_coordinates(dataset.adjacency(False), args)
    elif parent == "walks":
        from context.walks import walk_coordinates
        points, details = walk_coordinates(dataset, args, stage)
    elif parent == "svd":
        if cfg.matrix == "ic_tc":
            points, details = ic_tc_svd_coordinates(dataset, args, cfg)
        elif cfg.matrix in ("katz", "ppr"):
            adjacency = dataset.adjacency(True)
            if cfg.matrix == "ppr":
                operator = strap_ppr_operator(adjacency, alpha=cfg.ppr_alpha, n_steps=cfg.ppr_steps)
                algo_name = "STRAP-PPR asymmetric SVD"
            else:
                operator = katz_operator(adjacency, cfg.katz_beta)
                algo_name = "HOPE-Katz"
            width = d // 2
            left, right = _svd(operator, width, args.seed, cfg.svd_iterations)
            rank = left.shape[1]
            points = np.zeros((n, d), dtype=np.float32)
            if cfg.matrix == "ppr" and rank > 0:
                left = _row_l2_norm(left)
                right = _row_l2_norm(right)
            points[:, :rank] = left
            points[:, width:width + rank] = right
            details = {"algorithm": algo_name, "singular_rank": rank,
                       "solver": "exact" if n <= 256 else "randomized block SVD", "power_iterations": cfg.svd_iterations,
                       "katz_beta": cfg.katz_beta, "role_width": width, "directed_orientation": "parent_to_child",
                       "method_params": asdict(cfg)}
        else:  # matrix == "adjacency"
            adjacency = dataset.adjacency(False)
            if cfg.normalize:
                operator = _normalized_2hop_operator(adjacency, two_hop_weight=cfg.two_hop_weight)
                algo_name = "normalized 2-hop adjacency SVD"
            else:
                operator = aslinearoperator(adjacency.astype(float))
                algo_name = "adjacency SVD"
            left, _ = _svd(operator, d, args.seed, cfg.svd_iterations)
            rank = left.shape[1]
            points = np.zeros((n, d), dtype=np.float32)
            points[:, :rank] = left
            if cfg.normalize and cfg.row_normalize and rank > 0:
                points = _row_l2_norm(points).astype(np.float32)
            details = {"algorithm": algo_name, "singular_rank": rank,
                       "solver": "exact" if n <= 256 else "randomized block SVD", "power_iterations": cfg.svd_iterations,
                       "method_params": asdict(cfg)}
    else:
        raise ValueError(f"Unsupported classical parent method {parent!r}")
    points = np.asarray(points, dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f"{method} produced nonfinite coordinates. Check the graph and method parameters.")
    anchor = root if args.euclidean_root == "fixed" else None
    origin = points[anchor].copy() if anchor is not None else np.zeros(d, dtype=np.float32)
    with torch.random.fork_rng(devices=[]):
        model = create_embedding(n, d, "euclidean", args.curvature, anchor, args.euclidean_distance_scale)
    origin64 = origin.astype(np.float64)
    ds64 = float(model.distance_scale)
    had_nonzero = False
    has_scaled_nonzero = False
    max_abs_f32 = 0.0
    with torch.no_grad(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, n, 32768):
            block = slice(start, start + 32768)
            diff64 = points[block].astype(np.float64) - origin64
            if np.any(diff64 != 0.0):
                had_nonzero = True
            scaled = (diff64 / ds64).astype(np.float32)
            if not np.isfinite(scaled).all():
                raise ValueError("Coordinates exceed float32 range after applying euclidean_distance_scale")
            if np.any(scaled != 0.0):
                has_scaled_nonzero = True
                blk_max = float(np.max(np.abs(scaled)))
                if blk_max > max_abs_f32:
                    max_abs_f32 = blk_max
            model.coordinates()[block].copy_(torch.from_numpy(scaled))
    f32_tiny = float(np.finfo(np.float32).tiny)
    if had_nonzero and (not has_scaled_nonzero or max_abs_f32 < f32_tiny):
        raise ValueError("Coordinates underflowed to zero or subnormal range after applying euclidean_distance_scale")
    details.update(native_origin=origin.tolist(), numpy_version=np.__version__, scipy_version=scipy.__version__,
                   compute_device=str(args.device) if (parent == "order" and cfg.mode == "vendrov") or (parent == "autoencoder" and cfg.decoder == "cosine_infonce") else "cpu")
    return model.eval(), details
