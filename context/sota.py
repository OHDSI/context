from collections import deque
import math
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context.export import load_embedding
from context.model import create_embedding

SOTA_METHODS = ("transitive_sampled", "entailment_cones", "gumbel_boxes")
EULER_GAMMA = 0.5772156649015329


def validate_sota_settings(args):
    method = args.training_method
    if method == "transitive_sampled":
        if args.geometry not in ("hyperbolic", "euclidean", "both"):
            raise ValueError("transitive_sampled supports euclidean, hyperbolic or both geometries")
    elif method == "entailment_cones":
        if args.geometry != "hyperbolic":
            raise ValueError("entailment_cones requires --geometry hyperbolic")
        if args.embedding_dim < 2:
            raise ValueError("entailment_cones requires embedding_dim >= 2")
        if not (0.0 < args.cone_aperture < 0.9):
            raise ValueError("cone_aperture must lie in (0, 0.9)")
        if not math.isfinite(args.cone_margin) or args.cone_margin <= 0:
            raise ValueError("cone_margin must be finite and positive")
        if not math.isfinite(args.cone_distance_weight) or args.cone_distance_weight < 0:
            raise ValueError("cone_distance_weight must be finite and nonnegative")
    elif method == "gumbel_boxes":
        if args.geometry != "euclidean":
            raise ValueError("gumbel_boxes requires --geometry euclidean")
        if args.embedding_dim < 2 or args.embedding_dim % 2 != 0:
            raise ValueError("gumbel_boxes requires an even embedding_dim >= 2 (center + log_delta)")
        if not math.isfinite(args.box_beta) or args.box_beta <= 0:
            raise ValueError("box_beta must be finite and positive")
        if not math.isfinite(args.box_temp) or args.box_temp <= 0:
            raise ValueError("box_temp must be finite and positive")
    else:
        raise ValueError(f"Unknown SOTA training_method {method!r}")

    if min(args.epochs, args.batch_size, args.embedding_dim, args.negative_samples) < 1:
        raise ValueError("epochs, batch_size, embedding_dim and negative_samples must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if args.geometry in ("hyperbolic", "both") and (not math.isfinite(args.curvature) or args.curvature <= 0):
        raise ValueError("Poincaré curvature magnitude must be finite and positive")
    if args.transitive_samples_per_epoch is not None and args.transitive_samples_per_epoch < 0:
        raise ValueError("transitive_samples_per_epoch must be nonnegative")
    if args.learning_rate > 0.5:
        warnings.warn(
            f"{method} optimizes with Adam, where learning_rate={args.learning_rate:g} is unusually large "
            "(the default 6.144 is calibrated for Riemannian SGD). Prefer ~0.03 (transitive_sampled), "
            "~0.008 (entailment_cones), or ~0.02 (gumbel_boxes).",
            UserWarning,
            stacklevel=2,
        )


def _poincare_distance(u: torch.Tensor, v: torch.Tensor, c: float) -> torch.Tensor:
    sqrt_c = math.sqrt(c)
    chord = torch.sqrt(torch.sum((u - v) ** 2, dim=-1) + 1e-12)
    du = torch.clamp(1.0 - c * torch.sum(u * u, dim=-1), min=1e-6)
    dv = torch.clamp(1.0 - c * torch.sum(v * v, dim=-1), min=1e-6)
    return (2.0 / sqrt_c) * torch.asinh(sqrt_c * chord / torch.sqrt(du * dv))


def _project_ball_(weight: torch.Tensor, c: float, max_scaled_norm: float = 0.985, root_idx: int | None = None):
    with torch.no_grad():
        max_norm = max_scaled_norm / math.sqrt(c)
        norms = torch.linalg.vector_norm(weight, dim=-1, keepdim=True)
        scale = torch.where(norms > max_norm, max_norm / torch.clamp(norms, min=1e-12), torch.ones_like(norms))
        weight.mul_(scale)
        if root_idx is not None:
            weight[root_idx].zero_()


def cone_energy(parent: torch.Tensor, child: torch.Tensor, curvature: float = 0.05, aperture: float = 0.1) -> torch.Tensor:
    """Hyperbolic entailment cone energy E(parent, child) >= 0 (Ganea et al., ICML 2018).

    Returns zero when `child` lies strictly inside `parent`'s entailment cone.
    """
    c = float(curvature)
    if not math.isfinite(c) or c <= 0:
        raise ValueError("curvature must be finite and positive")
    if not math.isfinite(aperture) or not (0.0 < aperture < 1.0):
        raise ValueError("aperture must lie in (0, 1)")
    sqrt_c = math.sqrt(c)
    zp = parent * sqrt_c
    zc = child * sqrt_c
    eps = 1e-6
    zp_sq = torch.sum(zp * zp, dim=-1)
    zc_sq = torch.sum(zc * zc, dim=-1)
    zp_norm = torch.sqrt(torch.clamp(zp_sq, min=eps))
    psi = torch.asin(torch.clamp(aperture * (1.0 - zp_sq) / zp_norm, min=eps, max=1.0 - 1e-5))
    dot = torch.sum(zp * zc, dim=-1)
    diff_norm = torch.sqrt(torch.clamp(torch.sum((zp - zc) ** 2, dim=-1), min=eps))
    num = dot * (1.0 + zp_sq) - zp_sq * (1.0 + zc_sq)
    den = zp_norm * diff_norm * torch.sqrt(torch.clamp(1.0 + zp_sq * zc_sq - 2.0 * dot, min=eps))
    xi = torch.acos(torch.clamp(num / torch.clamp(den, min=eps), min=-1.0 + 1e-5, max=1.0 - 1e-5))
    return F.relu(xi - psi)


def _cone_inner_radius(aperture: float) -> float:
    """Exact inner boundary radius r = (-1 + sqrt(1 + 4 K^2)) / (2 K) + eps where sin(psi) < 1."""
    return (math.sqrt(1.0 + 4.0 * aperture * aperture) - 1.0) / (2.0 * aperture) + 0.005


def _project_cones_(weight: torch.Tensor, c: float, r_min: float, r_max: float = 0.985, root_idx: int | None = None):
    with torch.no_grad():
        s = math.sqrt(c)
        min_n, max_n = r_min / s, r_max / s
        norms = torch.linalg.vector_norm(weight, dim=-1, keepdim=True)
        safe = torch.clamp(norms, min=1e-8)
        scale = torch.where(norms > max_n, max_n / safe, torch.where(norms < min_n, min_n / safe, torch.ones_like(norms)))
        weight.mul_(scale)
        if root_idx is not None:
            v = weight[root_idx]
            vn = torch.linalg.vector_norm(v)
            fallback = torch.zeros_like(v)
            fallback[0] = min_n
            scaled_root = v * (min_n / torch.clamp(vn, min=1e-8))
            weight[root_idx].copy_(torch.where(vn < 1e-8, fallback, scaled_root))


def split_box_coordinates(embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode exported `(..., 2*D)` `[center, log_delta]` Gumbel box tensor into `(box_min, box_max)`."""
    if embeddings.shape[-1] < 2 or embeddings.shape[-1] % 2 != 0:
        raise ValueError("Gumbel box embeddings must have an even trailing dimension")
    half = embeddings.shape[-1] // 2
    center = embeddings[..., :half]
    delta = torch.exp(embeddings[..., half:])
    return center - delta, center + delta


def box_intersection(
    min_a: torch.Tensor, max_a: torch.Tensor, min_b: torch.Tensor, max_b: torch.Tensor, beta: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth Gumbel box intersection `(min_int, max_int)` for multi-parent queries."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    min_int = beta * torch.logaddexp(min_a / beta, min_b / beta)
    max_int = -beta * torch.logaddexp(-max_a / beta, -max_b / beta)
    return min_int, max_int


def box_log_probability(
    parent_min: torch.Tensor,
    parent_max: torch.Tensor,
    child_min: torch.Tensor,
    child_max: torch.Tensor,
    beta: float = 0.05,
    temp: float = 0.25,
) -> torch.Tensor:
    """Smooth Gumbel log P(parent | child) = log Vol(Box(p) cap Box(c)) - log Vol(Box(c)) <= 0."""
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError("temp must be finite and positive")
    min_int, max_int = box_intersection(parent_min, parent_max, child_min, child_max, beta=beta)

    def _log_vol(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        side = F.softplus((hi - lo - 2.0 * EULER_GAMMA * beta) / temp) * temp
        return torch.sum(torch.log(torch.clamp(side, min=1e-7)), dim=-1)

    return torch.clamp(_log_vol(min_int, max_int) - _log_vol(child_min, child_max), max=-1e-7)


def transitive_closure_pairs(dataset):
    """Build exact DAG transitive closure, multi-hop split, blocked negative index, and min-depth."""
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

    anc_sets = [set() for _ in range(n)]
    for u in topo:
        acc = set()
        for p in parents[u]:
            acc.add(p)
            acc.update(anc_sets[p])
        anc_sets[u] = acc

    tc_anc, tc_desc = [], []
    for desc in range(n):
        for anc in anc_sets[desc]:
            tc_anc.append(anc)
            tc_desc.append(desc)

    direct_p = edges[:, 0] if len(edges) else np.empty(0, dtype=np.int64)
    direct_c = edges[:, 1] if len(edges) else np.empty(0, dtype=np.int64)
    tc_anc_arr = np.asarray(tc_anc, dtype=np.int64)
    tc_desc_arr = np.asarray(tc_desc, dtype=np.int64)

    keys_fwd = tc_anc_arr * n + tc_desc_arr
    direct_keys = np.sort(direct_p * n + direct_c)
    is_direct = np.isin(keys_fwd, direct_keys, assume_unique=True) if len(keys_fwd) else np.empty(0, dtype=bool)

    keys_rev = tc_desc_arr * n + tc_anc_arr
    self_keys = np.arange(n, dtype=np.int64) * (n + 1)
    blocked_sorted = np.unique(np.concatenate([keys_fwd, keys_rev, self_keys]))

    # Count blocked nodes per source so degenerate complete-star sources don't stall negative sampling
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
        "mh_anc": tc_anc_arr[~is_direct],
        "mh_desc": tc_desc_arr[~is_direct],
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
        # Exact complement fallback for small/dense graphs guarantees zero ancestor/descendant leakage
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


def _run_transitive_sampled(dag, *, geometry, dim, curvature, root, euclidean_root, distance_scale, epochs, lr, batch_size, n_neg, tc_cap, device, seed):
    n = dag["n"]
    anchor = None if (geometry == "euclidean" and euclidean_root == "trainable") else root
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        emb = nn.Embedding(n, dim).to(device)
        with torch.no_grad():
            emb.weight.uniform_(-1e-3, 1e-3)
            if anchor is not None:
                emb.weight[anchor].zero_()

    direct_p, direct_c = dag["direct_p"], dag["direct_c"]
    mh_p, mh_c = dag["mh_anc"], dag["mh_desc"]
    blocked = dag["blocked_sorted"]
    has_neg = dag["has_neg"]

    # Keep only pairs whose source has at least one eligible non-ancestor/non-descendant negative
    dp_m = has_neg[direct_p]
    dc_m = has_neg[direct_c]
    mhp_m = has_neg[mh_p] if len(mh_p) else np.empty(0, dtype=bool)
    mhc_m = has_neg[mh_c] if len(mh_c) else np.empty(0, dtype=bool)
    f_dp, f_dc = direct_p[dp_m], direct_c[dp_m]
    r_dp, r_dc = direct_c[dc_m], direct_p[dc_m]
    f_mhp, f_mhc = mh_p[mhp_m], mh_c[mhp_m]
    r_mhp, r_mhc = mh_c[mhc_m], mh_p[mhc_m]

    if len(f_dp) + len(r_dp) + len(f_mhp) + len(r_mhp) == 0:
        return emb.weight.detach().cpu().numpy().astype(np.float32), []

    opt = torch.optim.Adam(emb.parameters(), lr=lr)
    warmup = min(10, epochs // 5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup), eta_min=lr * 0.05)
    losses = []

    for ep in range(1, epochs + 1):
        parts_s = [f_dp, r_dp]
        parts_t = [f_dc, r_dc]
        if len(f_mhp):
            if tc_cap is not None and len(f_mhp) > tc_cap:
                idx = rng.integers(0, len(f_mhp), size=tc_cap)
                parts_s.append(f_mhp[idx])
                parts_t.append(f_mhc[idx])
            else:
                parts_s.append(f_mhp)
                parts_t.append(f_mhc)
        if len(r_mhp):
            if tc_cap is not None and len(r_mhp) > tc_cap:
                idx = rng.integers(0, len(r_mhp), size=tc_cap)
                parts_s.append(r_mhp[idx])
                parts_t.append(r_mhc[idx])
            else:
                parts_s.append(r_mhp)
                parts_t.append(r_mhc)

        src = np.concatenate(parts_s)
        pos = np.concatenate(parts_t)
        perm = rng.permutation(len(src))
        src, pos = src[perm], pos[perm]

        if warmup and ep <= warmup:
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.1 * (ep / warmup)
        elif warmup and ep == warmup + 1:
            for pg in opt.param_groups:
                pg["lr"] = lr

        total_loss = torch.zeros((), device=device)
        for start in range(0, len(src), batch_size):
            end = min(start + batch_size, len(src))
            s_np, p_np = src[start:end], pos[start:end]
            neg_np = _sample_masked_negatives(s_np, n, n_neg, blocked, rng)
            s_t = torch.from_numpy(s_np).to(device)
            p_t = torch.from_numpy(p_np).to(device)
            neg_t = torch.from_numpy(neg_np).to(device)

            u, vp, vn = emb(s_t), emb(p_t), emb(neg_t)
            if geometry == "hyperbolic":
                d_pos = _poincare_distance(u, vp, curvature)
                d_neg = _poincare_distance(u.unsqueeze(1), vn, curvature)
            else:
                d_pos = torch.linalg.vector_norm(u - vp, dim=-1)
                d_neg = torch.linalg.vector_norm(u.unsqueeze(1) - vn, dim=-1)
                if distance_scale != 1.0:
                    d_pos = d_pos * distance_scale
                    d_neg = d_neg * distance_scale
            logits = torch.cat([-d_pos.unsqueeze(1), -d_neg], dim=1)
            loss = (torch.logsumexp(logits, dim=1) - logits[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if geometry == "hyperbolic":
                _project_ball_(emb.weight, curvature, max_scaled_norm=0.985, root_idx=anchor)
            elif anchor is not None:
                with torch.no_grad():
                    emb.weight[anchor].zero_()
            total_loss += loss.detach() * len(s_np)

        if ep > warmup:
            sched.step()
        avg_loss = float(total_loss.item()) / len(src)
        if not math.isfinite(avg_loss):
            raise FloatingPointError("Non-finite transitive_sampled embedding loss")
        losses.append(avg_loss)

    return emb.weight.detach().cpu().numpy().astype(np.float32), losses


def _run_entailment_cones(dag, dataset, args, root, device):
    n, d = dag["n"], args.embedding_dim
    c, K, margin = float(args.curvature), float(args.cone_aperture), float(args.cone_margin)
    r_min = _cone_inner_radius(K)
    rng = np.random.default_rng(args.seed)

    if args.init_embedding:
        init_payload = load_embedding(Path(args.init_embedding), geometry="hyperbolic")
        init_ids = init_payload["concept_ids"]
        init_ids = init_ids.tolist() if isinstance(init_ids, torch.Tensor) else list(init_ids)
        if init_ids != list(dataset.concept_ids):
            raise ValueError("init_embedding concept_ids must match the training graph")
        init_w = init_payload["embeddings"].float().clone()
        if init_w.shape != (n, d):
            raise ValueError("init_embedding dimensions must match embedding_dim")
    elif len(dag["direct_p"]) > 0:
        warm_epochs = max(5, min(20, args.epochs // 2))
        tc_cap = 500_000 if args.transitive_samples_per_epoch is None else args.transitive_samples_per_epoch
        init_np, _ = _run_transitive_sampled(
            dag, geometry="hyperbolic", dim=d, curvature=c, root=root, euclidean_root="fixed",
            distance_scale=1.0, epochs=warm_epochs, lr=max(args.learning_rate, 0.01), batch_size=args.batch_size,
            n_neg=args.negative_samples, tc_cap=tc_cap, device=device, seed=args.seed,
        )
        init_w = torch.from_numpy(init_np).float()
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            init_w = torch.randn(n, d)

    with torch.no_grad():
        norms = torch.linalg.vector_norm(init_w, dim=-1, keepdim=True)
        max_cur = float(norms.max().item()) if n else 0.0
        target_max = 0.85 / math.sqrt(c)
        if max_cur > 1e-6:
            init_w.mul_(target_max / max_cur)
        tiny = torch.linalg.vector_norm(init_w, dim=-1) < (r_min / math.sqrt(c))
        if torch.any(tiny):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(args.seed + 1)
                noise = torch.randn(int(tiny.sum()), d)
            noise = noise / torch.clamp(torch.linalg.vector_norm(noise, dim=-1, keepdim=True), min=1e-6)
            init_w[tiny] = noise * ((r_min + 0.01) / math.sqrt(c))

    emb = nn.Embedding(n, d).to(device)
    with torch.no_grad():
        emb.weight.copy_(init_w.to(device))
    # Only pin root to inner cone boundary if it is a top-level DAG root (in-degree 0)
    cone_root = root if (root is not None and dag["min_depth"][root] == 0) else None
    _project_cones_(emb.weight, c, r_min=r_min, r_max=0.985, root_idx=cone_root)

    direct_p, direct_c = dag["direct_p"], dag["direct_c"]
    mh_p, mh_c = dag["mh_anc"], dag["mh_desc"]
    blocked = dag["blocked_sorted"]
    has_neg = dag["has_neg"]
    tc_cap = 400_000 if args.transitive_samples_per_epoch is None else args.transitive_samples_per_epoch

    if len(direct_p) == 0:
        return emb.weight.detach().cpu().numpy().astype(np.float32), []

    opt = torch.optim.Adam(emb.parameters(), lr=args.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.learning_rate * 0.05)
    losses = []

    for _ in range(1, args.epochs + 1):
        if len(mh_p):
            if tc_cap is not None and len(mh_p) > tc_cap:
                idx = rng.integers(0, len(mh_p), size=tc_cap)
                anc = np.concatenate([direct_p, mh_p[idx]])
                desc = np.concatenate([direct_c, mh_c[idx]])
            else:
                anc = np.concatenate([direct_p, mh_p])
                desc = np.concatenate([direct_c, mh_c])
        else:
            anc, desc = direct_p.copy(), direct_c.copy()
        perm = rng.permutation(len(anc))
        anc, desc = anc[perm], desc[perm]

        total_loss = torch.zeros((), device=device)
        for start in range(0, len(anc), args.batch_size):
            end = min(start + args.batch_size, len(anc))
            p_np, c_np = anc[start:end], desc[start:end]
            p_t = torch.from_numpy(p_np).to(device)
            c_t = torch.from_numpy(c_np).to(device)
            xp, xc = emb(p_t), emb(c_t)

            e_pos = cone_energy(xp, xc, c, K)
            e_rev = cone_energy(xc, xp, c, K)
            loss = e_pos.mean() + 0.5 * F.relu(margin - e_rev).mean()

            valid_mask = has_neg[p_np]
            if np.any(valid_mask):
                vp_np = p_np[valid_mask]
                neg_np = _sample_masked_negatives(vp_np, n, args.negative_samples, blocked, rng)
                xp_v = emb(torch.from_numpy(vp_np).to(device))
                xc_v = emb(torch.from_numpy(c_np[valid_mask]).to(device))
                xn_v = emb(torch.from_numpy(neg_np).to(device))
                e_neg = cone_energy(xp_v.unsqueeze(1).expand_as(xn_v), xn_v, c, K)
                loss = loss + F.relu(margin - e_neg).mean()
                if args.cone_distance_weight > 0:
                    d_pos = _poincare_distance(xp_v, xc_v, c)
                    d_neg = _poincare_distance(xp_v.unsqueeze(1), xn_v, c)
                    logits = torch.cat([-d_pos.unsqueeze(1), -d_neg], dim=1)
                    dist_loss = (torch.logsumexp(logits, dim=1) - logits[:, 0]).mean()
                    loss = loss + float(args.cone_distance_weight) * dist_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            _project_cones_(emb.weight, c, r_min=r_min, r_max=0.985, root_idx=cone_root)
            total_loss += loss.detach() * len(p_np)
        sched.step()
        avg_loss = float(total_loss.item()) / len(anc)
        if not math.isfinite(avg_loss):
            raise FloatingPointError("Non-finite entailment_cones loss")
        losses.append(avg_loss)

    return emb.weight.detach().cpu().numpy().astype(np.float32), losses


def _run_gumbel_boxes(dag, args, root, device):
    n = dag["n"]
    box_dim = args.embedding_dim // 2
    beta, temp = float(args.box_beta), float(args.box_temp)
    rng = np.random.default_rng(args.seed)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        centers = nn.Embedding(n, box_dim).to(device)
        log_delta = nn.Embedding(n, box_dim).to(device)
        with torch.no_grad():
            if len(dag["direct_p"]) == 0:
                centers.weight.zero_()
                log_delta.weight.fill_(math.log(math.expm1(1.0)))
            else:
                centers.weight.uniform_(-0.2, 0.2)
                if root is not None:
                    centers.weight[root].zero_()
                depth_norm = torch.from_numpy(dag["min_depth"].astype(np.float32)).to(device).unsqueeze(1)
                max_depth = float(max(1, int(dag["min_depth"].max())))
                init_delta = 1.2 - 0.95 * (depth_norm / max_depth)
                log_delta.weight.copy_(torch.log(torch.expm1(init_delta)).expand(n, box_dim))

    direct_p, direct_c = dag["direct_p"], dag["direct_c"]
    mh_p, mh_c = dag["mh_anc"], dag["mh_desc"]
    blocked = dag["blocked_sorted"]
    has_neg = dag["has_neg"]
    tc_cap = 450_000 if args.transitive_samples_per_epoch is None else args.transitive_samples_per_epoch

    if len(direct_p) == 0:
        mu_np = centers.weight.detach().cpu().numpy().astype(np.float32)
        delta_np = (F.softplus(log_delta.weight.detach().cpu()) + 1e-4).numpy().astype(np.float32)
        return np.concatenate([mu_np, np.log(delta_np)], axis=1).astype(np.float32), []

    opt = torch.optim.Adam([centers.weight, log_delta.weight], lr=args.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.learning_rate * 0.05)
    losses = []

    def _box(idx_t: torch.Tensor):
        mu = centers(idx_t)
        delta = F.softplus(log_delta(idx_t)) + 1e-4
        return mu - delta, mu + delta

    for _ in range(1, args.epochs + 1):
        if len(mh_p):
            if tc_cap is not None and len(mh_p) > tc_cap:
                idx = rng.integers(0, len(mh_p), size=tc_cap)
                anc = np.concatenate([direct_p, mh_p[idx]])
                desc = np.concatenate([direct_c, mh_c[idx]])
            else:
                anc = np.concatenate([direct_p, mh_p])
                desc = np.concatenate([direct_c, mh_c])
        else:
            anc, desc = direct_p.copy(), direct_c.copy()
        perm = rng.permutation(len(anc))
        anc, desc = anc[perm], desc[perm]

        total_loss = torch.zeros((), device=device)
        for start in range(0, len(anc), args.batch_size):
            end = min(start + args.batch_size, len(anc))
            p_np, c_np = anc[start:end], desc[start:end]
            p_t = torch.from_numpy(p_np).to(device)
            c_t = torch.from_numpy(c_np).to(device)
            lo_p, hi_p = _box(p_t)
            lo_c, hi_c = _box(c_t)

            lp_pos = box_log_probability(lo_p, hi_p, lo_c, hi_c, beta, temp)
            lp_rev = box_log_probability(lo_c, hi_c, lo_p, hi_p, beta, temp)
            loss_pos = -lp_pos.mean()
            loss_rev = -torch.log(torch.clamp(-torch.expm1(lp_rev), min=1e-7)).mean()
            reg = 1e-4 * (centers.weight[p_t].pow(2).mean() + centers.weight[c_t].pow(2).mean())
            loss = loss_pos + 0.5 * loss_rev + reg

            valid_mask = has_neg[p_np]
            if np.any(valid_mask):
                vp_np = p_np[valid_mask]
                neg_np = _sample_masked_negatives(vp_np, n, args.negative_samples, blocked, rng)
                lo_pv, hi_pv = _box(torch.from_numpy(vp_np).to(device))
                lo_nv, hi_nv = _box(torch.from_numpy(neg_np).to(device))
                lp_neg = box_log_probability(
                    lo_pv.unsqueeze(1).expand_as(lo_nv),
                    hi_pv.unsqueeze(1).expand_as(hi_nv),
                    lo_nv,
                    hi_nv,
                    beta,
                    temp,
                )
                loss = loss - torch.log(torch.clamp(-torch.expm1(lp_neg), min=1e-7)).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.detach() * len(p_np)
        sched.step()
        avg_loss = float(total_loss.item()) / len(anc)
        if not math.isfinite(avg_loss):
            raise FloatingPointError("Non-finite gumbel_boxes loss")
        losses.append(avg_loss)

    mu_np = centers.weight.detach().cpu().numpy().astype(np.float32)
    delta_np = (F.softplus(log_delta.weight.detach().cpu()) + 1e-4).numpy().astype(np.float32)
    return np.concatenate([mu_np, np.log(delta_np)], axis=1).astype(np.float32), losses


def fit_sota(dataset, args, root, stage, *, closure=None):
    """Fit one of the SOTA taxonomy methods (`transitive_sampled`, `entailment_cones`, `gumbel_boxes`)."""
    del stage
    if dataset.num_nodes == 0:
        raise ValueError("A nonempty graph is required")
    dag = transitive_closure_pairs(dataset) if closure is None else closure
    device = torch.device(args.device)
    method = args.training_method
    n, d = dataset.num_nodes, args.embedding_dim

    if method == "transitive_sampled":
        tc_cap = 500_000 if args.transitive_samples_per_epoch is None else args.transitive_samples_per_epoch
        points, losses = _run_transitive_sampled(
            dag, geometry=args.geometry, dim=d, curvature=float(args.curvature), root=root,
            euclidean_root=args.euclidean_root, distance_scale=float(args.euclidean_distance_scale),
            epochs=args.epochs, lr=args.learning_rate,
            batch_size=args.batch_size, n_neg=args.negative_samples, tc_cap=tc_cap,
            device=device, seed=args.seed,
        )
        if not np.isfinite(points).all():
            raise FloatingPointError("transitive_sampled produced nonfinite coordinates")
        anchor = None if (args.geometry == "euclidean" and args.euclidean_root == "trainable") else root
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(n, d, args.geometry, args.curvature, anchor, args.euclidean_distance_scale)
        with torch.no_grad():
            model.coordinates().copy_(torch.from_numpy(points))
        details = {
            "algorithm": "Transitive-closure ancestor-masked sampled embedding (Nickel & Kiela 2017)",
            "transitive_closure_pairs": int(len(dag["tc_anc"])),
            "ancestor_masked_negatives": True,
            "epochs": args.epochs,
            "final_loss": round(float(losses[-1]), 6) if losses else None,
            "compute_device": str(device),
        }
        return model.eval(), details

    if method == "entailment_cones":
        points, losses = _run_entailment_cones(dag, dataset, args, root, device)
        if not np.isfinite(points).all():
            raise FloatingPointError("entailment_cones produced nonfinite coordinates")
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(n, d, "hyperbolic", args.curvature, None, args.euclidean_distance_scale)
        with torch.no_grad():
            model.coordinates().copy_(torch.from_numpy(points))
        details = {
            "algorithm": "Hyperbolic Entailment Cones (Ganea et al., ICML 2018)",
            "representation_format": "hyperbolic_entailment_cone",
            "cone_aperture": float(args.cone_aperture),
            "cone_margin": float(args.cone_margin),
            "cone_distance_weight": float(args.cone_distance_weight),
            "transitive_closure_pairs": int(len(dag["tc_anc"])),
            "epochs": args.epochs,
            "final_loss": round(float(losses[-1]), 6) if losses else None,
            "compute_device": str(device),
        }
        return model.eval(), details

    points, losses = _run_gumbel_boxes(dag, args, root, device)
    if not np.isfinite(points).all():
        raise FloatingPointError("gumbel_boxes produced nonfinite coordinates")
    with torch.random.fork_rng(devices=[]):
        model = create_embedding(n, d, "euclidean", args.curvature, None, args.euclidean_distance_scale)
    with torch.no_grad():
        model.coordinates().copy_(torch.from_numpy(points))
    details = {
        "algorithm": "Smooth Gumbel Box Embeddings (Dasgupta et al., NeurIPS 2020)",
        "representation_format": "gumbel_box_center_log_delta",
        "box_dim": d // 2,
        "box_beta": float(args.box_beta),
        "box_temp": float(args.box_temp),
        "transitive_closure_pairs": int(len(dag["tc_anc"])),
        "epochs": args.epochs,
        "final_loss": round(float(losses[-1]), 6) if losses else None,
        "compute_device": str(device),
    }
    return model.eval(), details
