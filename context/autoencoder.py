from dataclasses import asdict
import math

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from context.export import atomic_save
from context.loss import safe_infonce_loss
from context.methods import resolve_method_config
from context.model import _is_bool, safe_clamp_min, scoped_torch_seed


def _safe_l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """MPSGraph-safe L2 normalization avoiding PyTorch 2.5 F.normalize clamp_min(1e-12) cache collisions."""
    return x / safe_clamp_min(torch.linalg.vector_norm(x, dim=-1, keepdim=True), 1e-12)


def normalized_graph(adjacency):
    loops = adjacency.astype(np.float32) + sparse.eye(adjacency.shape[0], format="csr", dtype=np.float32)
    degree = np.asarray(loops.sum(axis=1)).ravel()
    inv = sparse.diags(1 / np.sqrt(degree))
    normalized = (inv @ loops @ inv).tocoo()
    indices = torch.from_numpy(np.stack((normalized.row, normalized.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(normalized.data), normalized.shape).coalesce()


class GraphAutoencoder(torch.nn.Module):
    def __init__(self, n, hidden, dimensions):
        super().__init__()
        self.node_weights = torch.nn.Parameter(torch.empty(n, hidden))
        self.projection = torch.nn.Parameter(torch.empty(hidden, dimensions))
        torch.nn.init.normal_(self.node_weights, std=1 / math.sqrt(hidden))
        torch.nn.init.xavier_uniform_(self.projection)

    def forward(self, graph):
        hidden = F.relu(torch.sparse.mm(graph, self.node_weights))
        return torch.sparse.mm(graph, hidden @ self.projection)


class ReconstructionPairs:
    def __init__(self, adjacency):
        self.n = adjacency.shape[0]
        upper = sparse.triu(adjacency, k=1, format="coo")
        self.positives = np.column_stack((upper.row, upper.col)).astype(np.int64)
        rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(adjacency.indptr))
        blocked = np.union1d(rows * self.n + adjacency.indices, np.arange(self.n, dtype=np.int64) * (self.n + 1))
        self.thresholds = blocked - np.arange(len(blocked))
        self.available = self.n ** 2 - len(blocked)

    def draw(self, rng, budget, negatives):
        positives = self.positives
        if budget < len(positives):
            positives = positives[rng.choice(len(positives), budget, replace=False)]
        if not self.available:
            return positives, np.empty((0, 2), dtype=np.int64)
        ranks = rng.integers(self.available, size=len(positives) * negatives)
        keys = ranks + np.searchsorted(self.thresholds, ranks, side="right")
        return positives, np.column_stack(divmod(keys, self.n))


def _parse_device(raw_device) -> torch.device:
    if isinstance(raw_device, torch.device):
        device = raw_device
    elif isinstance(raw_device, str) and raw_device:
        try:
            device = torch.device(raw_device)
        except (RuntimeError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid device {raw_device!r}: {error}") from error
    else:
        raise ValueError(f"Invalid device {raw_device!r}")
    if device.type == "meta":
        raise ValueError("device='meta' is not supported for graph autoencoder")
    return device


def _appnp_cosine_infonce(adjacency, dataset, args, cfg, seed_i: int, dim_i: int):
    """Repaired GAE: APPNP residual propagation + Cosine InfoNCE (supports CPU/MPS/CUDA)."""
    device = _parse_device(args.device)
    n, d = dataset.num_nodes, dim_i
    deg = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float32)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    a_norm = (sparse.diags(d_is) @ adjacency @ sparse.diags(d_is)).tocoo()
    src_g = torch.from_numpy(a_norm.row.astype(np.int64)).to(device)
    dst_g = torch.from_numpy(a_norm.col.astype(np.int64)).to(device)
    val_g = torch.from_numpy(a_norm.data.astype(np.float32)).to(device)

    edges = dataset.edges_list.cpu().numpy()
    e_src = torch.from_numpy(np.concatenate([edges[:, 0], edges[:, 1]]).astype(np.int64)).to(device)
    e_dst = torch.from_numpy(np.concatenate([edges[:, 1], edges[:, 0]]).astype(np.int64)).to(device)

    def propagate(x):
        h = x
        for _ in range(cfg.appnp_steps):
            agg = torch.zeros_like(h)
            agg.index_add_(0, src_g, h[dst_g] * val_g.unsqueeze(1))
            h = (1.0 - cfg.appnp_alpha) * agg + cfg.appnp_alpha * x
        return h

    with scoped_torch_seed(seed_i, device):
        base = nn.Parameter(torch.randn(n, d, device=device) * 0.1)
        lin1 = nn.Linear(d, d).to(device)
        opt = torch.optim.Adam([base] + list(lin1.parameters()), lr=cfg.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.1)
        if _is_bool(args.batch_size) or isinstance(args.batch_size, (np.timedelta64, np.datetime64)) or not isinstance(args.batch_size, (int, np.integer)) or int(args.batch_size) < 1:
            raise ValueError("autoencoder (decoder=cosine_infonce) requires a positive batch_size")
        bs = min(max(64, int(args.batch_size)), len(e_src))
        n_neg = max(4, cfg.negatives)

        for _ in range(cfg.epochs):
            perm = torch.randperm(len(e_src), device=device)
            n_steps = min(40, (len(e_src) + bs - 1) // bs)
            for step in range(n_steps):
                idx = perm[step * bs:(step + 1) * bs]
                u, v = e_src[idx], e_dst[idx]
                negs = torch.randint(0, n, (len(u), n_neg), device=device)
                bad_neg = (negs == v.unsqueeze(1)) | (negs == u.unsqueeze(1))
                h0 = base + 0.3 * F.gelu(lin1(base))
                z = _safe_l2_normalize(propagate(h0))
                sim_pos = (z[u] * z[v]).sum(dim=-1, keepdim=True)
                sim_neg = (z[u].unsqueeze(1) * z[negs]).sum(dim=-1)
                loss = safe_infonce_loss(torch.cat([sim_pos, sim_neg], dim=1), float(cfg.temperature), bad_neg=bad_neg)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite APPNP graph autoencoder loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([base] + list(lin1.parameters()), 2.0)
                opt.step()
                if not all(torch.isfinite(p).all() for p in [base] + list(lin1.parameters())):
                    raise ValueError("Nonfinite APPNP graph autoencoder parameters after optimizer step")
            sched.step()

    with torch.no_grad():
        h0 = base + 0.3 * F.gelu(lin1(base))
        values = _safe_l2_normalize(propagate(h0)).cpu().numpy().astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite APPNP graph autoencoder embeddings")
    details = {
        "algorithm": "APPNP residual graph autoencoder",
        "decoder": "cosine_infonce",
        "direction": "undirected",
        "appnp_alpha": cfg.appnp_alpha,
        "appnp_steps": cfg.appnp_steps,
        "temperature": cfg.temperature,
        "negatives_per_positive": n_neg,
        "learning_rate": cfg.lr,
        "epochs_completed": cfg.epochs,
        "method_params": asdict(cfg),
    }
    return values, details


def autoencoder_coordinates(dataset, args, stage):
    from pathlib import Path
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError(f"Autoencoder recovery stage is not a regular directory: {stage}")
    _parse_device(args.device)
    if _is_bool(args.seed) or isinstance(args.seed, (np.timedelta64, np.datetime64)) or not isinstance(args.seed, (int, np.integer)) or not (0 <= int(args.seed) < (1 << 63)):
        raise ValueError(f"seed must be a non-negative 64-bit integer, got {args.seed!r}")
    if _is_bool(args.checkpoint_interval) or isinstance(args.checkpoint_interval, (np.timedelta64, np.datetime64)) or not isinstance(args.checkpoint_interval, (int, np.integer)) or not (1 <= int(args.checkpoint_interval) < (1 << 63)):
        raise ValueError(f"checkpoint_interval must be a positive integer, got {args.checkpoint_interval!r}")
    if _is_bool(args.embedding_dim) or isinstance(args.embedding_dim, (np.timedelta64, np.datetime64)) or not isinstance(args.embedding_dim, (int, np.integer)) or int(args.embedding_dim) < 1:
        raise ValueError(f"embedding_dim must be a positive integer, got {args.embedding_dim!r}")
    seed_i = int(args.seed)
    ckpt_interval_i = int(args.checkpoint_interval)
    dim_i = int(args.embedding_dim)
    cfg = resolve_method_config(args, method="autoencoder")
    adjacency = dataset.adjacency(False)
    if not dataset.num_edges:
        return np.zeros((dataset.num_nodes, dim_i), dtype=np.float32), {
            "algorithm": "graph autoencoder", "decoder": cfg.decoder, "epochs_completed": 0, "method_params": asdict(cfg)
        }
    if cfg.decoder == "cosine_infonce":
        return _appnp_cosine_infonce(adjacency, dataset, args, cfg, seed_i, dim_i)

    pairs = ReconstructionPairs(adjacency)
    details = {"algorithm": "two-layer featureless GCN graph autoencoder", "decoder": "inner product",
               "direction": "undirected", "hidden_width": cfg.hidden, "positive_pairs": len(pairs.positives),
               "available_ordered_nonedges": pairs.available, "positive_budget_per_epoch": cfg.edge_budget,
               "negatives_per_positive": cfg.negatives, "learning_rate": cfg.lr, "epochs_completed": 0,
               "method_params": asdict(cfg)}
    if not len(pairs.positives):
        return np.zeros((dataset.num_nodes, dim_i), dtype=np.float32), details
    graph = normalized_graph(adjacency)
    rng = np.random.default_rng(seed_i)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed_i)
        model = GraphAutoencoder(dataset.num_nodes, cfg.hidden, dim_i)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    checkpoint = stage / "progress.pt"
    ident_path = stage / "identity"
    if ident_path.exists() or ident_path.is_symlink():
        if ident_path.is_symlink() or not ident_path.is_file():
            raise ValueError(f"Autoencoder recovery identity is not a regular file: {ident_path}")
        try:
            stage_identity = ident_path.read_text()
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"Unreadable autoencoder recovery identity {ident_path}: {error}") from error
    else:
        stage_identity = None
    completed = 0
    if checkpoint.exists() or checkpoint.is_symlink():
        if checkpoint.is_symlink() or not checkpoint.is_file():
            raise ValueError(f"Autoencoder recovery checkpoint is not a regular file: {checkpoint}")
        try:
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        except Exception as error:
            raise ValueError(f"Corrupt autoencoder recovery checkpoint: {checkpoint}") from error
        if not isinstance(saved, dict) or any(k not in saved for k in ("epoch", "model", "optimizer", "rng")):
            raise ValueError(f"Malformed autoencoder recovery checkpoint: {checkpoint}")
        if stage_identity is not None and saved.get("identity") != stage_identity:
            raise ValueError("Recovery checkpoint belongs to another run")
        ep_val = saved["epoch"]
        if type(ep_val) is not int or not (0 <= ep_val <= cfg.epochs):
            raise ValueError(f"Malformed autoencoder recovery checkpoint: {checkpoint}")
        if not isinstance(saved["model"], dict) or not isinstance(saved["optimizer"], dict):
            raise ValueError(f"Malformed autoencoder recovery checkpoint: {checkpoint}")
        for v_m in saved["model"].values():
            if not isinstance(v_m, torch.Tensor) or v_m.layout != torch.strided or v_m.is_complex() or v_m.dtype == torch.bool or not torch.isfinite(v_m).all():
                raise ValueError(f"Invalid model tensor in autoencoder checkpoint: {checkpoint}")
        try:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["rng"]
            from context.recovery import _validate_loaded_optimizer
            _validate_loaded_optimizer(optimizer, has_rad=False, label=f"autoencoder checkpoint: {checkpoint}")
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Corrupt autoencoder recovery checkpoint: {checkpoint}") from error
        if not all(torch.isfinite(p).all() for p in list(model.parameters()) + list(model.buffers())):
            raise ValueError(f"Non-finite model parameters in autoencoder checkpoint: {checkpoint}")
        completed = ep_val
    for epoch in range(completed + 1, cfg.epochs + 1):
        positives, negatives = pairs.draw(rng, cfg.edge_budget, cfg.negatives)
        optimizer.zero_grad(set_to_none=True)
        points = model(graph)
        def logits(edges):
            ids = torch.from_numpy(edges)
            return (points[ids[:, 0]] * points[ids[:, 1]]).sum(dim=1)
        loss = F.softplus(-logits(positives)).mean()
        if len(negatives):
            loss = .5 * (loss + F.softplus(logits(negatives)).mean())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite graph reconstruction loss")
        loss.backward()
        optimizer.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite graph autoencoder parameters after optimizer step")
        if epoch == 1 or epoch == cfg.epochs or epoch % ckpt_interval_i == 0:
            with torch.no_grad():
                if not torch.isfinite(model(graph)).all():
                    raise ValueError("Nonfinite graph autoencoder embeddings after optimizer step")
            atomic_save({"identity": stage_identity, "epoch": epoch, "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state}, checkpoint)
    with torch.no_grad():
        values = model(graph).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite graph autoencoder embeddings")
    details["epochs_completed"] = cfg.epochs
    return values, details
