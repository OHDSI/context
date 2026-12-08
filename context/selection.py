from dataclasses import dataclass

import numpy as np
import torch

from context.retrieval import edge_index, query_rows, rank_neighbors


@dataclass
class GraphPartition:
    training: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    validation_targets: object
    test_targets: object
    validation_known: object
    test_known: object
    validation_queries: np.ndarray
    test_queries: np.ndarray
    direction: str

    def score(self, model, split):
        if split == "validation":
            targets, known, queries = self.validation_targets, self.validation_known, self.validation_queries
        elif split == "test":
            targets, known, queries = self.test_targets, self.test_known, self.test_queries
        else:
            raise ValueError("Expected validation or test edges")
        curvature = model.curvature.item() if model.curvature is not None else None
        block_spec = None
        if model.geometry == "product":
            block_spec = (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
        pts_t = model.coordinates().detach().cpu()
        if pts_t.dtype == torch.bfloat16:
            pts_t = pts_t.float()
        pts = pts_t.numpy()
        if getattr(model, "has_radius_column", False):
            pts = pts[:, :-1]
        return rank_neighbors(
            pts, targets, queries, curvature, known,
            geometry=model.geometry, block_spec=block_spec,
        )


def split_edges(dataset, args):
    raw_vf = args.validation_fraction
    if (
        isinstance(raw_vf, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not isinstance(raw_vf, (int, float, np.integer, np.floating))
    ):
        raise ValueError("validation_fraction must lie strictly between 0 and 0.5")
    try:
        vf = float(raw_vf)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("validation_fraction must lie strictly between 0 and 0.5") from error
    if not (0.0 < vf < 0.5):
        raise ValueError("validation_fraction must lie strictly between 0 and 0.5")
    edges = dataset.edges_list.cpu().numpy()
    source, target = edges.T
    keys = source * dataset.num_nodes + target
    reverse = target * dataset.num_nodes + source
    if args.directed:
        reciprocal = np.isin(reverse, keys)
        keys[reciprocal] = np.minimum(keys[reciprocal], reverse[reciprocal])
    else:
        keys = np.minimum(keys, reverse)
    groups, group_for_edge = np.unique(keys, return_inverse=True)
    count = max(1, int(len(groups) * vf))
    if len(groups) <= 2 * count:
        raise ValueError("Insufficient independent edges for training, validation and test")
    if args.split_policy not in ("preserve_degrees", "random"):
        raise ValueError(f"Unknown edge split policy: {args.split_policy!r}")
    if args.retrieval_direction not in ("children", "parents", "observed"):
        raise ValueError(f"Unknown retrieval direction: {args.retrieval_direction!r}")
    split_seed = args.split_seed
    if (
        isinstance(split_seed, (bool, np.bool_, np.timedelta64, np.datetime64))
        or str(getattr(split_seed, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(split_seed, (int, np.integer))
        or int(split_seed) < 0
    ):
        raise ValueError("split_seed must be a non-negative integer")
    split_seed = int(split_seed)
    assignments = np.zeros(len(groups), dtype=np.uint8)
    order = np.random.default_rng(split_seed).permutation(len(groups))
    if args.split_policy == "preserve_degrees":
        shuffled_edges = np.random.default_rng(split_seed).permutation(len(edges))
        protected = np.zeros(len(groups), dtype=bool)
        for endpoints in (source, target):
            _, first = np.unique(endpoints[shuffled_edges], return_index=True)
            protected[group_for_edge[shuffled_edges[first]]] = True
        order = order[~protected[order]]
        if len(order) < 2 * count:
            raise ValueError("Insufficient redundant edges after protecting one edge per nonzero in-degree and out-degree")
    assignments[order[:count]] = 1
    assignments[order[count:2 * count]] = 2
    folds = assignments[group_for_edge]
    training, validation, test = (edges[folds == fold] for fold in range(3))
    def retrieval_index(pairs):
        if args.retrieval_direction == "parents":
            pairs = pairs[:, ::-1]
        elif args.retrieval_direction == "observed" and not args.directed:
            pairs = np.concatenate((pairs, pairs[:, ::-1]))
        return edge_index(pairs, dataset.num_nodes)
    validation_targets = retrieval_index(validation)
    test_targets = retrieval_index(test)
    partition = GraphPartition(training, validation, test, validation_targets, test_targets,
                               retrieval_index(training), retrieval_index(np.concatenate((training, validation))),
                               query_rows(validation_targets, args.eval_queries, args.query_seed),
                               query_rows(test_targets, args.eval_queries, args.query_seed), args.retrieval_direction)
    return partition
