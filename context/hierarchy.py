from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components


def integer_id(value):
    if getattr(value, "ndim", 0) != 0:
        raise ValueError(f"Expected a scalar integer concept ID, got {value!r}")
    dtype_name = str(getattr(value, "dtype", ""))
    if isinstance(value, (bool, np.bool_)) or dtype_name in ("bool", "torch.bool"):
        raise ValueError(f"Expected an integer concept ID, got {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Expected an integer concept ID, got {value!r}") from error
    if not isinstance(value, str) and number != value:
        raise ValueError(f"Expected an integer concept ID, got {value!r}")
    if not (-(1 << 63) <= number <= (1 << 63) - 1):
        raise ValueError(f"Concept ID outside signed 64-bit integer range: {value!r}")
    return number


def _ancestor_rows(adjacency, seeds):
    parents = adjacency.T.tocsr()
    node_count = parents.shape[0]
    indices = np.concatenate((parents.indices, seeds.astype(parents.indices.dtype)))
    offsets = np.append(parents.indptr, len(indices)).astype(parents.indptr.dtype)
    searchable = csr_matrix((np.ones(len(indices), dtype=bool), indices, offsets),
                            shape=(node_count + 1, node_count + 1))
    return breadth_first_order(searchable, node_count, return_predecessors=False)[1:]


def select_taxonomy(valid_ids, parent_ids, child_ids, concept_ids, root, scope):
    if scope not in ("all", "subtree", "seeds") or (concept_ids is not None) != (scope == "seeds"):
        raise ValueError("The seeds scope requires a seed table. Subtree and all take no seeds.")
    if scope == "subtree" and root is None:
        raise ValueError("A root is required to extract a subtree")
    valid_ids = np.asarray(valid_ids)
    if not len(valid_ids):
        raise ValueError("The taxonomy contains no eligible nodes")
    if len(valid_ids) > 1 and np.any(valid_ids[:-1] >= valid_ids[1:]):
        valid_ids = np.unique(valid_ids)
    if root is not None:
        if valid_ids.dtype.kind in ("i", "u"):
            root = integer_id(root)
            if valid_ids.dtype == np.uint64:
                valid_cmp_r = valid_ids.astype(object)
                root_row = int(valid_cmp_r.searchsorted(root))
                if root_row == len(valid_ids) or valid_cmp_r[root_row] != root:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
            else:
                if root < int(np.iinfo(valid_ids.dtype).min) or root > int(np.iinfo(valid_ids.dtype).max):
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
                root_row = int(valid_ids.searchsorted(root))
                if root_row == len(valid_ids) or valid_ids[root_row] != root:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
        elif valid_ids.dtype.kind in ("U", "S", "O"):
            expected_cls = bytes if valid_ids.dtype.kind == "S" else (str if valid_ids.dtype.kind == "U" else type(valid_ids[0]))
            if not isinstance(root, expected_cls):
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            valid_cmp_r = valid_ids.astype(object) if valid_ids.dtype.kind != "O" else valid_ids
            root_row = int(valid_cmp_r.searchsorted(root))
            if root_row == len(valid_ids) or valid_cmp_r[root_row] != root:
                raise ValueError(f"Root {root!r} is absent from the taxonomy")
        else:
            root_row = int(valid_ids.searchsorted(root))
            if root_row == len(valid_ids) or valid_ids[root_row] != root:
                raise ValueError(f"Root {root!r} is absent from the taxonomy")
    else:
        root_row = None
    parent_rows = valid_ids.searchsorted(parent_ids).clip(max=len(valid_ids) - 1)
    child_rows = valid_ids.searchsorted(child_ids).clip(max=len(valid_ids) - 1)
    eligible_edge = (valid_ids[parent_rows] == parent_ids) & (valid_ids[child_rows] == child_ids)
    adjacency = csr_matrix((np.ones(eligible_edge.sum(), dtype=bool),
                           (parent_rows[eligible_edge], child_rows[eligible_edge])),
                           shape=(len(valid_ids), len(valid_ids)))
    below_root = (np.arange(len(valid_ids)) if scope == "all" or root_row is None else
                  np.sort(breadth_first_order(adjacency, root_row, return_predecessors=False)))
    if concept_ids is None:
        retained = covered = below_root
        requested_count = len(covered)
        outside_root = ineligible = 0
    else:
        if valid_ids.dtype.kind in ("i", "u"):
            raw_list = [integer_id(x) for x in concept_ids]
            if valid_ids.dtype == np.uint64:
                requested = np.unique(np.asarray(raw_list, dtype=object))
                valid_cmp = valid_ids.astype(object)
                eligible_ids = np.intersect1d(valid_cmp, requested, assume_unique=True)
                covered = np.intersect1d(below_root, valid_cmp.searchsorted(eligible_ids), assume_unique=True)
            else:
                requested = np.unique(np.asarray(raw_list, dtype=np.int64))
                valid_i64 = valid_ids.astype(np.int64, copy=False)
                eligible_ids = np.intersect1d(valid_i64, requested, assume_unique=True)
                covered = np.intersect1d(below_root, valid_i64.searchsorted(eligible_ids), assume_unique=True)
            requested_count = len(requested)
        elif valid_ids.dtype.kind in ("U", "S", "O"):
            expected_cls = bytes if valid_ids.dtype.kind == "S" else (str if valid_ids.dtype.kind == "U" else None)
            dedup_raw = list(dict.fromkeys(concept_ids))
            requested_count = len(dedup_raw)
            if expected_cls is not None:
                same_type = [x for x in dedup_raw if isinstance(x, expected_cls)]
                requested_arr = np.unique(np.asarray(same_type, dtype=object))
            else:
                # Object array (e.g. from Polars): filter to elements matching valid_ids element type
                elem_cls = type(valid_ids[0])
                same_type = [x for x in dedup_raw if isinstance(x, elem_cls)]
                requested_arr = np.unique(np.asarray(same_type, dtype=object))
            valid_cmp = valid_ids.astype(object) if valid_ids.dtype.kind != "O" else valid_ids
            eligible_ids = np.intersect1d(valid_cmp, requested_arr, assume_unique=True)
            covered = np.intersect1d(below_root, valid_cmp.searchsorted(eligible_ids), assume_unique=True)
        else:
            requested = np.unique(np.asarray(concept_ids, dtype=valid_ids.dtype))
            eligible_ids = np.intersect1d(valid_ids, requested, assume_unique=True)
            covered = np.intersect1d(below_root, valid_ids.searchsorted(eligible_ids), assume_unique=True)
            requested_count = len(requested)
        if not len(covered):
            raise ValueError("None of the requested concepts is in the specified rooted taxonomy")
        retained = below_root if len(covered) == len(below_root) else np.intersect1d(
            below_root, _ancestor_rows(adjacency, covered), assume_unique=True)
        outside_root = len(eligible_ids) - len(covered)
        ineligible = requested_count - len(eligible_ids)
    subtree = adjacency if len(retained) == len(valid_ids) else adjacency[retained][:, retained]
    if subtree.diagonal().any() or connected_components(subtree, directed=True, connection="strong",
                                                        return_labels=False) != len(retained):
        raise ValueError("Cycle in the selected taxonomy")
    parents, children = subtree.nonzero()
    retained_ids = valid_ids[retained]
    parent_counts = np.bincount(children, minlength=len(retained))
    isolated = (parent_counts == 0) & (np.diff(subtree.indptr) == 0)
    summary = {"root": root, "requested": requested_count, "covered": len(covered),
               "excluded_unknown_ids": ineligible, "excluded_outside_root": outside_root,
               "nodes": len(retained), "edges": len(parents), "intermediate_nodes": len(retained) - len(covered),
               "multiple_parent_nodes": int((parent_counts > 1).sum()), "isolated_nodes": int(isolated.sum()),
               "scope": scope, "roots": int((parent_counts == 0).sum())}
    return pl.DataFrame({"parent": retained_ids[parents], "child": retained_ids[children]}), retained_ids, summary


def _table(path):
    is_tsv = Path(path).suffix.lower() in (".tsv", ".tab")
    try:
        if is_tsv:
            return pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
        return pl.read_csv(path, separator=",", infer_schema_length=0)
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"Could not read table {path}: {error}") from error


def _ids(table, columns, id_type):
    if not set(columns).issubset(table.columns):
        raise ValueError(f"Expected columns {', '.join(columns)}")
    selected = table.select(columns)
    if any(selected[c].is_null().any() or selected[c].str.strip_chars().eq("").any() for c in columns):
        raise ValueError("Node IDs must be nonempty")
    if id_type == "integer":
        try:
            return selected.select([pl.col(c).str.strip_chars().cast(pl.Int64) for c in columns])
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"Expected integer node IDs: {error}") from error
    if id_type != "string":
        raise ValueError("id_type must be string or integer")
    return selected


def table_taxonomy(edges, nodes=None, *, id_type="string", seeds=None, root=None, scope="all"):
    pairs = _ids(_table(edges), ["parent", "child"], id_type)
    node_ids = [pairs["parent"], pairs["child"]]
    labels = {}
    if nodes is not None:
        table = _table(nodes)
        identifiers = _ids(table, ["id"], id_type)["id"]
        if identifiers.n_unique() != len(identifiers):
            raise ValueError("Expected one row per node ID in the node table")
        node_ids.append(identifiers)
        if "label" in table.columns:
            labels = {key: label for key, label in zip(identifiers, table["label"]) if label is not None}
    valid = pl.concat(node_ids).unique().sort().to_numpy()
    requested = None
    if seeds is not None:
        seed_table = _table(seeds)
        column = "conceptId" if "conceptId" in seed_table.columns and "id" not in seed_table.columns else "id"
        requested = _ids(seed_table, [column], id_type)[column].to_numpy()
    if root is not None:
        root = integer_id(root) if id_type == "integer" else str(root)
    selected, retained, summary = select_taxonomy(valid, pairs["parent"].to_numpy(), pairs["child"].to_numpy(),
                                                 requested, root, scope)
    summary.update(edge_source="parent-child table", id_type=id_type)
    return selected, retained, summary, {key: labels[key] for key in retained if key in labels}
