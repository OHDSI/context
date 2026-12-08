from collections.abc import Mapping
from itertools import islice, repeat

import numpy as np
import rustworkx as rx
import time
import tempfile
import pickle
import polars as pl
from tqdm import tqdm
from pathlib import Path

from context.hierarchy import table_taxonomy
from context.plp import extract_plp_concepts, write_plp_concepts
from context.taxonomy import omop_taxonomy, snomed_taxonomy

class Graph:
    def __init__(self, hierarchy, *, nodes=()):
        """Construct a directed graph from parent, child and edge value columns."""
        self.full_graph = rx.PyDiGraph()
        self.subgraph = {}

        start = time.time()

        existing_nodes = {}
        cols = hierarchy.columns
        s_dt = hierarchy.schema[cols[0]] if len(cols) >= 2 else None
        t_dt = hierarchy.schema[cols[1]] if len(cols) >= 2 else None
        if isinstance(s_dt, (pl.Datetime, pl.Duration, pl.Date)) or isinstance(t_dt, (pl.Datetime, pl.Duration, pl.Date)):
            def _col_vals(series, dt):
                if isinstance(dt, (pl.Datetime, pl.Duration, pl.Date)):
                    arr = series.to_numpy()
                    return [arr[i] for i in range(len(arr))]
                return series.to_list()
            rows_iter = zip(
                _col_vals(hierarchy[cols[0]], s_dt),
                _col_vals(hierarchy[cols[1]], t_dt),
                hierarchy[cols[2]].to_list(),
            )
        else:
            rows_iter = hierarchy.iter_rows(named=False)
        for source, target, edge_data in rows_iter:
            if source not in existing_nodes:
                source_index = self.full_graph.add_node(source)
                existing_nodes[source] = source_index
            else:
                source_index = existing_nodes[source]
            if target not in existing_nodes:
                target_index = self.full_graph.add_node(target)
                existing_nodes[target] = target_index
            else:
                target_index = existing_nodes[target]
            self.full_graph.add_edge(source_index, target_index, edge_data)

        self.full_graph.add_nodes_from(list(dict.fromkeys(node for node in nodes if node not in existing_nodes)))
        delta = time.time() - start
        print(f"Processed edge list in {delta:.2f} seconds")
        print(repr(self))

    def __repr__(self):
        subgraph_info = ", ".join(
            f"{name}: ({subgraph.num_nodes()} nodes, "
            f"{subgraph.num_edges()} edges)"
            for name, subgraph in self.subgraph.items()
        )
        return (
            f"Directed graph has {self.full_graph.num_nodes()} nodes "
            f"and {self.full_graph.num_edges()} edges; "
            f"Subgraphs: [{subgraph_info}]"
        )

    def _to_networkx(self, rustworkx_graph):
        import networkx as nx
        start = time.time()

        nx_graph = nx.DiGraph()
        for node_index in rustworkx_graph.node_indexes():
            nx_graph.add_node(rustworkx_graph[node_index])
        for source, target, edge_data in rustworkx_graph.weighted_edge_list():
            nx_graph.add_edge(rustworkx_graph[source], rustworkx_graph[target], data=edge_data)

        delta = time.time() - start
        print(f"Converted to networkx graph in {delta:.2f} seconds")
        return nx_graph

    def _to_igraph(self, rustworkx_graph):
        import igraph as ig
        start = time.time()

        igraph_graph = ig.Graph(directed=True)
        node_labels = [rustworkx_graph[node_index] for node_index in rustworkx_graph.node_indexes()]
        igraph_graph.add_vertices(len(node_labels))
        igraph_graph.vs['name'] = node_labels
        label_to_index = {label: index for index, label in enumerate(node_labels)}
        edges = [(label_to_index[rustworkx_graph[source]], label_to_index[rustworkx_graph[target]], edge_data)
                 for source, target, edge_data in rustworkx_graph.weighted_edge_list()]
        igraph_graph.add_edges([(source, target) for source, target, _ in edges])
        igraph_graph.es['weight'] = [edge_data for _, _, edge_data in edges]

        delta = time.time() - start
        print(f"Converted to igraph in {delta:.2f} seconds")
        return igraph_graph

    def _to_rustworkx(self, igraph_graph):
        start = time.time()

        rustworkx_graph = rx.PyDiGraph()
        for vertex in tqdm(igraph_graph.vs, desc="Converting nodes to rustworkx graph"):
            rustworkx_graph.add_node(vertex['name'])
        weights = igraph_graph.es["weight"] if "weight" in igraph_graph.edge_attributes() else [None] * igraph_graph.ecount()
        rustworkx_graph.add_edges_from([(s, t, w) for (s, t), w in zip(igraph_graph.get_edgelist(), weights)])

        delta = time.time() - start
        print(f"Converted to rustworkx in {delta:.2f} seconds")
        return rustworkx_graph

    def plot(self, graph_name="full", edge_labels=True):
        import matplotlib.pyplot as plt
        import networkx as nx
        if graph_name == "full":
            rustworkx_graph = self.full_graph
        elif graph_name in self.subgraph:
            rustworkx_graph = self.subgraph[graph_name]
        else:
            raise ValueError(f"Graph '{graph_name}' not found. Available options are 'full' and subgraphs: {list(self.subgraph.keys())}")

        nx_graph = self._to_networkx(rustworkx_graph)
        pos = nx.spring_layout(nx_graph, k=0.5, seed=42)
        nx.draw(nx_graph, pos, with_labels=True, node_size=250, node_color="lightblue", font_size=10)
        if edge_labels:
            edge_data = nx.get_edge_attributes(nx_graph, 'data')
            nx.draw_networkx_edge_labels(nx_graph, pos, edge_labels=edge_data)
        plt.show()

    @staticmethod
    def _unwrap_id_sequence(items):
        if isinstance(items, (str, bytes, bytearray, memoryview, Mapping)):
            raise ValueError(f"Expected a 1-D sequence of concept IDs, not {type(items).__name__}")
        ndim = getattr(items, "ndim", None)
        if ndim is not None and ndim != 1:
            raise ValueError(f"Expected a 1-D sequence of concept IDs, got {ndim}-D input")
        if hasattr(items, "detach") and hasattr(items, "cpu") and hasattr(items, "tolist"):
            items = items.detach().cpu().tolist()
        elif isinstance(items, np.ndarray):
            if items.dtype.kind in ("M", "m", "O"):
                items = [items[i] for i in range(len(items))]
            else:
                items = items.tolist()
        try:
            iterator = iter(items)
        except TypeError as error:
            raise ValueError(f"Expected an iterable of concept IDs, got {type(items).__name__}") from error
        out = []
        for x in iterator:
            for _ in range(8):
                if isinstance(x, (np.datetime64, np.timedelta64)):
                    break
                x_ndim = getattr(x, "ndim", None)
                if x_ndim is not None:
                    if x_ndim != 0:
                        raise ValueError(f"Expected scalar concept ID elements, got {x_ndim}-D element")
                    if isinstance(x, np.ndarray):
                        x = x[()] if x.dtype.kind in ("M", "m") else x.item()
                    elif str(getattr(x, "dtype", "")).lower().startswith("torch.") and hasattr(x, "item"):
                        x = x.item()
                    else:
                        break
                else:
                    break
            if isinstance(x, np.ndarray) or getattr(x, "ndim", 0) != 0:
                raise ValueError(f"Expected scalar concept ID elements, got {type(x).__name__}")
            if isinstance(x, (np.datetime64, np.timedelta64)):
                pass
            elif isinstance(x, np.bool_):
                x = bool(x)
            elif isinstance(x, np.integer):
                x = int(x)
            elif isinstance(x, np.str_):
                x = str(x)
            elif isinstance(x, np.bytes_):
                x = bytes(x)
            try:
                hash(x)
            except TypeError as error:
                raise ValueError(f"Concept IDs must be hashable, got {type(x).__name__}") from error
            out.append(x)
        return out

    def selective_subgraph(self, concept_ids, name="selective"):
        concepts = {(isinstance(x, (bool, np.bool_)), bool(x) if isinstance(x, (bool, np.bool_)) else x) for x in self._unwrap_id_sequence(concept_ids)}
        graph = self.full_graph
        selected = rx.PyDiGraph(multigraph=False)
        rows = {
            index: selected.add_node(graph[index])
            for index in graph.node_indices()
            if (isinstance(graph[index], (bool, np.bool_)), bool(graph[index]) if isinstance(graph[index], (bool, np.bool_)) else graph[index]) in concepts
        }
        nearest = {}
        try:
            order = rx.topological_sort(graph)
        except rx.DAGHasCycle as error:
            raise ValueError("Selecting taxonomy ancestors requires an acyclic graph") from error
        for node in order:
            ancestors = nearest.pop(node, set())
            if node in rows:
                for ancestor in sorted(ancestors):
                    relation = graph.get_edge_data(ancestor, node) if graph.has_edge(ancestor, node) else "ancestor_path"
                    selected.add_edge(rows[ancestor], rows[node], relation)
                ancestors = {node}
            if ancestors:
                for child in graph.successor_indices(node):
                    nearest.setdefault(child, set()).update(ancestors)
        self.subgraph[name] = selected
        return selected

    def ancestral_subgraph(self, nodes, name="ancestral"):
        lookup = {
            (isinstance(self.full_graph[i], (bool, np.bool_)), bool(self.full_graph[i]) if isinstance(self.full_graph[i], (bool, np.bool_)) else self.full_graph[i]): i
            for i in self.full_graph.node_indexes()
        }
        selected = {
            lookup[(isinstance(n, (bool, np.bool_)), bool(n) if isinstance(n, (bool, np.bool_)) else n)]
            for n in self._unwrap_id_sequence(nodes)
            if (isinstance(n, (bool, np.bool_)), bool(n) if isinstance(n, (bool, np.bool_)) else n) in lookup
        }
        frontier = list(selected)
        while frontier:
            child = frontier.pop()
            for parent in self.full_graph.predecessor_indices(child):
                if parent not in selected:
                    selected.add(parent)
                    frontier.append(parent)
        result = self.full_graph.subgraph(sorted(selected))
        self.subgraph[name] = result
        return result

    def select(self, name):
        if name == "full" or (name == "ancestral" and name not in self.subgraph):
            return self.full_graph
        return self.subgraph[name]

    @classmethod
    def _from_taxonomy(cls, table, nodes, summary, name):
        if summary["isolated_nodes"]:
            node_items = [nodes[i] for i in range(len(nodes))] if isinstance(nodes, np.ndarray) and nodes.dtype.kind in ("M", "m") else nodes.tolist()
        else:
            node_items = ()
        graph = cls(table.with_columns(pl.lit("subsumes").alias("relation")), nodes=node_items)
        if name != "full":
            graph.subgraph[name] = graph.full_graph.copy()
        graph.extraction = summary
        return graph

    @classmethod
    def from_edge_table(cls, edges, nodes=None, *, id_type="string", seeds=None, root=None, scope=None, name="ancestral"):
        if scope is None:
            scope = "seeds" if seeds is not None else "all"
        table, retained, summary, labels = table_taxonomy(edges, nodes, id_type=id_type, seeds=seeds, root=root, scope=scope)
        graph = cls._from_taxonomy(table, retained, summary, name)
        graph.display_labels = labels
        return graph

    @classmethod
    def from_omop_taxonomy(cls, concepts, relationships, ids, root, scope, *, name="ancestral", **options):
        table, retained, summary = omop_taxonomy(concepts, relationships, ids, root, scope, **options)
        return cls._from_taxonomy(table, retained, summary, name)

    @classmethod
    def from_omop(cls, ancestor_file, concept_ids, name="ancestral"):
        p = Path(ancestor_file)
        if not p.is_file():
            raise ValueError(f"OMOP ancestor file is not a regular file: {ancestor_file}")
        try:
            edges = (pl.scan_csv(ancestor_file, separator="\t", quote_char=None)
                     .filter((pl.col("min_levels_of_separation") == 1) &
                             (pl.col("ancestor_concept_id") != pl.col("descendant_concept_id")))
                     .select("ancestor_concept_id", "descendant_concept_id").unique()
                     .sort(["ancestor_concept_id", "descendant_concept_id"]).collect())
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"Could not read OMOP ancestor table {ancestor_file}: {error}") from error
        graph = cls(edges.with_columns(pl.lit("subsumes").alias("relation")))
        graph.ancestral_subgraph(concept_ids, name)
        return graph

    @classmethod
    def from_snomed_taxonomy(cls, concept_file, relationship_file, concept_ids=None, root=None, name="ancestral", *,
                             include_all=False, snomed_concepts="standard"):
        if include_all and concept_ids is not None:
            raise ValueError("Use concept seeds or request the entire SNOMED vocabulary")
        table, retained, summary = snomed_taxonomy(concept_file, relationship_file, concept_ids, root, include_all, snomed_concepts)
        return cls._from_taxonomy(table, retained, summary, name)

    @staticmethod
    def get_concept_set(data_object_dirs, output_folder=None, allow_partial=False, root_concept_id=None, *, analysis_ids=None):
        if output_folder is None:
            return extract_plp_concepts(data_object_dirs, analysis_ids, root_concept_id, allow_partial=allow_partial)
        output = Path(output_folder) / "concept_ids.csv"
        concepts = write_plp_concepts(data_object_dirs, output, analysis_ids, root_concept_id, allow_partial=allow_partial)
        print(f"Saved all concept ids to {output}")
        return concepts

    def ancestral_subgraph_from_plp_data(self, data_object_dirs, name="ancestral", *, analysis_ids=None, root_concept_id=None):
        concepts = self.get_concept_set(data_object_dirs, analysis_ids=analysis_ids, root_concept_id=root_concept_id)
        return self.ancestral_subgraph(concepts, name=name)

    def print_nodes(self, graph_name="full"):
        graph = (
            self.full_graph
            if graph_name == "full"
            else self.subgraph.get(graph_name)
        )
        if graph is None:
            print(f"No graph named '{graph_name}' found.")
            return
        node_list = [str(node) for node in graph.nodes()]
        print(f"Nodes in {graph_name} graph ({graph.num_nodes()}): [{', '.join(node_list)}]")

    def find_root_node(self, graph_name="full"):
        if graph_name == "full":
            rustworkx_graph = self.full_graph
        elif graph_name in self.subgraph:
            rustworkx_graph = self.subgraph[graph_name]
        else:
            raise ValueError(
                f"Graph '{graph_name}' not found. Available options are 'full' and subgraphs: {list(self.subgraph.keys())}"
            )
        root_nodes = []
        for node_index in rustworkx_graph.node_indexes():
            if rustworkx_graph.in_degree(node_index) == 0 and (rustworkx_graph.out_degree(node_index) > 0 or rustworkx_graph.num_nodes() == 1):
                root_nodes.append(rustworkx_graph[node_index])
        if len(root_nodes) == 0:
            raise ValueError("No root nodes found.")
        elif len(root_nodes) > 1:
            raise ValueError(f"Multiple root nodes found: {', '.join(map(str, root_nodes))}")

        print(f"Root node: {root_nodes[0]}")
        return root_nodes[0]

    @staticmethod
    def _pack_graph(graph):
        indices = np.asarray(graph.node_indices())
        edges = np.asarray(graph.edge_list(), dtype=np.uint32).reshape(-1, 2)
        if len(indices) and indices[-1] != len(indices) - 1:
            edges = np.searchsorted(indices, edges).astype(np.uint32)
        payloads = list(graph.edges())
        packed = {"nodes": list(graph.nodes()), "endpoints": edges}
        common = payloads[0] if payloads else None
        if isinstance(common, (int, float, str, bytes, type(None))) and all(
            type(value) is type(common) and value == common for value in payloads
        ):
            packed["edge_value"] = common
        else:
            packed["edge_values"] = payloads
        return packed

    def save(self, file_path):
        full = self._pack_graph(self.full_graph)
        subgraphs = {}
        for name, graph in self.subgraph.items():
            packed = self._pack_graph(graph)
            same_nodes = (
                len(packed["nodes"]) == len(full["nodes"])
                and all(type(a) is type(b) and a == b for a, b in zip(packed["nodes"], full["nodes"]))
            )
            same_graph = ("edge_value" in full and "edge_value" in packed and
                          type(full["edge_value"]) is type(packed["edge_value"]) and
                          full["edge_value"] == packed["edge_value"] and same_nodes and
                          np.array_equal(packed["endpoints"], full["endpoints"]))
            subgraphs[name] = None if same_graph else packed
        data = {"format_version": 2, "extraction": getattr(self, "extraction", None),
                "source_inputs": getattr(self, "source_inputs", None), "full_graph": full, "subgraphs": subgraphs}
        if getattr(self, "display_labels", None):
            data["display_labels"] = self.display_labels
        destination = Path(file_path)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            path = Path(temporary) / "graph.pkl"
            with path.open("wb") as stream:
                pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
            path.replace(destination)

    @staticmethod
    def _unpack_graph(data):
        if not isinstance(data, dict) or "nodes" not in data:
            raise ValueError("Malformed graph block: missing nodes")
        nodes = data["nodes"]
        graph = rx.PyDiGraph()
        graph.add_nodes_from(nodes)
        n_nodes = len(nodes)
        if "endpoints" in data:
            endpoints = np.asarray(data["endpoints"])
            if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in ("i", "u"):
                raise ValueError("Malformed graph block: endpoints must be an integer array of shape (m, 2)")
            if len(endpoints) and (endpoints.min() < 0 or endpoints.max() >= n_nodes):
                raise ValueError("Malformed graph block: endpoint index out of range")
            sources, targets = endpoints.T
            if "edge_value" in data:
                values = repeat(data["edge_value"])
            else:
                values = data["edge_values"]
                if not isinstance(values, (list, tuple)) or len(values) != len(sources):
                    raise ValueError(f"Malformed graph block: edge_values must be a list/tuple of length {len(sources)}")
            for start in range(0, len(sources), 65536):
                stop = start + 65536
                payloads = values if "edge_value" in data else values[start:stop]
                graph.add_edges_from(list(zip(sources[start:stop].tolist(), targets[start:stop].tolist(), payloads)))
        else:
            rows = {node: index for index, node in enumerate(nodes)}
            edges = ((rows[source], rows[target], value) for source, target, value in data["edges"])
            while batch := list(islice(edges, 65536)):
                graph.add_edges_from(batch)
        return graph

    @classmethod
    def load(cls, file_path):
        p = Path(file_path)
        if p.exists() and not p.is_file():
            raise ValueError(f"Graph file is not a regular file: {file_path}")
        try:
            with open(file_path, "rb") as stream:
                data = pickle.load(stream)
        except (pickle.UnpicklingError, EOFError, AttributeError, ValueError, TypeError, MemoryError, OverflowError, ImportError) as error:
            raise ValueError(f"Corrupt or invalid graph file {file_path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"Invalid graph file {file_path}: expected dict payload")
        version = data.get("format_version", 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported graph file version")
        if "full_graph" not in data or "subgraphs" not in data or not isinstance(data["subgraphs"], dict):
            raise ValueError(f"Malformed graph file {file_path}: missing required graph payload")
        instance = cls.__new__(cls)
        if data.get("extraction") is not None:
            instance.extraction = data["extraction"]
        instance.source_inputs = data.get("source_inputs")
        instance.display_labels = data.get("display_labels", {})
        try:
            instance.full_graph = cls._unpack_graph(data["full_graph"])
            instance.subgraph = {name: instance.full_graph.copy() if graph is None else cls._unpack_graph(graph)
                                 for name, graph in data["subgraphs"].items()}
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            raise ValueError(f"Malformed graph structure in {file_path}: {error}") from error
        return instance
