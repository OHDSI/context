import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
import json
import os
from pathlib import Path
import shutil
import tempfile

from filelock import FileLock
import numpy as np

from context.args import Args
from context.controls import permute_embedding
from context.export import file_sha, load_embedding
from context.graph import Graph
from context.hierarchy import integer_id
from context.methods import normalize_geometry, resolve_method_spec
from context.relations import load_extra_relationships, load_lexical_tokens
from context.train import _validate, graph_for_run, output_folder, train


def _reject_json_constant(token: str):
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed in panel templates")


def _validate_path_arg(value, name: str, *, must_be_file: bool = False, must_be_dir: bool = False) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip() or "\x00" in str(value):
        raise ValueError(f"{name} must be a non-empty path string, got {value!r}")
    p = Path(value)
    if must_be_file and not p.is_file():
        raise ValueError(f"{name} must be an existing regular file: {value}")
    if must_be_dir and not p.is_dir():
        raise ValueError(f"{name} must be an existing directory: {value}")
    return p


def _read_template(template):
    if template is None:
        source = files("context").joinpath("taxonomy-panel.json")
    else:
        source = _validate_path_arg(template, "template", must_be_file=True)
    raw = source.read_bytes()
    spec = json.loads(raw, parse_constant=_reject_json_constant)
    if (not isinstance(spec, dict) or spec.get("schema") != "context-representation-panel/1"
            or not isinstance(spec.get("arms"), list) or not spec["arms"] or not isinstance(spec.get("shared"), dict)):
        raise ValueError("Expected a context-representation-panel/1 template with at least one arm")
    shared = spec["shared"]
    managed = {"experiment_id", "output_directory", "graph_file", "resume", "refit_from", "list_methods",
               "concept_id_file", "concept_map", "relationship_file_path", "hierarchy_file_path",
               "taxonomy_scope", "snomed_concepts", "edges", "nodes", "id_type", "vocabulary_id",
               "concept_policy", "relationship_id", "relationship_direction"}
    used = {"panel.json", "panel.identity", "taxonomy.pkl"}
    options = {}
    comparison = None
    retrieval = None
    for arm in spec["arms"]:
        if not isinstance(arm, dict) or "name" not in arm or "settings" not in arm:
            raise ValueError("Each panel arm must be a dict with 'name' and 'settings'")
        name, settings = arm["name"], arm["settings"]
        if (not isinstance(name, str) or not name or name.startswith(".") or "/" in name or "\\" in name
                or "\x00" in name or name.casefold() in used):
            raise ValueError(f"Provide a distinct directory name for each arm: {name!r}")
        used.add(name.casefold())
        if not isinstance(settings, dict) or shared.keys() & settings.keys() or managed & (shared.keys() | settings.keys()):
            raise ValueError("Panel inputs, output paths and shared settings cannot be overridden by an arm")
        try:
            args = Args(**shared, **settings)
        except TypeError as error:
            raise ValueError(f"Invalid panel arm settings for {name!r}: {error}") from error
        _validate(args)
        graph_settings = (args.graph_id, args.directed, args.root_node_label, args.embedding_dim,
                          args.validation_fraction, args.split_seed, args.split_policy)
        if comparison is not None and graph_settings != comparison:
            raise ValueError("All panel arms must use the same graph, direction, root, width and partition settings")
        comparison = graph_settings
        if args.eval_interval:
            query_settings = (args.retrieval_direction, args.eval_queries, args.query_seed if args.eval_queries else None)
            if retrieval is not None and query_settings != retrieval:
                raise ValueError("Scored arms must share a retrieval direction, query limit and sampling seed")
            retrieval = query_settings
        options[name] = args
    permutations = set()
    raw_perms = spec.get("permutations", [])
    if not isinstance(raw_perms, list):
        raise ValueError("Panel 'permutations' must be a list")
    for control in raw_perms:
        if not isinstance(control, dict) or not all(k in control for k in ("arm", "matching", "seed")):
            raise ValueError("Each panel permutation must be a dict with 'arm', 'matching', and 'seed'")
        arm, matching, seed = control["arm"], control["matching"], control["seed"]
        if not isinstance(arm, str) or arm not in options or matching not in ("degree", "none") or type(seed) is not int or not (0 <= seed < (1 << 63)):
            raise ValueError("Invalid permutation source, matching scheme or seed")
        identity = (arm, matching, seed)
        if identity in permutations:
            raise ValueError("Duplicate permutation in panel")
        permutations.add(identity)
    return spec, options, hashlib.sha256(raw).hexdigest()


def plan(template=None):
    return _read_template(template)[0]


def _write_text(path, value):
    path = Path(path)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Refusing to overwrite symlink or directory: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = -1
            stream.write(value)
        temporary.replace(path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)
        raise


def _permutation(source, output, graph, arm, geometry, source_sha, control, write_tsv):
    matching, seed = control["matching"], control["seed"]
    directory = source.parent / f"permutation-{matching}-{seed}"
    payload = directory / "embedding.pt"
    if directory.is_symlink():
        raise ValueError(f"Existing control directory cannot be a symlink: {directory}")
    if directory.exists():
        sidecar = payload.with_suffix(".json")
        if payload.is_symlink():
            raise ValueError(f"Symlinked embedding payload in existing control directory: {directory}")
        if not payload.is_file():
            raise ValueError(f"Missing embedding payload in existing control directory: {directory}")
        if sidecar.is_symlink():
            raise ValueError(f"Symlinked embedding sidecar in existing control directory: {directory}")
        metadata = load_embedding(payload)["metadata"]
        perm_file = directory / "permutation.npy"
        if perm_file.is_symlink():
            raise ValueError(f"Symlinked permutation index file in existing control directory: {directory}")
        if not perm_file.is_file():
            raise ValueError(f"Missing permutation index file in existing control directory: {directory}")
        req_keys = ("source_sha256", "seed", "matching", "permutation_sha256", "rows_with_changed_vector")
        if any(key not in metadata for key in req_keys):
            raise ValueError(f"Incomplete permutation metadata in existing control directory: {directory}")
        expected = (source_sha, seed, matching, file_sha(perm_file))
        if type(metadata["seed"]) is not int or tuple(metadata[key] for key in ("source_sha256", "seed", "matching", "permutation_sha256")) != expected:
            raise ValueError(f"Existing permutation differs from the requested source or settings: {directory}")
    else:
        metadata = permute_embedding(source, directory, matching=matching, seed=seed, graph_file=graph, write_tsv=write_tsv)
    return {"arm": arm, "geometry": geometry, "matching": matching, "seed": seed,
            "rows_with_changed_vector": metadata["rows_with_changed_vector"],
            "path": str(payload.relative_to(output)), "sha256": file_sha(payload)}


def prepare(template=None, graph=None, output=None, *, edges=None, nodes=None, id_type="string", root=None,
            vocabulary=None, vocabulary_id=None, concept_policy=None, relationship_id="Is a",
            relationship_direction="child_to_parent", concept_ids=None, taxonomy_scope=None, snomed_concepts=None,
            extra_relationships=None, synonyms_file=None):
    spec, arms, template_sha = _read_template(template)
    if not isinstance(output, (str, Path)) or not str(output).strip() or "\x00" in str(output):
        raise ValueError("Specify a non-empty output directory path for the panel")
    if sum(value is not None for value in (graph, edges, vocabulary)) != 1:
        raise ValueError("Supply one input: an edge table, a saved graph or an OMOP vocabulary")
    if edges is None and (nodes is not None or id_type != "string"):
        raise ValueError("Node tables and id_type require an edge table")
    if vocabulary is None and (any(x is not None for x in (vocabulary_id, concept_policy, snomed_concepts))
                               or relationship_id != "Is a" or relationship_direction != "child_to_parent"):
        raise ValueError("OMOP settings require a vocabulary directory")
    if graph is not None and (concept_ids is not None or taxonomy_scope is not None):
        raise ValueError("A saved graph already supplies the selected taxonomy")
    if graph is not None:
        _validate_path_arg(graph, "graph", must_be_file=True)
    if edges is not None:
        _validate_path_arg(edges, "edges", must_be_file=True)
    if nodes is not None:
        _validate_path_arg(nodes, "nodes", must_be_file=True)
    if vocabulary is not None:
        _validate_path_arg(vocabulary, "vocabulary", must_be_dir=True)
    if concept_ids is not None:
        _validate_path_arg(concept_ids, "concept_ids", must_be_file=True)
    if extra_relationships is not None:
        _validate_path_arg(extra_relationships, "extra_relationships", must_be_file=True)
    if synonyms_file is not None:
        _validate_path_arg(synonyms_file, "synonyms_file", must_be_file=True)
    if root is not None:
        if isinstance(root, (bool, np.bool_, np.timedelta64, np.datetime64)):
            raise ValueError(f"root must be str or int, not {type(root).__name__} ({root!r})")
        if isinstance(root, np.integer):
            root = int(root)
        elif isinstance(root, np.str_):
            root = str(root)
        arms = {name: replace(args, root_node_label=root) for name, args in arms.items()}
        for opts in arms.values():
            _validate(opts)

    resolved_root = root

    def _prevalidate_graph_and_aux(graph_path_or_obj, *, label_src):
        nonlocal resolved_root
        g_check = graph_path_or_obj if isinstance(graph_path_or_obj, Graph) else Graph.load(graph_path_or_obj)
        seen_rel = set()
        seen_syn = set()
        for opts in arms.values():
            try:
                g_sel = g_check.select(opts.graph_id)
            except KeyError as error:
                raise ValueError(f"Graph {label_src} does not contain graph_id {opts.graph_id!r}") from error
            eff_root = opts.root_node_label
            if eff_root is not None:
                nodes = list(g_sel.nodes())
                if not nodes:
                    raise ValueError(f"Root {eff_root!r} is absent from graph {opts.graph_id!r}")
                try:
                    target_root = str(eff_root) if isinstance(nodes[0], str) else integer_id(eff_root)
                except ValueError as error:
                    raise ValueError(f"Root {eff_root!r} is absent from graph {opts.graph_id!r}") from error
                if not any(not isinstance(node, (bool, np.bool_)) and node == target_root for node in nodes):
                    raise ValueError(f"Root {eff_root!r} is absent from graph {opts.graph_id!r}")
                if root is not None:
                    resolved_root = target_root
            rel_p = str(extra_relationships) if extra_relationships is not None else opts.extra_relationships
            if rel_p is not None and rel_p not in seen_rel:
                seen_rel.add(rel_p)
                load_extra_relationships(rel_p, [])
            syn_p = str(synonyms_file) if synonyms_file is not None else opts.synonyms_file
            if syn_p is not None and syn_p not in seen_syn:
                seen_syn.add(syn_p)
                load_lexical_tokens(syn_p, [])

    if graph is not None:
        _prevalidate_graph_and_aux(graph, label_src=graph)
    if any(resolve_method_spec(opts.training_method)[0].name == "walks" for opts in arms.values()):
        try:
            version("gensim")
        except PackageNotFoundError as error:
            raise ImportError("This panel uses walk methods. Install the walks extra with uv sync --extra walks.") from error
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".panel.lock"
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise ValueError(f"Refusing to use non-regular file as lockfile: {lock_path}")
    with FileLock(lock_path):
        key = output / "panel.identity"
        panel_json = output / "panel.json"
        if panel_json.exists() or panel_json.is_symlink():
            if panel_json.is_symlink() or not panel_json.is_file():
                raise ValueError(f"Panel summary path is not a regular file: {panel_json}")
        if key.exists() or key.is_symlink():
            if key.is_symlink() or not key.is_file():
                raise ValueError(f"Panel identity path is not a regular file: {key}")
            for arm_name in arms:
                arm_path = output / arm_name
                if arm_path.is_symlink() or (arm_path.exists() and not arm_path.is_dir()):
                    raise ValueError(f"Panel arm directory is not a regular directory: {arm_path}")
        elif any((output / name).exists() or (output / name).is_symlink() for name in (*arms, "panel.json", "taxonomy.pkl")):
            raise ValueError("Use a new output directory or resume an existing identified panel")
        inputs = None
        extraction = None
        policy = {}
        concept_map = None
        created_taxonomy = None
        if graph is None:
            first = next(iter(arms.values()))
            scope = taxonomy_scope or ("seeds" if concept_ids is not None else
                                       ("subtree" if vocabulary is not None and first.root_node_label is not None else "all"))
            if (scope == "seeds") != (concept_ids is not None):
                raise ValueError("The seeds scope requires a seed table. Other scopes take no seed table.")
            if scope not in ("all", "subtree", "seeds"):
                raise ValueError("Unknown taxonomy scope")
            policy = {"taxonomy_scope": scope}
            if vocabulary is None:
                raw = {"edges": str(edges), "nodes": str(nodes) if nodes is not None else None, "id_type": id_type}
            else:
                vocabulary = Path(vocabulary)
                concept_map = str(vocabulary / "CONCEPT.csv")
                raw = {"concept_map": concept_map, "relationship_file_path": str(vocabulary / "CONCEPT_RELATIONSHIP.csv")}
                policy.update(vocabulary_id=vocabulary_id, concept_policy=concept_policy, relationship_id=relationship_id,
                              relationship_direction=relationship_direction, snomed_concepts=snomed_concepts)
            options = replace(first, **raw, **policy, concept_id_file=str(concept_ids) if concept_ids is not None else None)
            graph = output / "taxonomy.pkl"
            if graph.is_symlink() or (graph.exists() and not graph.is_file()):
                raise ValueError(f"Panel taxonomy cache path is not a regular file: {graph}")
            had_taxonomy = graph.exists() or graph.is_symlink()
            cached_graph = graph_for_run(options, graph)
            if not had_taxonomy:
                created_taxonomy = graph
            try:
                _prevalidate_graph_and_aux(cached_graph, label_src=graph)
            except BaseException:
                if created_taxonomy is not None:
                    created_taxonomy.unlink(missing_ok=True)
                raise
            extraction, inputs = cached_graph.extraction, cached_graph.source_inputs
            del cached_graph
        graph = Path(graph)
        identity = {"template_sha256": template_sha, "graph_sha256": file_sha(graph), "package_version": version("context")}
        if root is not None:
            identity["root_node_label"] = resolved_root
        if extra_relationships is not None:
            identity["extra_relationships_sha256"] = file_sha(extra_relationships)
        if synonyms_file is not None:
            identity["synonyms_file_sha256"] = file_sha(synonyms_file)
        if inputs is not None:
            identity["vocabulary_inputs" if vocabulary is not None else "table_inputs"] = inputs
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if key.exists():
            try:
                existing_sig = key.read_text()
            except (OSError, UnicodeDecodeError) as error:
                if created_taxonomy is not None:
                    created_taxonomy.unlink(missing_ok=True)
                raise ValueError(f"Could not read panel identity {key}: {error}") from error
            if existing_sig != signature:
                if created_taxonomy is not None:
                    created_taxonomy.unlink(missing_ok=True)
                raise ValueError("This directory belongs to a different panel, graph or package version")
        wrote_new_identity = not key.exists()
        preexisting_arms = {n for n in arms if (output / n).exists()}
        _write_text(key, signature)
        result = {**identity, "settings": spec, "representations": [], "controls": []}
        if extraction is not None:
            result["taxonomy"] = extraction
        split = None
        try:
            for name, args in arms.items():
                opts = replace(args, graph_file=str(graph), output_directory=str(output), experiment_id=name, resume=True,
                               concept_map=concept_map if args.write_tsv else None,
                               extra_relationships=str(extra_relationships) if extra_relationships is not None else args.extra_relationships,
                               synonyms_file=str(synonyms_file) if synonyms_file is not None else args.synonyms_file, **policy)
                train(opts)
                geom_req = normalize_geometry(opts.geometry)
                geometries = ("euclidean", "hyperbolic") if geom_req == "both" else (geom_req,)
                for geometry in geometries:
                    folder = output_folder(opts, geometry)
                    fit_path = folder / "training.json"
                    if not fit_path.is_file():
                        raise ValueError(f"Training summary is not a regular file: {fit_path}")
                    try:
                        fit = json.loads(fit_path.read_text())
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise ValueError(f"Corrupt training summary {fit_path}: {error}") from error
                    if (
                        not isinstance(fit, dict)
                        or "graph_sha256" not in fit
                        or "nodes" not in fit
                        or not isinstance(fit.get("output_sha256"), dict)
                        or "embedding.pt" not in fit["output_sha256"]
                        or (opts.validation_fraction and "split_sha256" not in fit)
                    ):
                        raise ValueError(f"Malformed training summary {fit_path}: missing required keys")
                    if fit["graph_sha256"] != identity["graph_sha256"]:
                        raise ValueError("The input graph changed during preparation")
                    if opts.validation_fraction:
                        if split is not None and fit["split_sha256"] != split:
                            raise ValueError("Training, validation or test partitions differ across arms")
                        split = fit["split_sha256"]
                    source = folder / "embedding.pt"
                    source_sha = fit["output_sha256"]["embedding.pt"]
                    result["representations"].append({"arm": name, "method": opts.training_method, "geometry": geometry,
                             "nodes": fit["nodes"], "dimensions": opts.embedding_dim, "split_sha256": fit.get("split_sha256"),
                             "path": str(source.relative_to(output)), "sha256": source_sha})
                    for control in spec.get("permutations", []):
                        if control["arm"] == name:
                            result["controls"].append(_permutation(source, output, graph, name, geometry, source_sha, control, opts.write_tsv))
        except BaseException:
            if wrote_new_identity and not result["representations"]:
                for n in arms:
                    arm_dir = output / n
                    if n not in preexisting_arms and arm_dir.is_dir():
                        has_artifacts = any(
                            p.is_file() and p.name != ".context.lock"
                            for p in arm_dir.rglob("*")
                        )
                        if not has_artifacts:
                            shutil.rmtree(arm_dir, ignore_errors=True)
                if not any((output / n).exists() for n in arms):
                    key.unlink(missing_ok=True)
                    if created_taxonomy is not None:
                        created_taxonomy.unlink(missing_ok=True)
            raise
        _write_text(output / "panel.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result


def main():
    parser = argparse.ArgumentParser(description="Prepare matched concept embeddings from one taxonomy.")
    parser.add_argument("--template", type=Path, help="Panel JSON. Defaults to the bundled nineteen-method template.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--edges", type=Path, help="Parent-child CSV or TSV")
    inputs.add_argument("--graph", type=Path, help="Trusted context graph pickle")
    inputs.add_argument("--vocabulary", type=Path, help="Directory containing CONCEPT.csv and CONCEPT_RELATIONSHIP.csv")
    parser.add_argument("--nodes", type=Path, help="Optional id and label table, including isolated nodes")
    parser.add_argument("--id-type", choices=("string", "integer"), default="string")
    parser.add_argument("--root", help="Optional root ID for all panel arms")
    parser.add_argument("--seeds", "--concept-ids", dest="concept_ids", type=Path, help="Seed table with id (edge tables) or conceptId (OMOP)")
    parser.add_argument("--vocabulary-id", help="OMOP vocabulary to select")
    parser.add_argument("--concept-policy", choices=("active", "standard"))
    parser.add_argument("--relationship-id", default="Is a")
    parser.add_argument("--relationship-direction", choices=("child_to_parent", "parent_to_child"), default="child_to_parent")
    parser.add_argument("--taxonomy-scope", choices=("all", "subtree", "seeds"))
    parser.add_argument("--snomed-concepts", choices=("active", "standard"))
    parser.add_argument("--extra-relationships", type=Path, help="Optional CSV/TSV of non-Is-a EL++ ontology triples")
    parser.add_argument("--synonyms-file", type=Path, help="Optional CSV/TSV of official concept names/synonyms")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the template without reading a graph")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(plan(args.template), indent=2))
    elif args.output is None or all(value is None for value in (args.graph, args.edges, args.vocabulary)):
        parser.error("Provide --output and one of --edges, --graph or --vocabulary")
    else:
        options = vars(args).copy()
        options.pop("dry_run")
        prepare(**options)


if __name__ == "__main__":
    main()
