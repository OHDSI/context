from dataclasses import dataclass
from typing import Literal

from simple_parsing import field


@dataclass
class Args:
    output_directory: str = "output"
    experiment_id: str = "exp_default"
    directed: bool = False
    hierarchy_file_path: str | None = None
    concept_id_file: str | None = field(default=None, alias="--seeds")
    model_file: str = "embedding-model.pt"
    save_top: int = 5
    epochs: int = 5000
    learning_rate: float = 0.003 * 2048
    burn_in: bool = True
    burn_in_lr_divisor: float = 10
    burn_in_epochs: int = 20
    batch_size: int = 4096
    embedding_dim: int = 3
    curvature: float = field(
        default=1.0, metadata={"help": "Magnitude of the negative sectional curvature for Poincaré / Lorentz models."}
    )
    compile: bool = False
    device: str = "cpu"
    negative_samples: int = 50
    optimizer: Literal["adam", "sgd"] = "sgd"
    early_stop_patience: int = 100
    lr_reduce_patience: int = 50
    lr_reduce_factor: float = 0.1
    eval_interval: int = 500
    graph_id: str = field(default="ancestral", metadata={"help": "Subgraph name, or 'full' for the entire graph."})
    root_node_label: str | int | None = field(default=None, alias="--root", help="Optional node ID to anchor. Text IDs keep leading zeros.")
    edges: str | None = field(default=None, metadata={"help": "CSV or TSV with parent and child columns."})
    nodes: str | None = field(default=None, metadata={"help": "Optional node table with id and optional label columns."})
    id_type: Literal["string", "integer"] = field(default="string", alias="--id-type")
    graph_file: str | None = None
    concept_map: str | None = None
    relationship_file_path: str | None = None
    geometry: Literal["poincare", "hyperbolic", "lorentz", "euclidean", "product", "both"] = field(
        default="hyperbolic",
        metadata={"help": "Independent embedding geometry: euclidean, poincare (alias: hyperbolic), lorentz, product, or both."},
    )
    geometry_param: list[str] = field(
        default_factory=list,
        action="extend",
        nargs="+",
        required=False,
        metadata={"help": "Optional repeatable geometry parameters as key=value (e.g. --geometry_param blocks=poincare:16@0.05,lorentz:32@0.05,euclidean:16)."},
    )
    seed: int = 1
    euclidean_root: Literal["fixed", "trainable"] = field(
        default="fixed", metadata={"help": "Training policy for the Euclidean root selected by --root_node_label."}
    )
    taxonomy_scope: str | None = field(default=None, alias="--taxonomy-scope", choices=("all", "subtree", "seeds"))
    vocabulary_id: str | None = field(default=None, alias="--vocabulary-id")
    relationship_id: str = field(default="Is a", alias="--relationship-id")
    relationship_direction: Literal["child_to_parent", "parent_to_child"] = field(default="child_to_parent", alias="--relationship-direction")
    concept_policy: str | None = field(default=None, alias="--concept-policy", choices=("standard", "active"))
    snomed_concepts: str | None = field(
        default=None, alias="--snomed-concepts",
        metadata={"help": "Legacy shortcut for the SNOMED OMOP vocabulary and concept policy."})
    eval_queries: int = field(default=256, metadata={"help": "Maximum fixed evaluation queries; zero ranks every eligible query."})
    query_seed: int = 2
    validation_fraction: float = field(default=0.0, metadata={"help": "Fraction each for validation and test edges; zero trains all edges."})
    split_seed: int = 1
    split_policy: Literal["random", "preserve_degrees"] = "random"
    retrieval_direction: Literal["observed", "parents", "children"] = "observed"
    resume: bool = field(default=False, metadata={"help": "Continue matching saved epoch state or reuse a completed fit."})
    checkpoint_interval: int = field(default=10, metadata={"help": "Main or burn-in epochs between durable recovery points, including epoch one."})
    sgd_updates: Literal["auto", "dense", "sparse"] = field(default="auto", metadata={"help": "Update touched rows for large sparse SGD batches on CPU or CUDA."})
    refit_from: str | None = field(default=None, metadata={"help": "Refit all edges using the selected run in this directory."})
    euclidean_distance_scale: float = field(default=1.0, metadata={"help": "Positive L2 multiplier in the Euclidean objective."})
    write_tsv: bool = field(default=True, metadata={"help": "Write projector TSV files alongside the ID-keyed tensor export."})
    threads: int | None = field(default=None, metadata={"help": "CPU threads used by PyTorch during fitting."})
    keep_eval_models: bool = field(default=True, metadata={"help": "Retain checkpoints from every scored epoch in addition to the selected model."})
    training_method: Literal[
        # 13 Canonical Parent Methods (6 Families)
        "contrastive", "dual_context",
        "cones", "disks", "boxes", "order",
        "landmark",
        "walks",
        "svd", "laplacian", "diffusion",
        "autoencoder", "random",
        # Named Parameter Presets / Backward-Compatible Aliases
        "sampled", "transitive_sampled", "product_manifold",
        "entailment_cones", "hyperbolic_disk", "gumbel_boxes",
        "deepwalk", "node2vec",
        "adjacency_svd", "ic_tc_svd", "hope",
        "fastrp", "ancestor",
        "graph_autoencoder",
    ] = "sampled"
    param: list[str] = field(
        default_factory=list,
        action="extend",
        nargs="+",
        required=False,
        metadata={"help": "Consistent repeatable method sub-parameters as key=value (e.g. --param pairs=transitive --param temperature=0.25)."},
    )
    method_params: str | None = field(
        default=None,
        metadata={"help": "Optional JSON object of method sub-parameters (consistent across all methods)."},
    )
    list_methods: bool = field(
        default=False,
        metadata={"help": "Print the 4 independent geometries and hierarchical 6-family method catalog with sub-parameters, then exit."},
    )
    extra_relationships: str | None = field(
        default=None,
        metadata={"help": "Optional CSV/TSV of (source, relation, target) non-Is-a ontology axioms (EL++ roles)."},
    )
    synonyms_file: str | None = field(
        default=None,
        metadata={"help": "Optional CSV/TSV of (concept_id, text) official concept names/synonyms for lexical supervision."},
    )
    landmarks: int | None = field(default=None, metadata={"help": "Graph landmark budget. Default is max(64, 2 × embedding dimension + 1), capped at the number of concepts."})
    landmark_edge_length: float | None = field(default=None, metadata={"help": "Target distance per training-graph hop. By default use one for Euclidean and an automatically bounded length for hyperbolic space."})
    diffusion_steps: int = 3
    degree_exponent: float = -0.5
    fastrp_identity_mix: float = field(default=0.0, metadata={"help": "Optional hop-0 concept identity residual in [0, 1] for FastRP to break leaf ties."})
    ancestor_decay: float = 0.5
    ancestor_mix: float = 0.5
    katz_beta: float = 0.1
    svd_iterations: int = 3
    spectral_tolerance: float = 1e-5
    spectral_iterations: int = 300
    walks_per_node: int = 4
    walk_length: int = 24
    walk_window: int = 5
    walk_epochs: int = 5
    walk_fresh_epochs: bool = field(default=False, metadata={"help": "Reseed walk generation per epoch (checkpoint-safe) instead of repeating one fixed walk corpus."})
    walk_negatives: int = 5
    return_p: float = 1.0
    inout_q: float | None = None
    gae_hidden: int = 32
    gae_epochs: int = 50
    gae_lr: float = 0.01
    gae_edge_budget: int = 32768
    gae_negatives: int = 1
    transitive_samples_per_epoch: int | None = field(default=None, metadata={"help": "Optional per-epoch cap on multi-hop transitive pairs."})
    cone_aperture: float = field(default=0.1, metadata={"help": "Aperture constant K in (0, 0.9) for hyperbolic entailment cones."})
    cone_margin: float = field(default=0.25, metadata={"help": "Negative angle-excess margin for hyperbolic entailment cones."})
    cone_distance_weight: float = field(default=0.15, metadata={"help": "Auxiliary hyperbolic distance weight during entailment cone optimization."})
    init_embedding: str | None = field(default=None, metadata={"help": "Optional hyperbolic embedding.pt path to warm-start entailment cones."})
    box_beta: float = field(default=0.05, metadata={"help": "Gumbel intersection temperature for smooth box embeddings."})
    box_temp: float = field(default=0.25, metadata={"help": "Softplus volume temperature for smooth box embeddings."})
