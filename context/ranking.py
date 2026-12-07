import argparse
import json

REFERENCE_BENCHMARK = {
    "taxonomy": "Active SNOMED CT Clinical finding DAG",
    "nodes": 140039,
    "direct_edges": 279043,
    "transitive_pairs": 3181015,
}

METHOD_CATALOG = (
    {
        "method": "dual_context",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "#1 overall single-vector taxonomy & multi-relational ontology embedding (Pure L1 1h-MRR 0.874, SP 0.841, Anc2-4 0.998; +EL++/synonyms OVR 0.919)",
        "avoid_when": "Graph contains cycles (requires a DAG) or zero-training closed-form speed (<3s) is mandatory (use ic_tc_svd)",
        "recommended_args": {"training_method": "dual_context", "geometry": "euclidean", "learning_rate": 0.025, "epochs": 40, "param": ["temperature=0.22", "stress_weight=1.2", "depth_weight=0.55"]},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.874, "hits10_1hop": 0.996, "sp_rho": 0.841, "depth_r": 0.902, "anc24_auroc": 0.998, "sib_auroc": 0.999, "mp_worst_rank": 6.0, "collision_frac": 0.0, "subsumption_vs_rev_auroc": 0.999},
        "scores": {"overall": 99, "local_1hop": 97, "global_metric": 95, "asymmetric_subsumption": 94, "multiparent_dag": 99, "low_dim": 96, "speed": 64},
    },
    {
        "method": "dual_context",
        "geometry": "lorentz",
        "tier": "recommended",
        "best_for": "#1 hyperbolic dual-context embedding with optional Lorentz disk radius (--param disk_weight=0.65) + 0% boundary saturation",
        "avoid_when": "Pure Euclidean linear probe readout is required without tangent projection",
        "recommended_args": {"training_method": "dual_context", "geometry": "lorentz", "curvature": 0.05, "learning_rate": 0.025, "epochs": 40, "param": ["disk_weight=0.65"]},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.846, "hits10_1hop": 0.992, "sp_rho": 0.848, "anc24_auroc": 0.999, "sib_auroc": 0.999, "mp_worst_rank": 8.0, "collision_frac": 0.0, "subsumption_vs_rev_auroc": 0.999},
        "scores": {"overall": 97, "local_1hop": 94, "global_metric": 96, "asymmetric_subsumption": 96, "multiparent_dag": 97, "low_dim": 95, "speed": 58},
    },
    {
        "method": "entailment_cones",
        "geometry": "lorentz",
        "tier": "recommended",
        "best_for": "MERU Lorentzian entailment cones (zero float32 ball-boundary saturation, SP 0.840, depth-r 0.917, Sub vs Rev 0.9997)",
        "avoid_when": "Downstream consumer explicitly expects Poincare ball coordinates (use geometry=hyperbolic instead)",
        "recommended_args": {"training_method": "entailment_cones", "geometry": "lorentz", "curvature": 0.05, "learning_rate": 0.015, "epochs": 40, "param": ["init_mode=landmark", "stress_weight=0.8"]},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.204, "hits10_1hop": 0.383, "sp_rho": 0.840, "depth_r": 0.917, "anc24_auroc": 0.969, "sib_auroc": 0.996, "mp_worst_rank": 181.5, "collision_frac": 0.0, "sat99_frac": 0.0, "subsumption_vs_rev_auroc": 0.9997, "subsumption_vs_non_anc_auroc": 0.9984},
        "scores": {"overall": 95, "local_1hop": 42, "global_metric": 93, "asymmetric_subsumption": 99, "multiparent_dag": 84, "low_dim": 90, "speed": 68},
    },
    {
        "method": "product_manifold",
        "geometry": "product",
        "tier": "recommended",
        "best_for": "Factorized Riemannian product manifold mixing arbitrary Poincare, Lorentz, and Euclidean subspaces (SP 0.849, depth-r 0.919)",
        "avoid_when": "Single homogeneous metric space is required by a downstream model",
        "recommended_args": {"training_method": "product_manifold", "geometry": "product", "learning_rate": 0.025, "epochs": 40, "geometry_param": ["blocks=lorentz@0.05,euclidean"]},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.650, "hits10_1hop": 0.915, "sp_rho": 0.849, "depth_r": 0.919, "anc24_auroc": 0.978, "sib_auroc": 0.997, "mp_worst_rank": 24.0, "collision_frac": 0.0, "subsumption_vs_rev_auroc": 0.999},
        "scores": {"overall": 94, "local_1hop": 84, "global_metric": 95, "asymmetric_subsumption": 95, "multiparent_dag": 93, "low_dim": 88, "speed": 66},
    },
    {
        "method": "hyperbolic_disk",
        "geometry": "lorentz",
        "tier": "recommended",
        "best_for": "Ball / Disk region embeddings (parent 'disks': Lorentz Suzuki ICML 2019, also supports poincare & euclidean ELEm; 1h-MRR 0.747, SP 0.836)",
        "avoid_when": "Fixed point-only coordinates without a trailing radius column are required",
        "recommended_args": {"training_method": "disks", "geometry": "lorentz", "curvature": 0.05, "learning_rate": 0.025, "epochs": 40},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.747, "hits10_1hop": 0.965, "sp_rho": 0.836, "anc24_auroc": 0.936, "sib_auroc": 0.999, "mp_worst_rank": 26.0, "collision_frac": 0.0, "subsumption_vs_rev_auroc": 0.9993, "subsumption_vs_non_anc_auroc": 0.9935},
        "scores": {"overall": 93, "local_1hop": 88, "global_metric": 92, "asymmetric_subsumption": 97, "multiparent_dag": 94, "low_dim": 86, "speed": 70},
    },
    {
        "method": "sampled",
        "geometry": "hyperbolic",
        "tier": "recommended",
        "best_for": "Best balanced all-round & #1 low-dim (d=16) single-vector taxonomy embedding",
        "avoid_when": "Curvature c=1.0 on deep DAGs (causes >65% float32 boundary saturation; use curvature=0.02-0.05)",
        "recommended_args": {"geometry": "hyperbolic", "curvature": 0.05, "directed": False, "optimizer": "adam", "learning_rate": 0.03},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.523, "hits10_1hop": 0.607, "sp_rho": 0.616, "anc24_auroc": 0.948, "sib_auroc": 1.000, "mp_worst_rank": 8.0, "collision_frac": 0.0, "sat99_frac": 0.0},
        "scores": {"overall": 95, "local_1hop": 85, "global_metric": 78, "asymmetric_subsumption": 62, "multiparent_dag": 92, "low_dim": 98, "speed": 45},
    },
    {
        "method": "transitive_sampled",
        "geometry": "hyperbolic",
        "tier": "recommended",
        "best_for": "Multi-hop ancestor preservation (Anc2-4 AUROC 0.999) with low-curvature Poincare geometry",
        "avoid_when": "Graph contains cycles (requires a DAG) or training budget is <2 minutes on CPU",
        "recommended_args": {"training_method": "transitive_sampled", "geometry": "hyperbolic", "curvature": 0.05, "learning_rate": 0.03, "epochs": 100},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.617, "hits10_1hop": 0.401, "sp_rho": 0.437, "anc24_auroc": 0.999, "sib_auroc": 0.996, "mp_worst_rank": 30.0, "collision_frac": 0.0, "sat99_frac": 0.0, "radial_dir_auroc": 0.961},
        "scores": {"overall": 93, "local_1hop": 80, "global_metric": 70, "asymmetric_subsumption": 78, "multiparent_dag": 88, "low_dim": 92, "speed": 55},
    },
    {
        "method": "gumbel_boxes",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "#1 exact directed subsumption (AUROC 1.000) & multi-parent box intersections",
        "avoid_when": "Downstream consumer strictly requires symmetric 1-hop kNN ranking without box scoring",
        "recommended_args": {"training_method": "gumbel_boxes", "geometry": "euclidean", "embedding_dim": 64, "learning_rate": 0.02, "epochs": 80},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.214, "hits10_1hop": 0.148, "sp_rho": 0.108, "anc24_auroc": 0.540, "sib_auroc": 0.969, "mp_worst_rank": 1021.5, "collision_frac": 0.0, "subsumption_vs_rev_auroc": 1.000, "subsumption_vs_non_anc_auroc": 0.9996, "direct_edge_smaller_box_frac": 1.000},
        "scores": {"overall": 92, "local_1hop": 38, "global_metric": 35, "asymmetric_subsumption": 100, "multiparent_dag": 100, "low_dim": 72, "speed": 72},
    },
    {
        "method": "entailment_cones",
        "geometry": "hyperbolic",
        "tier": "recommended",
        "best_for": "#1 single-vector Poincare ball coordinates with exact directed entailment cones (AUROC 0.99997)",
        "avoid_when": "You only need symmetric 1-hop nearest-neighbor recall (radial cone spreading lowers 1h-MRR)",
        "recommended_args": {"training_method": "entailment_cones", "geometry": "hyperbolic", "curvature": 0.05, "cone_aperture": 0.1, "learning_rate": 0.008, "epochs": 60},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.145, "hits10_1hop": 0.115, "sp_rho": 0.594, "anc24_auroc": 0.954, "sib_auroc": 0.991, "mp_worst_rank": 975.0, "collision_frac": 0.0, "sat99_frac": 0.0, "subsumption_vs_rev_auroc": 0.99996, "subsumption_vs_non_anc_auroc": 0.975, "direct_edge_child_farther_frac": 0.997},
        "scores": {"overall": 90, "local_1hop": 32, "global_metric": 76, "asymmetric_subsumption": 98, "multiparent_dag": 76, "low_dim": 88, "speed": 74},
    },
    {
        "method": "deepwalk",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "#1 CPU-only Euclidean local+global balance (use walk_fresh_epochs=True & threads>=4)",
        "avoid_when": "Gensim walks extra is unavailable or exact directed subsumption is required",
        "recommended_args": {"training_method": "deepwalk", "geometry": "euclidean", "walks_per_node": 16, "walk_epochs": 8, "walk_fresh_epochs": True},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.673, "hits10_1hop": 0.561, "sp_rho": 0.686, "anc24_auroc": 0.815, "sib_auroc": 0.981, "mp_worst_rank": 9.0, "collision_frac": 0.0},
        "scores": {"overall": 91, "local_1hop": 88, "global_metric": 82, "asymmetric_subsumption": 50, "multiparent_dag": 89, "low_dim": 78, "speed": 62},
    },
    {
        "method": "transitive_sampled",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "High-precision Euclidean vectors that preserve multi-hop ancestors (Anc2-4 0.999) without SP collapse",
        "avoid_when": "Global hop-distance correlation >0.5 is critical (prefer hyperbolic or deepwalk/landmark)",
        "recommended_args": {"training_method": "transitive_sampled", "geometry": "euclidean", "learning_rate": 0.03, "epochs": 100},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.767, "hits10_1hop": 0.519, "sp_rho": 0.223, "anc24_auroc": 0.999, "sib_auroc": 0.998, "mp_worst_rank": 13.0, "collision_frac": 0.0, "radial_dir_auroc": 0.901},
        "scores": {"overall": 89, "local_1hop": 92, "global_metric": 52, "asymmetric_subsumption": 70, "multiparent_dag": 90, "low_dim": 74, "speed": 58},
    },
    {
        "method": "sampled",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "#1 1-hop local neighborhood & multi-parent precision (1h-MRR 0.900, MP-W 4.0) at d>=64",
        "avoid_when": "Global shortest-path preservation matters (SP-rho collapses to -0.041) or directed=True is set",
        "recommended_args": {"training_method": "sampled", "geometry": "euclidean", "directed": False, "optimizer": "adam", "learning_rate": 0.05},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.900, "hits10_1hop": 0.724, "sp_rho": -0.041, "anc24_auroc": 0.914, "sib_auroc": 0.999, "mp_worst_rank": 4.0, "collision_frac": 0.0},
        "scores": {"overall": 87, "local_1hop": 100, "global_metric": 20, "asymmetric_subsumption": 50, "multiparent_dag": 94, "low_dim": 70, "speed": 50},
    },
    {
        "method": "node2vec",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "Strong mid-dim (d=32) CPU Euclidean walk model with high ancestor & sibling cohesion",
        "avoid_when": "Long-range global shortest-path fidelity is the primary objective (prefer deepwalk or landmark)",
        "recommended_args": {"training_method": "node2vec", "geometry": "euclidean", "inout_q": 1.0, "walk_negatives": 25, "walk_fresh_epochs": True},
        "reference_metrics": {"dim": 32, "mrr_1hop": 0.685, "hits10_1hop": 0.593, "sp_rho": 0.286, "sp_rho_fresh_epochs": 0.315, "anc24_auroc": 0.965, "sib_auroc": 1.000, "mp_worst_rank": 9.0, "collision_frac": 0.0},
        "scores": {"overall": 85, "local_1hop": 89, "global_metric": 58, "asymmetric_subsumption": 50, "multiparent_dag": 89, "low_dim": 82, "speed": 52},
    },
    {
        "method": "landmark",
        "geometry": "hyperbolic",
        "tier": "situational",
        "best_for": "#1 global shortest-path metric (SP-rho 0.934, depth-r 0.871) in ~40s on CPU",
        "avoid_when": "Distinct vectors for sibling leaves are required (34% identical-parent leaf collision floor)",
        "recommended_args": {"training_method": "landmark", "geometry": "hyperbolic", "landmarks": 1024, "device": "cpu"},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.371, "hits10_1hop": 0.238, "sp_rho": 0.934, "anc24_auroc": 0.873, "sib_auroc": 0.974, "mp_worst_rank": 389.2, "collision_frac": 0.342, "sat99_frac": 0.0},
        "scores": {"overall": 76, "local_1hop": 52, "global_metric": 100, "asymmetric_subsumption": 58, "multiparent_dag": 55, "low_dim": 75, "speed": 85},
    },
    {
        "method": "landmark",
        "geometry": "lorentz",
        "tier": "recommended",
        "best_for": "#1 global shortest-path metric directly on Lorentz hyperboloid; add --param refine_epochs=30 (Hydra+: 1h-MRR 0.948, 0% collisions)",
        "avoid_when": "Pure closed-form mode (refine_epochs=0) without distinct sibling leaf separation (34% leaf tie floor)",
        "recommended_args": {"training_method": "landmark", "geometry": "lorentz", "landmarks": 1024, "device": "cpu", "param": ["refine_epochs=30"]},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.948, "mrr_1hop_unrefined": 0.371, "sp_rho": 0.779, "sp_rho_unrefined": 0.934, "anc24_auroc": 0.955, "sib_auroc": 0.996, "mp_worst_rank": 4.0, "collision_frac": 0.0, "sat99_frac": 0.0},
        "scores": {"overall": 86, "local_1hop": 98, "global_metric": 95, "asymmetric_subsumption": 62, "multiparent_dag": 96, "low_dim": 80, "speed": 85},
    },
    {
        "method": "ic_tc_svd",
        "geometry": "euclidean",
        "tier": "recommended",
        "best_for": "#1 closed-form deterministic spectral baseline (<2s CPU: Anc2-4 0.992, Sub vs Rev 0.999, SP 0.612, Probe-F1 0.881 at d=128)",
        "avoid_when": "1-hop kNN recall >0.5 is the main goal (prefer dual_context or deepwalk)",
        "recommended_args": {"training_method": "ic_tc_svd", "geometry": "euclidean", "param": ["ic_gamma=1.5", "ic_norm_scale=0.7"]},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.189, "hits10_1hop": 0.351, "sp_rho": 0.612, "anc24_auroc": 0.992, "sib_auroc": 0.992, "mp_worst_rank": 406.5, "collision_frac": 0.064, "subsumption_vs_rev_auroc": 0.9991, "subsumption_vs_non_anc_auroc": 0.9994},
        "scores": {"overall": 88, "local_1hop": 45, "global_metric": 78, "asymmetric_subsumption": 92, "multiparent_dag": 70, "low_dim": 80, "speed": 99},
    },
    {
        "method": "landmark",
        "geometry": "euclidean",
        "tier": "situational",
        "best_for": "#2 global shortest-path metric (SP-rho 0.859, Anc2-4 0.923) in ~40s on CPU",
        "avoid_when": "Distinct leaf vectors are required (same 34% identical-parent leaf collision floor)",
        "recommended_args": {"training_method": "landmark", "geometry": "euclidean", "landmarks": 1024, "device": "cpu"},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.332, "hits10_1hop": 0.236, "sp_rho": 0.859, "anc24_auroc": 0.923, "sib_auroc": 0.992, "mp_worst_rank": 193.8, "collision_frac": 0.342},
        "scores": {"overall": 74, "local_1hop": 48, "global_metric": 94, "asymmetric_subsumption": 50, "multiparent_dag": 60, "low_dim": 70, "speed": 85},
    },
    {
        "method": "fastrp",
        "geometry": "euclidean",
        "tier": "situational",
        "best_for": "#1 ultra-fast prototyping (1-2s CPU); set fastrp_identity_mix=0.25 for 0% leaf collisions",
        "avoid_when": "High-precision 1-hop or multi-hop hierarchy reconstruction is needed",
        "recommended_args": {"training_method": "fastrp", "geometry": "euclidean", "fastrp_identity_mix": 0.25, "diffusion_steps": 3},
        "reference_metrics": {"dim": 128, "mrr_1hop": 0.506, "hits10_1hop": 0.360, "sp_rho": 0.460, "anc24_auroc": 0.701, "sib_auroc": 0.857, "mp_worst_rank": 584.5, "collision_frac": 0.0},
        "scores": {"overall": 68, "local_1hop": 66, "global_metric": 66, "asymmetric_subsumption": 40, "multiparent_dag": 52, "low_dim": 50, "speed": 99},
    },
    {
        "method": "ancestor",
        "geometry": "euclidean",
        "tier": "situational",
        "best_for": "Instant (1.3s CPU) zero-collision multi-parent ancestor pooling with identity residual",
        "avoid_when": "Deep multi-hop metric fidelity beyond diffusion_steps is needed",
        "recommended_args": {"training_method": "ancestor", "geometry": "euclidean", "ancestor_mix": 0.5, "ancestor_decay": 0.5, "diffusion_steps": 3},
        "reference_metrics": {"dim": 128, "mrr_1hop": 0.460, "hits10_1hop": 0.362, "sp_rho": 0.354, "anc24_auroc": 0.546, "sib_auroc": 0.988, "mp_worst_rank": 93.5, "collision_frac": 0.0},
        "scores": {"overall": 64, "local_1hop": 62, "global_metric": 55, "asymmetric_subsumption": 42, "multiparent_dag": 70, "low_dim": 48, "speed": 98},
    },
    {
        "method": "laplacian",
        "geometry": "euclidean",
        "tier": "situational",
        "best_for": "Smooth global spectral coordinates on medium graphs (~10s CPU at d=64)",
        "avoid_when": "Leaf collision avoidance or high local 1-hop precision matters (37.2% leaf collisions)",
        "recommended_args": {"training_method": "laplacian", "geometry": "euclidean", "spectral_iterations": 500},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.313, "hits10_1hop": 0.215, "sp_rho": 0.555, "anc24_auroc": 0.763, "sib_auroc": 0.915, "mp_worst_rank": 886.0, "collision_frac": 0.372},
        "scores": {"overall": 56, "local_1hop": 42, "global_metric": 72, "asymmetric_subsumption": 40, "multiparent_dag": 40, "low_dim": 52, "speed": 90},
    },
    {
        "method": "order",
        "geometry": "euclidean",
        "tier": "avoid_large_dag",
        "best_for": "Exact coordinate-wise partial order baseline (x_parent < x_child in every column, 3s CPU)",
        "avoid_when": "Metric distance, multi-hop ancestry or multi-parent recall is needed (use gumbel_boxes or entailment_cones)",
        "recommended_args": {"training_method": "order", "geometry": "euclidean"},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.737, "hits10_1hop": 0.369, "sp_rho": 0.223, "anc24_auroc": 0.547, "sib_auroc": 0.957, "mp_worst_rank": 1920.0, "collision_frac": 0.0},
        "scores": {"overall": 44, "local_1hop": 60, "global_metric": 40, "asymmetric_subsumption": 65, "multiparent_dag": 30, "low_dim": 35, "speed": 96},
    },
    {
        "method": "graph_autoencoder",
        "geometry": "euclidean",
        "tier": "avoid_large_dag",
        "best_for": "Baseline comparison for featureless 2-layer GCN autoencoders on small graphs",
        "avoid_when": "Large sparse taxonomies (global SP=-0.174, Anc2-4=0.251, MP-W=51,576 even at 600 full-edge epochs)",
        "recommended_args": {"training_method": "graph_autoencoder", "geometry": "euclidean"},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.553, "hits10_1hop": 0.386, "sp_rho": -0.174, "anc24_auroc": 0.251, "sib_auroc": 0.930, "mp_worst_rank": 51576.0, "collision_frac": 0.0},
        "scores": {"overall": 30, "local_1hop": 56, "global_metric": 10, "asymmetric_subsumption": 20, "multiparent_dag": 15, "low_dim": 25, "speed": 65},
    },
    {
        "method": "hope",
        "geometry": "euclidean",
        "tier": "avoid_large_dag",
        "best_for": "Small shallow DAG directed Katz proximity baseline",
        "avoid_when": "Deep 100k+ taxonomies (severe spectral collapse: MRR=0.008, SP=-0.483, Anc2-4=0.327)",
        "recommended_args": {"training_method": "hope", "geometry": "euclidean", "katz_beta": 0.1},
        "reference_metrics": {"dim": 32, "mrr_1hop": 0.008, "hits10_1hop": 0.004, "sp_rho": -0.483, "anc24_auroc": 0.327, "sib_auroc": 0.682, "mp_worst_rank": 119606.5, "collision_frac": 0.307},
        "scores": {"overall": 12, "local_1hop": 5, "global_metric": 5, "asymmetric_subsumption": 25, "multiparent_dag": 5, "low_dim": 10, "speed": 97},
    },
    {
        "method": "adjacency_svd",
        "geometry": "euclidean",
        "tier": "avoid_large_dag",
        "best_for": "Small dense graph spectral baseline",
        "avoid_when": "Large sparse taxonomies (hub-dominated collapse: MRR=0.002, SP=-0.472, Anc2-4=0.344)",
        "recommended_args": {"training_method": "adjacency_svd", "geometry": "euclidean"},
        "reference_metrics": {"dim": 16, "mrr_1hop": 0.002, "hits10_1hop": 0.001, "sp_rho": -0.472, "anc24_auroc": 0.344, "sib_auroc": 0.677, "mp_worst_rank": 120620.0, "collision_frac": 0.284},
        "scores": {"overall": 10, "local_1hop": 3, "global_metric": 5, "asymmetric_subsumption": 10, "multiparent_dag": 5, "low_dim": 10, "speed": 98},
    },
    {
        "method": "random",
        "geometry": "euclidean",
        "tier": "control",
        "best_for": "Mandatory null identity control (verifies downstream models benefit from taxonomy geometry)",
        "avoid_when": "Expected to encode any hierarchy signal (intentionally edge-independent)",
        "recommended_args": {"training_method": "random", "geometry": "euclidean"},
        "reference_metrics": {"dim": 64, "mrr_1hop": 0.000, "hits10_1hop": 0.000, "sp_rho": -0.013, "anc24_auroc": 0.513, "sib_auroc": 0.515, "mp_worst_rank": 107536.5, "collision_frac": 0.0},
        "scores": {"overall": 1, "local_1hop": 1, "global_metric": 1, "asymmetric_subsumption": 1, "multiparent_dag": 1, "low_dim": 1, "speed": 100},
    },
)

CRITERIA = ("overall", "local_1hop", "global_metric", "asymmetric_subsumption", "multiparent_dag", "low_dim", "speed")


def rank_methods(criterion: str = "overall", *, include_controls: bool = True) -> list[dict]:
    """Return all method-geometry pairs ranked descending by score for `criterion`, annotated with family, parent method, and paper references."""
    from context.args import Args
    from context.methods import method_references, resolve_method_config, resolve_method_spec

    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion {criterion!r}; choose from {', '.join(CRITERIA)}")
    rows = []
    for row in METHOD_CATALOG:
        if not include_controls and row["tier"] == "control":
            continue
        spec, _ = resolve_method_spec(row["method"])
        rec_args = Args(**row["recommended_args"])
        rec_cfg = resolve_method_config(rec_args, validate=False)
        enriched = dict(row)
        enriched["family"] = spec.family
        enriched["parent_method"] = spec.name
        enriched["references"] = [
            r.to_dict() for r in method_references(row["method"], row["geometry"], config=rec_cfg)
        ]
        rows.append(enriched)
    rows.sort(key=lambda r: (-r["scores"][criterion], -r["scores"]["overall"], r["method"], r["geometry"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def recommend_method(criterion: str = "overall") -> dict:
    """Return the top-ranked non-control method for `criterion`."""
    return rank_methods(criterion, include_controls=False)[0]


def format_ranking_table(criterion: str = "overall") -> str:
    """Format a compact plain-text ranked method selection table."""
    rows = rank_methods(criterion)
    lines = [
        f"OHDSI/context Method Ranking (criterion: {criterion}; reference: {REFERENCE_BENCHMARK['nodes']:,}-node DAG)",
        f"{'#':>2}  {'Method':20s} {'Parent':13s} {'Geometry':10s} {'Tier':15s} {'Score':>5}  Best for",
        "-" * 120,
    ]
    for r in rows:
        lines.append(
            f"{r['rank']:2d}  {r['method']:20s} {r['parent_method']:13s} {r['geometry']:10s} {r['tier']:15s} {r['scores'][criterion]:5d}  {r['best_for']}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Rank OHDSI/context taxonomy embedding methods by use case.")
    parser.add_argument("--criterion", choices=CRITERIA, default="overall")
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args()
    if args.as_json:
        print(json.dumps(rank_methods(args.criterion), indent=2))
    else:
        print(format_ranking_table(args.criterion))


if __name__ == "__main__":
    main()
