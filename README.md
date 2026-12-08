# OHDSI/context

Train node embeddings from a parent–child taxonomy or multi-relational ontology using a clean orthogonal design separating **4 independent geometries** (`--geometry`) from **6 method families → 13 canonical parent methods** (`--training_method`, plus all 14 named parameter presets / legacy aliases). Every method uses ONE consistent sub-parameter syntax: repeatable `--param key=value` or `--method_params '{"key": value}'`, while all legacy flat CLI flags remain 100% backward-compatible.

Run `python -m context --list_methods` to print the 4 independent geometries and the full 3-level hierarchy (`Family → Parent Method → Sub-Parameters & Presets`). Run `python -m context.ranking` to inspect empirical rankings and guidance for each use case. The default remains `sampled` (the 1-hop preset of `contrastive`) in the Poincaré ball (`--geometry poincare` / `hyperbolic`).

For all non-walk methods, `context` implements the algorithm using NumPy, SciPy, rustworkx or PyTorch (with HyPLL for Riemannian Poincaré optimization). For random-walk methods (`walks`, presets `deepwalk` / `node2vec`, and `OWL2Vec*` when extra relationships/synonyms are supplied), `context` generates the walks and Gensim’s `Word2Vec` trains Skip-Gram. Install the optional `walks` extra with `uv sync --frozen --extra walks` to enable walk-based training.

[Orthogonal geometries & method hierarchy](#orthogonal-geometries-and-method-hierarchy) · [Method selection & ranking](#which-method-should-i-use) · [SOTA & multi-relational methods](#sota-dag-and-multi-relational-methods) · [Package workflow](#package-overview) · [Python class diagram](#core-python-classes) · [References](#references)

## Orthogonal geometries and method hierarchy

### Axis 1: 4 Independent Geometries (`--geometry`, optional `--geometry_param`)

| Geometry | Mathematical Space | Distance / Key Property | Origin / Reference |
| --- | --- | --- | --- |
| `euclidean` | Flat $\mathbb{R}^d$ | Straight-line L2 norm; directly ready for linear probes, trees, and MLPs. | Classical flat metric space |
| `poincare` *(alias: `hyperbolic`)* | Poincaré ball $\mathbb{B}_c^d$ (`\|\|x\|\| < 1/sqrt(c)`) | Classic hyperbolic model; directly compatible with `HyPLL` and `PoincareEmbeddings`. | [Nickel & Kiela (NeurIPS 2017)](https://arxiv.org/abs/1705.08039) |
| `lorentz` | Lorentz hyperboloid $\mathcal{L}_c^d$ | Exact isometry of `poincare` in unbounded coordinates (zero float32 boundary clamping). | [Nickel & Kiela (ICML 2018)](https://arxiv.org/abs/1806.03417) |
| `product` | Mixed-curvature $\mathcal{M}_1 \times \mathcal{M}_2 \times \dots$ | Combines any mix of `euclidean`, `poincare`, and `lorentz` blocks via `--geometry_param blocks=poincare:16@0.05,lorentz:32@0.05,euclidean:16`. | [Gu et al. (ICLR 2019)](https://openreview.net/forum?id=HJxeWnCcF7) |

### Axis 2: 6 Families → 13 Canonical Parent Methods → Parameter Variations & Presets

| Family | Parent Method | Parameter Variations (`--param`) & Named Presets | Compatible Geometries | Origin / Reference |
| --- | --- | --- | --- | --- |
| **1. Contrastive / Metric** | `contrastive` | `pairs=direct` (`sampled`), `pairs=transitive` (`transitive_sampled`, `product_manifold`), `hop_weighting=inverse`, `temperature`, `stress_weight`, `init_mode=landmark` | `euclidean`, `poincare`, `lorentz`, `product` | [Nickel & Kiela (2017)](https://arxiv.org/abs/1705.08039), [(2018)](https://arxiv.org/abs/1806.03417); [Gu et al. (2019)](https://openreview.net/forum?id=HJxeWnCcF7) |
| | `dual_context` | Pure L1, `+ --extra_relationships` (L2 EL++), `+ --synonyms_file` (Lexical), optional `disk_weight>0` | `euclidean`, `poincare`, `lorentz`, `product` | `OHDSI/context` composite: [Edera et al. (2022 · Anc2Vec)](https://doi.org/10.1093/bib/bbac003) + [Sánchez et al. (2011 · IC)](https://doi.org/10.1016/j.knosys.2010.10.001) + [Chen et al. (2021 · OWL2Vec*)](https://arxiv.org/abs/2009.14654) |
| **2. Asymmetric Regions & Order** | `cones` *(alias: `entailment_cones`)* | `poincare` = Ganea 2018 · `lorentz` = MERU 2023 · `aperture`, `margin`, `init_mode=landmark`, `stress_weight` | `poincare`, `lorentz` | [Ganea et al. (ICML 2018)](https://arxiv.org/abs/1804.01882); [Desai et al. (ICML 2023 · MERU)](https://arxiv.org/abs/2304.09172) |
| | `disks` *(alias: `hyperbolic_disk`)* | `euclidean` = ELEm balls · `poincare`/`lorentz` = Suzuki 2019 hyperbolic disks · `margin`, `stress_weight` | `euclidean`, `poincare`, `lorentz` | [Suzuki et al. (ICML 2019)](https://arxiv.org/abs/1902.04335); [Kulmanov et al. (IJCAI 2019 · ELEm)](https://arxiv.org/abs/1902.10499) |
| | `boxes` *(alias: `gumbel_boxes`)* | Dasgupta 2020 Gumbel boxes · `+ center_metric_weight` · `+ --extra_relationships` = `Box²EL`/`TransBox` | `euclidean` | [Dasgupta et al. (NeurIPS 2020)](https://arxiv.org/abs/2010.04831); [Jackermeier et al. (WWW 2024 · Box²EL)](https://arxiv.org/abs/2301.11118); [Yang et al. (WWW 2025 · TransBox)](https://arxiv.org/abs/2410.14571) |
| | `order` | `mode=linext` (topological sorts) · `mode=vendrov` (learned Vendrov ICLR 2016 cones) | `euclidean` | [Dushnik & Miller (1941)](https://doi.org/10.2307/2371374); [Vendrov et al. (ICLR 2016)](https://arxiv.org/abs/1511.06361) |
| **3. Landmark Projection** | `landmark` | `refine_epochs=0` (LMDS / `L-Hydra`) · `refine_epochs>0` (`Hydra+` local contrastive+stress refinement) | `euclidean`, `poincare`, `lorentz`, `product` | [de Silva & Tenenbaum (2004 · LMDS)](https://graphics.stanford.edu/courses/cs468-05-winter/Papers/Landmarks/Silva_landmarks5.pdf); [Keller-Ressel & Nargang (2020 · Hydra)](https://doi.org/10.1093/comnet/cnaa002), [(2022 · L-Hydra)](https://arxiv.org/abs/2207.06775) |
| **4. Random Walks** | `walks` | `p=1,q=1` (`deepwalk`) · `p,q` (`node2vec`) · `degree_penalty`, `subsample` · `+ --extra_relationships / --synonyms_file` (`OWL2Vec*`) | `euclidean` | [Perozzi et al. (KDD 2014 · DeepWalk)](https://arxiv.org/abs/1403.6652); [Grover & Leskovec (KDD 2016 · node2vec)](https://arxiv.org/abs/1607.00653); [Chen et al. (ML 2021 · OWL2Vec*)](https://arxiv.org/abs/2009.14654) |
| **5. Spectral & Diffusion** | `svd` | `matrix=ic_tc` (`ic_tc_svd`) · `matrix=adjacency` (`adjacency_svd`, `normalize=false\|true`) · `matrix=katz` (`hope`) · `matrix=ppr` (`strap_ppr`) | `euclidean` | [Halko et al. (2011 · rSVD)](https://arxiv.org/abs/0909.4061); [Sánchez et al. (2011 · IC)](https://doi.org/10.1016/j.knosys.2010.10.001) (`ic_tc_svd` composite); [Ou et al. (KDD 2016 · HOPE)](https://doi.org/10.1145/2939672.2939751); [Yin & Wei (KDD 2019 · STRAP)](https://arxiv.org/abs/1905.07245) |
| | `laplacian` | Laplacian Eigenmaps (`tolerance`, `iterations`) | `euclidean` | [Belkin & Niyogi (NeurIPS 2001 / Neural Comput. 2003)](https://doi.org/10.1162/089976603321780317) |
| | `diffusion` | `mode=fastrp` (`fastrp`, `hop_weighting=uniform\|geometric`) · `mode=ancestor` (`ancestor`, `mix`, `decay`) | `euclidean` | [Chen et al. (CIKM 2019 · FastRP)](https://arxiv.org/abs/1908.11512); `ancestor` is an `OHDSI/context` baseline |
| **6. Neural GAE & Control** | `autoencoder` *(alias: `graph_autoencoder`)* | `decoder=dot` (2-layer GCN) · `decoder=cosine_infonce` (APPNP residual + Cosine InfoNCE) | `euclidean` | [Kipf & Welling (NeurIPS 2016W · GAE)](https://arxiv.org/abs/1611.07308); [Klicpera et al. (ICLR 2019 · APPNP)](https://arxiv.org/abs/1810.05997) |
| | `random` | Seeded Gaussian concept-ID null control | `euclidean` | `OHDSI/context` edge-independent null control |

```sh
# Print the 4 geometries and 6-family hierarchical catalog with all --param defaults
uv run --frozen python -m context --list_methods

# Same parent method (`contrastive`) across ANY of the 4 independent geometries!
uv run --frozen python -m context --edges edges.csv --training_method contrastive --geometry poincare --param pairs=transitive
uv run --frozen python -m context --edges edges.csv --training_method contrastive --geometry lorentz  --param pairs=transitive --param hop_weighting=inverse
uv run --frozen python -m context --edges edges.csv --training_method contrastive --geometry product \
  --embedding_dim 64 --geometry_param blocks=poincare:16@0.05,lorentz:32@0.05,euclidean:16 --param pairs=transitive

# Disk/Ball containment (`disks`) across Euclidean (ELEm), Poincaré, or Lorentz (Suzuki 2019)!
uv run --frozen python -m context --edges edges.csv --training_method disks --geometry lorentz --curvature 0.05 --embedding_dim 64 --learning_rate 0.025
uv run --frozen python -m context --edges edges.csv --training_method disks --geometry euclidean --embedding_dim 64 --learning_rate 0.025

# Dual-Context Metric-Hierarchy (#1 all-rounder) with optional EL++ relations & synonyms
uv run --frozen python -m context --edges edges.csv --training_method dual_context --geometry euclidean \
  --embedding_dim 64 --learning_rate 0.025 --epochs 40 \
  --param temperature=0.22 --param stress_weight=1.2 --param depth_weight=0.55
```

All four geometries export via the same `embedding.pt` + SHA-256 `embedding.json` contract, which automatically records `parent_method`, `method_family`, `method_params`, `references`, `effective_rank` (Roy & Vetterli 2007), and `exact_collision_frac`. Query references programmatically via `context.methods.method_references(method, geometry)`. Convert any geometry (including Poincaré, Lorentz, Product, or Disk representations) into flat Euclidean feature vectors for downstream ML models via `context.export.to_linear_features(artifact)`.

## Which method should I use?

All 25 representative method–geometry combinations across all families are retained for completeness and benchmarked on a 140,039-node active SNOMED CT `Clinical finding` DAG (`279,043` direct edges, `3,181,015` transitive pairs). Run `uv run --frozen python -m context.ranking --criterion <overall|local_1hop|global_metric|asymmetric_subsumption|multiparent_dag|low_dim|speed>` to query scores programmatically via `context.ranking`.

| Rank | Method (Parent) | Geometry | Tier | Overall | Best for | Key caveat / sub-parameters |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | `dual_context` | `euclidean` | Recommended | 99 | #1 overall taxonomy & multi-relational ontology embedding (`1h-MRR 0.874, SP 0.841, Anc2–4 0.998`; `+EL++/synonyms` OVR `0.919`) | Requires a DAG; tune `--param temperature=0.22 --param stress_weight=1.2 --param depth_weight=0.55` |
| 2 | `dual_context` | `lorentz` | Recommended | 97 | #1 hyperbolic dual-context embedding with optional Lorentz disk radius (`1h-MRR 0.846, SP 0.848, Anc2–4 0.999`) | Enable disk radius via `--param disk_weight=0.65`; score with `context.sota.disk_subsumption_margin` |
| 3 | `entailment_cones` (`cones`) | `lorentz` | Recommended | 95 | MERU Lorentzian cones with zero float32 ball-boundary saturation (`SP 0.840, depth-r 0.917, Sub 0.9997`) | Use `--param init_mode=landmark --param stress_weight=0.8`; score with `lorentz_cone_energy` |
| 4 | `sampled` (`contrastive`) | `poincare` | Recommended | 95 | Best classic Poincaré ball single-vector embedding & strong at `d=16` | Use `--curvature 0.02`–`0.05` on deep DAGs & `--directed false`; optional `--param temperature=0.25` |
| 5 | `product_manifold` (`contrastive`) | `product` | Recommended | 94 | Mixed-curvature Riemannian product combining Poincaré, Lorentz, and Euclidean blocks (`SP 0.849, depth-r 0.919`) | Configure via `--geometry_param blocks=lorentz:32@0.05,euclidean:32` |
| 6 | `hyperbolic_disk` (`disks`) | `lorentz` | Recommended | 93 | Ball / Disk containment (`disks`: Lorentz Suzuki 2019, also `poincare` & `euclidean` ELEm; `1h-MRR 0.747, SP 0.836, Sub 0.9993`) | Score containment with `context.sota.disk_subsumption_margin(..., geometry=...)` |
| 7 | `transitive_sampled` (`contrastive`) | `poincare` | Recommended | 93 | Multi-hop ancestry (`Anc2–4 0.999`) in Poincaré ball (also `lorentz`, `euclidean`, `product`) | Supports `--param hop_weighting=inverse --param stress_weight=0.8 --param init_mode=landmark` |
| 8 | `gumbel_boxes` (`boxes`) | `euclidean` | Recommended | 92 | #1 exact directed subsumption (`AUROC 1.000`) & multi-parent intersections (`Box²EL` with `--extra_relationships`) | Even `embedding_dim`; tune `--param center_metric_weight=0.5 --param stress_weight=0.5` |
| 9 | `deepwalk` (`walks`) | `euclidean` | Recommended | 91 | #1 CPU-only Euclidean walk baseline (`SP 0.686`; `OWL2Vec*` with `--extra_relationships` / `--synonyms_file`) | Tune `--param degree_penalty=0.5 --param subsample=1e-4 --param fresh_epochs=true` |
| 10 | `entailment_cones` (`cones`) | `poincare` | Recommended | 90 | Classic Ganea ICML 2018 Poincaré ball entailment cones (`Sub 0.99996`) | Score with `context.sota.cone_energy`; optional `--param init_mode=landmark` |
| 11 | `transitive_sampled` (`contrastive`) | `euclidean` | Recommended | 89 | High-precision Euclidean (`1h-MRR 0.767`) + `Anc2–4 0.999` | Add `--param hop_weighting=inverse --param stress_weight=0.8` for strong global `SP-ρ` |
| 12 | `ic_tc_svd` (`svd`) | `euclidean` | Recommended | 88 | #1 deterministic closed-form spectral baseline (`1.7s` CPU: `Anc2–4 0.992, Sub 0.999, SP 0.612`) | Parent `svd --param matrix=ic_tc --param ic_gamma=1.5` |
| 13 | `sampled` (`contrastive`) | `euclidean` | Recommended | 87 | #1 1-hop local precision (`1h-MRR 0.900, MP-W 4.0`) at `d>=64` | Global `SP-ρ` collapses (`-0.041`) without `pairs=transitive` or `stress_weight>0` |
| 14 | `landmark` | `lorentz` | Recommended | 86 | #1 global shortest-path metric directly in Lorentz (`SP-ρ 0.934`); `Hydra+` with `--param refine_epochs=30` (`1h-MRR 0.948`, `0%` coll) | Pure mode (`refine_epochs=0`) has `34%` twin-leaf collisions; `refine_epochs>0` eliminates them |
| 15 | `node2vec` (`walks`) | `euclidean` | Recommended | 85 | Biased 2nd-order walks (`Anc2–4 0.965`; supports `OWL2Vec*` relations/synonyms) | Parent `walks --param inout_q=1.0 --param degree_penalty=0.5 --param fresh_epochs=true` |
| 16 | `landmark` | `poincare` | Situational | 76 | #1 global shortest-path metric in Poincaré ball (`SP-ρ 0.934`) in ~40s CPU | Same `34%` twin-leaf collision floor unless `--param refine_epochs=30` is enabled |
| 17 | `landmark` | `euclidean` | Situational | 74 | #2 global shortest-path metric in Euclidean (`SP-ρ 0.859`) in ~40s CPU | Same `34%` twin-leaf collision floor unless `--param refine_epochs=30` is enabled |
| 18 | `fastrp` (`diffusion`) | `euclidean` | Situational | 68 | Ultra-fast prototyping (`1–2s` CPU) | Parent `diffusion --param mode=fastrp --param identity_mix=0.25 --param hop_weighting=geometric` |
| 19 | `ancestor` (`diffusion`) | `euclidean` | Situational | 64 | Instant (`1.3s` CPU) zero-collision multi-parent pooling | Parent `diffusion --param mode=ancestor --param mix=0.5 --param decay=0.5` |
| 20 | `laplacian` | `euclidean` | Situational | 56 | Smooth global spectral coordinates (~10s CPU) | `37%` leaf collisions; tune `--param iterations=500 --param tolerance=1e-5` |
| 21 | `order` | `euclidean` | Avoid (default) | 44 | Exact coordinate-wise partial order (`mode=linext`) or learned Vendrov cones (`--param mode=vendrov`) | `mode=vendrov` learns smooth $\mathbb{R}_+^d$ partial-order cones on CPU/GPU |
| 22 | `graph_autoencoder` (`autoencoder`) | `euclidean` | Avoid (default) | 30 | Legacy 2-layer GCN (`decoder=dot`) or repaired APPNP residual + Cosine InfoNCE (`--param decoder=cosine_infonce`) | Default dot decoder collapses on large DAGs; use `--param decoder=cosine_infonce` |
| 23 | `hope` (`svd`) | `euclidean` | Avoid (default) | 12 | Directed Katz SVD (`matrix=katz`) or bounded forward/backward PPR (`--param matrix=ppr`) | Default Katz collapses on deep DAGs; `--param matrix=ppr` (`STRAP-PPR`) fixes rank collapse |
| 24 | `adjacency_svd` (`svd`) | `euclidean` | Avoid (default) | 10 | Raw adjacency SVD (`normalize=false`) or 2-hop normalized $D^{-1/2}AD^{-1/2}$ (`--param normalize=true`) | Raw `A` is hub-dominated; `--param normalize=true` repairs sparse taxonomies |
| 25 | `random` | `euclidean` | Control | 1 | Mandatory null identity control | Intentionally edge-independent |

## SOTA DAG and multi-relational methods

All DAG-native neural trainers support CPU, Apple MPS, and CUDA, and accept optional `--extra_relationships` (e.g., SNOMED EL++ role triples or OMOP `CONCEPT_RELATIONSHIP`) and `--synonyms_file` (`(concept_id, text)`) for multi-relational and lexical supervision:

- **`dual_context`**: Decoupled Dual-Context Metric-Hierarchy across all 4 geometries (`euclidean`, `poincare`, `lorentz`, `product`), optionally attaching disk radii via `--param disk_weight>0` and fusing `--extra_relationships` / `--synonyms_file`.
- **`contrastive`** (presets `sampled`, `transitive_sampled`, `product_manifold`): Nickel & Kiela (2017/2018) and Gu et al. (2019) distance learning across all 4 geometries (`pairs=direct|transitive`, `hop_weighting=inverse`, conformal Poincaré gradients, `stress_weight`, `init_mode=landmark`).
- **`cones`** (alias `entailment_cones`): Hyperbolic entailment cones in `poincare` (Ganea 2018, `cone_energy`) or `lorentz` (MERU 2023, `lorentz_cone_energy`).
- **`disks`** (alias `hyperbolic_disk`): Ball / Disk containment (`[center, radius]`, `representation_format="disk_center_plus_radius"`) in `euclidean` (ELEm), `poincare`, or `lorentz` (Suzuki 2019). Score inclusion with `context.sota.disk_subsumption_margin(parent, child, curvature, geometry=...)`.
- **`boxes`** (alias `gumbel_boxes`): Smooth Gumbel box embeddings (Dasgupta 2020) and `Box²EL`/`TransBox` existential role bumps when `--extra_relationships` is given.
- **`svd` (`matrix=ic_tc`)**: Deterministic closed-form Intrinsic Sánchez IC-weighted transitive-closure SVD (`<4s` CPU on 140k nodes).

For OMOP vocabularies stored in any SQL database (PostgreSQL, SQLite, DuckDB, SQLAlchemy, etc.), pass an open DB-API 2.0 or SQLAlchemy connection to `context.taxonomy.sql_omop_taxonomy(connection, vocabulary_id=..., schema=...)` to extract the active hierarchy directly from `concept` and `concept_relationship` without opening patient tables. For downstream controls, `context.controls.permute_embedding` accepts `observed_ids` and external `strata` maps.

## Compare embedding methods on the same taxonomy

Supply a CSV or TSV of direct parent–child links. For example, save the following as `edges.csv`.

```csv
parent,child
books,fiction
books,history
fiction,historical-fiction
history,historical-fiction
```

Run all nineteen methods (twenty-two representations) and four shuffled controls using Python 3.12 and the locked environment.

```sh
uv sync --frozen --extra walks
uv run --frozen --extra walks python -m context.panel --edges edges.csv --output output/taxonomy-panel
```

Both the single fitter and the panel accept this input. IDs are text by default, so `001` and `1` remain distinct. Set `--id-type integer` for integer tensor IDs. An optional `--nodes nodes.csv` table with an `id` column and optional `label` includes isolated nodes and supplies display names for TSV export. A taxonomy can have multiple roots and nodes with multiple parents. Direct links must form an acyclic graph.

By default the panel fits all edges, uses undirected neighbors for sampled ranking and leaves the origin unconstrained. Directional methods still use the supplied parent–child orientation. Use `--root books` to anchor a named node. Add `--taxonomy-scope subtree` to select its descendants. With `--seeds seeds.csv` (column `id`), all ancestors of each covered seed are included. Supplying a root with seeds restricts paths to that root. A saved graph can also be opened with `--graph graph.pkl`.

The output `panel.json` records input hashes, settings and the path and checksum of each embedding. Repeating the command reuses completed fits and controls and continues eligible checkpoints. The sampled method requires at least one observed edge with an eligible negative. Individual methods can be run on smaller graphs where their objectives are defined.

To customize the comparison, run `python -m context.panel --dry-run > settings.json` and edit the template. A positive `validation_fraction` reserves edges for validation and test. A strict tree has no redundant parent edges for a degree-preserving split. Use the default all-edge fit or choose an explicit random split when testing prediction of missing tree edges.

For custom panels, every scored arm must use the same retrieval direction and query limit. Sampled queries also require the same `query_seed`. Set `eval_queries` to zero to score every eligible concept.

## Train both geometries on one graph

Fit the two geometries to the same edges and anchor the example's `books` node.

```sh
uv run --frozen python -m context --geometry both --edges edges.csv \
  --root books --output_directory output --experiment_id taxonomy \
  --embedding_dim 16 --optimizer adam --learning_rate 0.01 --seed 7
```

The dimension and learning rate illustrate the interface. Select them for the intended graph and task. Use `--geometry euclidean` or `--geometry hyperbolic` for a single fit. `--device mps` uses Apple Silicon and `--device cuda` selects an available NVIDIA GPU. Run `python -m context --help` for burn-in, early stopping, reconstruction frequency and checkpoint options.

| Setting | Euclidean | Hyperbolic |
| --- | --- | --- |
| Coordinates | Unconstrained real vectors | Open ball of radius `1/sqrt(c)` |
| Distance | L2 norm | Poincaré geodesic with sectional curvature `-c` |
| Updates | PyTorch SGD or Adam | hypll Riemannian SGD or Adam |
| Output for experiment `taxonomy` | `output/taxonomy/euclidean/` | `output/taxonomy/` (original location) |

With the default sampled trainer, `both` builds or loads one graph, resolves labels once, and fits each geometry using the same shuffled positive edges and negative draws at corresponding epochs. By default both anchor the designated root at zero. Euclidean vectors are learned directly. The curvature option applies to the Poincaré fit.

### Euclidean root placement

A named root anchors the coordinates. The subtree and seed extraction options also use it to select descendants. Use `--euclidean_root trainable` to fit its Euclidean vector along with the other concept vectors. Both policies start the root at zero. On PyTorch 2.5.1 the Apple MPS backend needs an explicit gradient mask to keep a fixed root there. The Poincaré fit in `--geometry both` keeps its named root anchored. Trainable-root Euclidean outputs go in `euclidean/trainable-root/`, so both Euclidean fits can share an experiment and graph.

For a Euclidean artifact with a named root, `vectors - vectors[artifact["graph_root_index"]]` places it at the origin after training and preserves all L2 distances up to rounding. `graph_root_index` identifies the named node. The existing `root_index` field identifies a frozen row and is null for a trainable root. Apply a chosen coordinate convention consistently when training and using a downstream model that consumes raw vectors. Parent–child direction is available from the graph.

## Fit from landmark distances

Use this option when you want the coordinates to reflect how many taxonomy steps separate concepts. Each landmark measures shortest-path distance to every concept, including paths through any of a concept’s parents. Euclidean landmark multidimensional scaling and hyperbolic L-hydra project those measurements into vectors. They use spectral factorization and require no negative samples or training epochs. [Euclidean landmark MDS](https://graphics.stanford.edu/courses/cs468-05-winter/Papers/Landmarks/Silva_landmarks5.pdf) · [Hyperbolic L-hydra](https://arxiv.org/abs/2207.06775)

```sh
uv run --frozen python -m context --graph_file graph.pkl --graph_id ancestral \
  --training_method landmark --geometry both \
  --embedding_dim 16 --landmarks 64 --device cpu --seed 41 \
  --output_directory output --experiment_id taxonomy --eval_interval 0
```

The Poincaré table goes to `output/taxonomy/landmark/embedding.pt` and the Euclidean table to `output/taxonomy/landmark/euclidean/embedding.pt`. Use `--training_method sampled` for the original neighbor-ranking objective. The two trainers can share the graph and experiment directory. Epochs, negatives, optimizer and burn-in apply to sampled training. For landmark fitting, a positive `eval_interval` requests one retrieval evaluation. Both geometries reuse the same CPU shortest paths when requested together. Completed geometries can be reused with `--resume true`. An interrupted distance calculation starts again, and a fully staged export can finish publication without recomputing.

- **Graph and direction.** Fitting uses undirected hop distance on training links. It captures proximity. Parent and child retrieval can still be scored separately on held-out directed links. For a disconnected forest, a temporary hub connects one representative per weak component, with preference for its named root or an in-degree-zero node. The hub adds two hops between component representatives and preserves all original within-component distances. Between-component distances follow this convention. The hub has no exported row.
- **Origins and units.** The Poincaré fit moves the named root to the origin by an isometry. Euclidean fitting uses translation with `--euclidean_root fixed` and landmark-centered coordinates with `--euclidean_root trainable`. The default target is one unit per hop in Euclidean space. For Poincaré the default is `6 / (sqrt(curvature) × maximum landmark hops)`, which preserves curvature invariance and limits the numerical range of the hyperbolic cosine. Override with a positive `--landmark_edge_length`. The actual length and effective curvature are saved.
- **Resolution.** The first landmark is the named root when supplied. Farthest-point selection covers the graph, with ties resolved by the seed. The default budget is the smaller of the concept count and `max(64, 2 × embedding_dim + 1)`. More landmarks can distinguish additional branches. Identical landmark-distance profiles produce identical coordinates. The receipt records unique profiles, distinct exported vectors, the number of concepts sharing a vector, the largest such group and the effective spectral dimension. Rank-deficient graphs are zero-padded to retain the requested export width. Eigenvector orientation can vary with the numerical libraries.
- **Scale and evaluation.** With *N* nodes and *L* landmarks the hop table holds *N × L* 32-bit integers. Only the *L × L* landmark matrix is factorized. Use `--write_tsv false` for tensor-only transfer. A validation split is applied before forming any landmark distances or links across components. Reciprocal edges are assigned to the same fold. Use the existing validation/refit workflow below to select the geometry and budget and then refit on all edges.

## Euclidean methods and assignment controls

Select `--geometry euclidean --device cpu` and one of the following values for `--training_method`. All methods use the same graph input, fixed or free Euclidean origin, content-checked export and graph-only holdout/refit interface. Vectors for each method are saved in `output/<experiment>/<method>/euclidean/embedding.pt`. The graph stores parent-to-child links. HOPE, ancestor pooling and topological order use that orientation.

| Method | Coordinates and controls | Limitation to inspect |
| --- | --- | --- |
| `random` | Seeded Gaussian vectors for each concept ID. For a fixed concept set these are independent of the edges. | A reference for what the downstream architecture can learn from code identity alone. |
| `adjacency_svd` | Left singular vectors of the undirected adjacency, scaled by square roots of the singular values. | Nodes with identical neighborhoods can coincide. Common hubs influence the leading axes. |
| `laplacian` | Laplacian Eigenmaps, solving the degree-weighted graph eigenproblem. Nonconstant modes encourage smooth variation over direct links. | Isolates have zero native coordinates. Between-component placement is unconstrained. Small spectral gaps can slow convergence. Inspect the recorded eigen residual and tune `--spectral_iterations` and `--spectral_tolerance`. |
| `fastrp` | FastRP with a sparse ternary projection (density 1/3), degree weighting and equal weights for walk powers 1 through `--diffusion_steps`. Tune `--degree_exponent`. | Longer walks smooth local differences. Sparse projections can yield ties in small dimensions. |
| `ancestor` | Combines a Gaussian code vector with the weighted average of its parents and more distant ancestors. Every parent contributes. `--ancestor_mix` goes from 0 (identity) to 1 (pure ancestor signal). `--ancestor_decay` and `--diffusion_steps` control reach. | Multiple paths affect the weights. Siblings with the same parents can coincide under pure pooling. Roots retain their identity vector. |
| `hope` | HOPE with directed Katz proximity, summing parent-to-descendant path counts weighted by `--katz_beta` to the power of path length. Sparse triangular solves on a DAG and low-rank SVD avoid constructing the full closure. | This implementation requires a DAG. The contribution of alternate paths depends on beta. |
| `order` | Each column holds the rank in a randomized topological ordering. Parents precede descendants in every coordinate. | Unrelated families can appear comparable at finite width. Rank gaps do not encode graph distance. |
| `graph_autoencoder` | Featureless two-layer GCN on the undirected training graph with normalized self-loops and an inner-product decoder. An implicit identity matrix provides node features. | Each node has a learned weight. The symmetric decoder gives the same score to both edge directions. Training cost depends on hidden width and epoch budget. |
| `deepwalk` | Uniform undirected walks and Skip-gram with hierarchical softmax. The softmax tree models token frequencies. | The walk context can be dominated by common nodes. |
| `node2vec` | Second-order walks with return parameter `--return_p` and outward parameter `--inout_q`, and Skip-gram with negative sampling. | `p`, `q`, walk length and window change the neighborhoods being learned. |

For HOPE, each endpoint role receives half the requested width, rounded down. For odd widths the trailing column is zero. To recover a native directed score, undo the Euclidean translation and scaling with `native = exported * distance_scale + native_origin`. Take the dot product of the source half for a parent with the target half for a child. The standard package retrieval metric remains Euclidean distance so all exported point tables can be compared on a common score. For both SVD methods the solver uses exact factorization for graphs of at most 256 nodes and randomized block SVD above that threshold. Tune `--svd_iterations` for approximation quality. Laplacian Eigenmaps uses a sparse symmetric eigensolver above the small-graph threshold.

```sh
uv sync --frozen --extra walks
uv run --frozen --extra walks python -m context --graph_file graph.pkl --geometry euclidean \
  --training_method node2vec --walks_per_node 4 --walk_length 24 \
  --walk_window 5 --walk_epochs 5 --return_p 1 --inout_q 0.5 --threads 1 --experiment_id taxonomy
```

The order baseline uses independently randomized vertex priorities to create linear extensions of the DAG. Its fitted table preserves the direction of all training edges coordinate by coordinate. The graph autoencoder uses PyTorch sparse message passing and balanced sampled nonedge reconstruction. The positive-edge budget is per optimizer update, and negative pairs are uniformly sampled from off-diagonal unobserved pairs in the training graph. Tune `--gae_hidden`, `--gae_epochs`, `--gae_lr`, `--gae_edge_budget` and `--gae_negatives`. An epoch checkpoint preserves the neural weights, Adam state and pair-sampling RNG. [Order dimension](https://fa.ewi.tudelft.nl/~hart/set_theory/material/dushnik_miller-partially_ordered_sets.pdf) · [Graph autoencoders](https://arxiv.org/abs/1611.07308).

DeepWalk and node2vec use the optional Gensim dependency, a streamed seeded walk corpus and an epoch-wise linear learning-rate schedule. `--walk_negatives` applies to node2vec. `--threads 1` gives reproducible single-worker training in the pinned environment. Additional workers permit asynchronous updates. The walk trainer checkpoints after the first and last epochs and at `--checkpoint_interval`. `--resume true` continues the saved optimizer state in Gensim, including its context weights and RNG. The spectral, projection, order and pooling methods run once per fit and reuse verified complete exports on resume.

A shuffled-assignment control preserves the set of trained vectors, geometry and named root while assigning nonroot codes to other rows. The command writes a new export and a reproducible destination-to-source row map. The `degree` option shuffles within exact parent counts and log-binned child counts using only training edges. Set `--matching none` for an unrestricted shuffle. The output reports the number of codes whose actual vector changed, including the effect of ties.

```sh
uv run --frozen python -m context.controls --source output/taxonomy/node2vec/euclidean/embedding.pt \
  --destination output/taxonomy/shuffled-node2vec --matching degree --graph-file graph.pkl --seed 521
```

[Laplacian Eigenmaps](https://papers.nips.cc/paper_files/paper/2001/hash/f106b7f99d2cb30c3db1c3cc0fde9ccb-Abstract.html) · [Randomized SVD](https://arxiv.org/abs/0909.4061) · [FastRP](https://arxiv.org/abs/1908.11512) · [HOPE](https://www.kdd.org/kdd2016/papers/files/rfp0184-ouA.pdf) · [DeepWalk](https://arxiv.org/abs/1403.6652) · [node2vec](https://arxiv.org/abs/1607.00653).

## Graph inputs

- **Parent–child tables.** Use `--edges` and optionally `--nodes`, or call `Graph.from_edge_table(edges, nodes)` from Python. CSV files use commas. TSV and TAB files use tabs. Edge direction is parent to child.
- **OMOP relationships.** Select the vocabulary with `--vocabulary-id`, the hierarchical link with `--relationship-id`, and its stored orientation with `--relationship-direction child_to_parent` or `parent_to_child`. The adapter keeps active relationships and active concepts, including classification nodes. Use `--concept-policy standard` to select standard concepts only. Without a vocabulary ID, the adapter can identify the vocabulary from a supplied root or a single-vocabulary file. An ambiguous export requires an explicit choice. OMOP seed tables have a `conceptId` column.

- **OMOP ancestry.** To use a closure export, supply `--hierarchy_file_path vocabulary/CONCEPT_ANCESTOR.csv`. The builder retains one-step links, including links with a longer alternative path. This table provides ancestry without a relationship type.
- **Existing graphs.** Use `--graph_file path/to/graph.pkl` and `--graph_id ancestral` (or `full`). A newly built experiment-local cache records content hashes of graph inputs, root, selection and scope. Changes require a fresh experiment ID. To reuse an older graph without its source vocabulary, pass it explicitly through `--graph_file`. Only open trusted graph pickles.
- **PLP seeds.** Python reads the covariate dictionary from a folder created by OHDSI's `savePlpData`, its `covariates` archive, or an extracted database. It detects legacy SQLite and current DuckDB storage automatically. It queries only `covariateRef`. The PLP cohort, outcomes and R metadata files can stay unopened. A PLP object held only in an R session must first be saved by its owner. [OHDSI save format](https://ohdsi.github.io/PatientLevelPrediction/reference/savePlpData.html)

To create the seed CSV, pass one or more saved PLP inputs. Omit `--analysis-ids` for all mapped concepts. Add `--root-concept-id` to include an explicit anchor. The output contains sorted, unique positive `conceptId` values. An export can replace a previous seed CSV. The writer protects the saved PLP components and database files backing a supplied connection. A zipped database needs temporary disk space for its uncompressed size. An already extracted database can be queried in place for repeated filters.

```sh
python -m context.plp path/to/savedPlpData --analysis-ids 102 --output concept_ids.csv
```

```python
from context.plp import extract_plp_concepts, write_plp_concepts

concepts = extract_plp_concepts("path/to/savedPlpData", analysis_ids=[102])
write_plp_concepts("path/to/savedPlpData", "concept_ids.csv", analysis_ids=[102])
```

The functions also accept a Polars DataFrame or LazyFrame, a Python PLP mapping containing `covariateData["covariateRef"]`, and an open Python SQLite or DuckDB connection. `Graph.get_concept_set(inputs, output_folder, analysis_ids=[102])` writes `concept_ids.csv` in the specified folder. Both OMOP input and generic parent–child tables accept this CSV directly as their seed file. Use `--id-type integer` for generic tables with OMOP identifiers.

For an OMOP SNOMED installation, this example explicitly requests the Clinical finding subtree. Omitting the root and seed file fits the entire selected vocabulary.

```sh
uv run --frozen --extra walks python -m context.panel --vocabulary /path/to/vocabulary \
  --vocabulary-id SNOMED --relationship-id "Is a" --concept-policy active \
  --root 441840 --concept-ids concept_ids.csv --output output/clinical-findings
```

The former `--snomed-concepts` option selects this vocabulary and its concept policy. To reproduce an earlier run, supply its saved template, root and holdout settings. PLP seed extractors now add a root only when requested. An optional real-vocabulary test compares active SNOMED IDs and links against independent SQL and exercises each method. Set `CONTEXT_SNOMED_VOCABULARY` to the licensed directory to run `pytest tests/test_snomed_vocabulary.py`.

## Training and graph reconstruction

Each observed edge competes against its own sampled alternatives. For source `u`, observed target `v`, and alternatives `w`, the loss is `log(1 + sum(exp(d(u,v) - d(u,w))))`. Sampling is uniform with replacement among eligible nodes. A sorted index over graph neighbors excludes self and all known positive targets without rejection loops or a dense adjacency matrix. Directed mode queries the stored edge direction. Undirected mode trains both orientations. A source adjacent to every candidate has no contrast, so its positives contribute only to reconstruction. The run summary counts these positives. Both distances are symmetric.

At each evaluation interval the trainer ranks all other graph nodes for up to 256 uniformly selected eligible queries. The same query seed fixes membership across epochs and paired geometries. Set `--eval_queries 0` for the exhaustive historical reconstruction statistic. The standalone evaluation functions default to all eligible queries. Mean rank averages over positive edges and filters other known positives. Tied negatives count one half. Mean average precision (MAP) weights queries equally, includes all their true neighbors, and groups tied distances. Evaluation is batched in the fitted geometry. These are training-graph reconstruction diagnostics. A held-out design is needed to assess generalization. The default full-graph fit exports the epoch with minimum observed main-phase training loss. The optional held-out workflow below uses validation MAP.

Default Poincaré runs keep the original graph, TSV and checkpoint directory layout. Corrected per-edge loss, curvature and MAP can change numeric results relative to older versions. Older training passed the curvature argument through hypll's softplus. An older setting of 1 therefore used an effective magnitude of about 1.31326. New runs use the requested effective magnitude directly.

## Read the outputs

```python
from pathlib import Path
import torch
from context.export import load_model

folder = Path("output/taxonomy/euclidean")
artifact = torch.load(folder / "embedding.pt", weights_only=True, map_location="cpu")
concept_ids, vectors = artifact["concept_ids"], artifact["embeddings"]
epoch = artifact["epoch"]
model = load_model(next((folder / "models").glob(f"epoch_{epoch}-*.pt")))
```

`embedding.pt` contains row-aligned concept IDs, coordinates, geometry, effective curvature (null for Euclidean), anchor row, dimension and selected epoch. `vec.tsv` and `labels.tsv` retain the projector format. Labels fall back to identifiers when a concept name is unavailable. `training.json` records graph SHA-256, configuration, sampler counts and completed training losses. `models/` retains the strongest checkpoints by training loss, `eval_models/` holds checkpoints from evaluation epochs, and `eval_metrics.csv` records their reconstruction scores. New checkpoints load with `weights_only=True`. Each geometry publishes its completed artifacts separately. The recovery procedure below continues an interrupted fit.

The Python entry point remains `context.train.train(Args(...))` and returns evaluation records. The examples include a parameter grid over a shared graph and a plot of mean rank and loss for each geometry. From the source tree, run the software checks with `uv run --frozen --all-extras python -m pytest`. Tests read synthetic archives written by both generations of OHDSI Andromeda.

## Working with large taxonomies

Choose the graph population explicitly. With `--taxonomy_scope seeds`, the graph keeps every available ancestral path for the covered seeds. A supplied root restricts the paths to its descendants. `subtree` includes all descendants of a given root. `all` includes the eligible forest and any isolated nodes. In an OMOP vocabulary, filtering out intermediate classification concepts can disconnect otherwise related codes. Isolates have no observed positive edge and can receive negative updates in sampled training.

Graph construction uses compressed sparse rows and native directed traversal. Node labels, their row order, edges and edge payloads round-trip in a versioned compact cache. The reader also accepts earlier context graph pickles. `Graph.selective_subgraph(concept_ids)` supports a small panel of retained concepts. An edge labelled `ancestor_path` connects two retained concepts through omitted intermediates. For direct-parent evaluation use the original typed edges.

For an initial timing pass on your hardware, set `--epochs 1 --burn_in false`. Record the graph size, direction, batch size, negatives, dimension, optimizer, device and evaluation scope when comparing speeds. Undirected training normally doubles the positive orientations. The cost of dense Adam and its moment arrays grows with the full concept table for each update. On CPU and CUDA the automatic SGD policy uses row updates for Poincaré batches that touch a small fraction of that table. Both routes use hypll's exponential map. Set `--sgd_updates dense` or `sparse` to choose explicitly for SGD. MPS uses dense updates. `--threads` sets PyTorch's CPU threads for the fitting call. Use separate processes for concurrent jobs with different thread settings.

Training holds a sparse graph index, one embedding row per node, optimizer state, and the current minibatch. Reconstruction ranks against every candidate in blocks. With Q queries, N nodes and dimension D, distance computation scales as Q × N × D. Exhaustive reconstruction can therefore dominate the run. Distances are ranked on CPU in float64 using squared chord length and, for Poincaré, its candidate-specific ball margin. The omitted factors and transformations are constant or strictly increasing for a fixed query. The implementation counts ties exactly. Choose `--eval_queries` for the precision needed and `--eval_interval` for how often to pay that cost. `--write_tsv false --keep_eval_models false` saves disk space while retaining the tensor, its checksum, the top checkpoints and the selected epoch.

## Held-out parent retrieval and full-graph refit

The following example assumes a trusted saved parent-to-child graph. Each geometry uses the same graph rows and edge partitions. For each split, training negatives exclude self and the observed training neighbors. Validation filters previously known training positives. Test retrieval also filters validation edges. All graph nodes remain candidates. Reciprocal edges stay together for undirected training.

```sh
uv run --frozen python -m context --graph_file graph.pkl --geometry both \
  --directed true --validation_fraction 0.1 --split_policy preserve_degrees \
  --retrieval_direction parents --split_seed 11 --query_seed 17 --eval_queries 256 \
  --epochs 100 --eval_interval 5 --optimizer adam --learning_rate 0.01 \
  --embedding_dim 16 --keep_eval_models false --output_directory results --experiment_id selection
```

Here 10% of the independent edge groups go to validation and 10% to test. The `random` policy also permits nodes without training positives. `preserve_degrees` protects an incoming and an outgoing edge wherever those degrees are positive and reports an error if the requested fraction exceeds the remaining capacity. In a rooted DAG this preserves a training path to each node. The score for selection is query-weighted validation MAP. Use the same query limit and seeds when comparing geometries. The selected checkpoint is evaluated once on the test edges per run. Use validation results alone for choosing between runs. The partitions, number of queries, candidate count, filtered mean rank, MAP, actual learning rates and selected epoch are recorded.

For example, after choosing the Euclidean run by validation MAP, refit its policy on every graph edge. Pass the Poincaré selection directory instead if it won. The refit uses the recorded main-phase learning rates through the selected epoch, replays its configured burn-in, and exports the final epoch.

```sh
uv run --frozen python -m context --refit_from results/selection/euclidean \
  --graph_file graph.pkl --experiment_id all-edges --output_directory results
```

## Interruption, transfer and downstream use

Rerun the same fitting command with `--resume true`. Keep the output directory including its hidden `.context-fit-*` staging folders. The trainer atomically saves the embedding, optimizer and scheduler state, stopping history, edge-order generator and negative-sampler generator after the first epoch of each phase and every ten epochs by default. `--checkpoint_interval 1` saves every completed epoch. Work since the last durable recovery point is replayed. Each completed geometry can be reused after artifact verification. Use the same package revision, device setting, PyTorch runtime and CPU thread count when continuing on another machine. Copy or explicitly point to the same graph and label source. CPU replay is tested for exact agreement in the pinned environment. Accelerator accumulation can differ at floating-point precision.

`context.export.load_embedding(path)` checks the sidecar SHA-256, row alignment, geometry and finite coordinates. The export contains the original string IDs or an integer ID tensor, alongside the coordinate tensor. For OHDSI DeepPatientLevelPrediction, use integer OMOP concept IDs. Use `CustomEmbeddings` for native Euclidean coordinates and `PoincareEmbeddings` with the exported effective curvature for ball coordinates. Each binary covariate is matched by concept ID. The PLP dictionary and the model's covariate columns can have a different order. For older two-tensor exports without metadata supply `geometry=` and, for Poincaré, the known effective `curvature=` to the reader. The optional `--euclidean_distance_scale` reproduces objectives using a positive multiplier on L2 distance. Coordinates retain their native units.

## Package overview

`python -m context` fits a selected method. `python -m context.panel` calls the same training code for each method on a shared graph and can add controls by shuffling the exported vectors across concept IDs. When edges are held out, fitting uses the training edges and `GraphPartition` supplies the validation and test queries. [Training](context/train.py) · [Panel](context/panel.py) · [Edge splits](context/selection.py)

```mermaid
flowchart TD
    accTitle: From a taxonomy to node embeddings
    accDescr: A parent–child table, a saved graph or an OMOP vocabulary supplies node IDs and edges, optionally enriched with EL++ relationships and synonyms. Geometry-orthogonal methods run across Euclidean, Poincaré, Lorentz, or Product manifolds; specialized methods use their compatible spaces. All methods export one vector per retained concept ID with SHA-256 provenance and verified paper references.
    source["Parent–child table, saved graph,<br/>or OMOP / SQL vocabulary"] --> edges["Concept IDs, training edges<br/>(+ optional EL++ / synonyms)"]
    edges --> ortho["Contrastive, Dual-Context, Landmark<br/>Euclidean · Poincaré · Lorentz · Product"]
    edges --> region["Cones & Disks<br/>Poincaré · Lorentz (· Euclidean)"]
    edges --> euclidean["Boxes, Order, Walks, SVD,<br/>Laplacian, Diffusion, Autoencoder"]
    ortho --> output["embedding.pt + embedding.json<br/>Concept IDs, coordinates & citations"]
    region --> output
    euclidean --> output
```

### Core Python classes

`Graph` stores the taxonomy as rustworkx `PyDiGraph` objects. `GraphEdges` maps the selected graph's concepts to embedding rows. Its subclass `GraphEmbeddingDataset` adds negative sampling for direct contrastive (`sampled`) training. All four geometry classes (`EuclideanEmbedding`, `PoincareEmbedding`, `LorentzEmbedding`, `ProductManifoldEmbedding`) share distance evaluation through `_EdgeDistances` and expose `coordinates()` to the exporter. [Graph storage](context/graph.py) · [Edge datasets](context/dataset.py) · [Embedding models](context/model.py) · [Export](context/export.py)

```mermaid
classDiagram
    direction LR
    accTitle: Graph storage, edge datasets and embedding models
    accDescr: Graph stores PyDiGraph objects, which GraphEdges indexes. GraphEmbeddingDataset inherits from GraphEdges. EuclideanEmbedding, PoincareEmbedding, LorentzEmbedding, and ProductManifoldEmbedding all inherit distance operations from _EdgeDistances.
    class Graph {
        full_graph
        subgraph
    }
    class PyDiGraph
    class GraphEdges {
        concept_ids
        edges_list
    }
    class GraphEmbeddingDataset {
        candidate_nodes()
    }
    class _EdgeDistances {
        forward()
    }
    class EuclideanEmbedding {
        coordinates()
    }
    class PoincareEmbedding {
        coordinates()
    }
    class LorentzEmbedding {
        coordinates()
    }
    class ProductManifoldEmbedding {
        coordinates()
    }
    Graph --> PyDiGraph : stores
    GraphEdges ..> PyDiGraph : indexes
    GraphEdges <|-- GraphEmbeddingDataset
    _EdgeDistances <|-- EuclideanEmbedding
    _EdgeDistances <|-- PoincareEmbedding
    _EdgeDistances <|-- LorentzEmbedding
    _EdgeDistances <|-- ProductManifoldEmbedding
```

## References

Programmatic access to every citation below is built into `context.methods.PAPER_REFERENCES` and `context.methods.method_references(method, geometry)`, printed by `python -m context --list_methods`, and embedded into every exported `embedding.json` and `training.json` provenance block. Methods synthesized in `OHDSI/context` (`dual_context`, `svd(matrix=ic_tc)` / `ic_tc_svd`, `diffusion(mode=ancestor)`, and the `random` null control) are explicitly distinguished from direct paper implementations.

### Geometries & Metric Contrastive Methods
- **Nickel & Kiela (NeurIPS 2017)** (`poincare`, `contrastive` / `sampled` / `transitive_sampled`): Maximilian Nickel, Douwe Kiela. *Poincaré Embeddings for Learning Hierarchical Representations*. NeurIPS 2017. [arXiv:1705.08039](https://arxiv.org/abs/1705.08039)
- **Nickel & Kiela (ICML 2018)** (`lorentz`, `contrastive`): Maximilian Nickel, Douwe Kiela. *Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry*. ICML 2018. [arXiv:1806.03417](https://arxiv.org/abs/1806.03417)
- **Gu et al. (ICLR 2019)** (`product`, `product_manifold`): Albert Gu, Frederic Sala, Beliz Gunel, Christopher Ré. *Learning Mixed-Curvature Representations in Product Spaces*. ICLR 2019. [OpenReview](https://openreview.net/forum?id=HJxeWnCcF7)
- **Edera et al. (Briefings in Bioinformatics 2022 · Anc2Vec)** (`dual_context` ancestor-context supervision): Alejandro A. Edera, Diego H. Milone, Georgina Stegmayer. *Anc2vec: embedding gene ontology terms by preserving ancestors relationships*. Briefings in Bioinformatics 23(2), bbac003. [DOI:10.1093/bib/bbac003](https://doi.org/10.1093/bib/bbac003)
- **Sánchez et al. (Knowledge-Based Systems 2011 · Intrinsic IC)** (`svd(matrix=ic_tc)` / `ic_tc_svd`, `dual_context` radial IC norm): David Sánchez, Montserrat Batet, David Isern. *Ontology-based information content computation*. Knowledge-Based Systems 24(2), 297–303. [DOI:10.1016/j.knosys.2010.10.001](https://doi.org/10.1016/j.knosys.2010.10.001)

### Asymmetric Regions & Partial-Order Methods
- **Ganea et al. (ICML 2018)** (`cones` in `poincare`): Octavian-Eugen Ganea, Gary Bécigneul, Thomas Hofmann. *Hyperbolic Entailment Cones for Learning Hierarchical Embeddings*. ICML 2018. [arXiv:1804.01882](https://arxiv.org/abs/1804.01882)
- **Desai et al. (ICML 2023 · MERU)** (`cones` in `lorentz`): Karan Desai, Maximilian Nickel, Tanmay Rajpurohit, Justin Johnson, Ramakrishna Vedantam. *Hyperbolic Image-Text Representations*. ICML 2023. [arXiv:2304.09172](https://arxiv.org/abs/2304.09172)
- **Suzuki et al. (ICML 2019)** (`disks` in `poincare` / `lorentz`): Ryota Suzuki, Ryusuke Takahama, Shunji Onoda. *Hyperbolic Disk Embeddings for Directed Acyclic Graphs*. ICML 2019. [arXiv:1902.04335](https://arxiv.org/abs/1902.04335)
- **Kulmanov et al. (IJCAI 2019 · ELEm)** (`disks` in `euclidean`): Maxat Kulmanov, Liu-Wei Wang, Yuan Yan, Robert Hoehndorf. *EL Embeddings: Geometric Construction of Models for the Description Logic EL++*. IJCAI 2019. [arXiv:1902.10499](https://arxiv.org/abs/1902.10499)
- **Dasgupta et al. (NeurIPS 2020 · Gumbel Boxes)** (`boxes` / `gumbel_boxes`): Shib Sankar Dasgupta, Michael Boratko, Dongxu Zhang, Luke Vilnis, Xiang Lorraine Li, Andrew McCallum. *Improving Local Identifiability in Probabilistic Box Embeddings*. NeurIPS 2020. [arXiv:2010.04831](https://arxiv.org/abs/2010.04831)
- **Jackermeier et al. (WWW 2024 · Box²EL)** (`boxes` + `--extra_relationships`): Mathias Jackermeier, Jiaoyan Chen, Ian Horrocks. *Dual Box Embeddings for the Description Logic EL++*. WWW 2024. [arXiv:2301.11118](https://arxiv.org/abs/2301.11118)
- **Yang et al. (WWW 2025 · TransBox)** (`boxes` + `--extra_relationships`): Hui Yang, Jiaoyan Chen, Uli Sattler. *TransBox: EL++-closed Ontology Embedding*. WWW 2025. [arXiv:2410.14571](https://arxiv.org/abs/2410.14571)
- **Dushnik & Miller (Am. J. Math. 1941)** (`order(mode=linext)`): Ben Dushnik, E. W. Miller. *Partially Ordered Sets*. American Journal of Mathematics 63(3), 600–610. [DOI:10.2307/2371374](https://doi.org/10.2307/2371374)
- **Vendrov et al. (ICLR 2016)** (`order(mode=vendrov)`): Ivan Vendrov, Ryan Kiros, Sanja Fidler, Raquel Urtasun. *Order-Embeddings of Images and Language*. ICLR 2016. [arXiv:1511.06361](https://arxiv.org/abs/1511.06361)

### Landmark Projection, Random Walks, Spectral, Diffusion, Neural GAE & Diagnostics
- **de Silva & Tenenbaum (Stanford 2004 · LMDS)** (`landmark` in `euclidean`): Vin de Silva, Joshua B. Tenenbaum. *Sparse Multidimensional Scaling using Landmark Points*. Stanford Technical Report. [PDF](https://graphics.stanford.edu/courses/cs468-05-winter/Papers/Landmarks/Silva_landmarks5.pdf)
- **Keller-Ressel & Nargang (J. Complex Netw. 2020 · Hydra / Hydra+)** (`landmark` hyperbolic + `refine_epochs>0`): Martin Keller-Ressel, Stephanie Nargang. *Hydra: a method for strain-minimizing hyperbolic embedding of network- and distance-based data*. Journal of Complex Networks 8(1). [DOI:10.1093/comnet/cnaa002](https://doi.org/10.1093/comnet/cnaa002)
- **Keller-Ressel & Nargang (2022 · L-Hydra)** (`landmark` in `poincare` / `lorentz`): Martin Keller-Ressel, Stephanie Nargang. *Strain-Minimizing Hyperbolic Network Embeddings with Landmarks*. [arXiv:2207.06775](https://arxiv.org/abs/2207.06775)
- **Perozzi et al. (KDD 2014 · DeepWalk)** (`walks` / `deepwalk`): Bryan Perozzi, Rami Al-Rfou, Steven Skiena. *DeepWalk: Online Learning of Social Representations*. KDD 2014. [arXiv:1403.6652](https://arxiv.org/abs/1403.6652)
- **Grover & Leskovec (KDD 2016 · node2vec)** (`walks` / `node2vec`): Aditya Grover, Jure Leskovec. *node2vec: Scalable Feature Learning for Networks*. KDD 2016. [arXiv:1607.00653](https://arxiv.org/abs/1607.00653)
- **Chen et al. (Machine Learning 2021 · OWL2Vec\*)** (`walks` / `dual_context` + `--extra_relationships` / `--synonyms_file`): Jiaoyan Chen, Pan Hu, Ernesto Jimenez-Ruiz, Ole Magnus Holter, Denvar Antonyrajah, Ian Horrocks. *OWL2Vec\*: Embedding of OWL Ontologies*. Machine Learning 110, 1813–1845. [arXiv:2009.14654](https://arxiv.org/abs/2009.14654)
- **Halko et al. (SIAM Review 2011 · Randomized SVD)** (`svd` solver): Nathan Halko, Per-Gunnar Martinsson, Joel A. Tropp. *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions*. SIAM Review 53(2), 217–288. [arXiv:0909.4061](https://arxiv.org/abs/0909.4061)
- **Ou et al. (KDD 2016 · HOPE)** (`svd(matrix=katz)` / `hope`): Mingdong Ou, Peng Cui, Jian Pei, Ziwei Zhang, Wenwu Zhu. *Asymmetric Transitivity Preserving Graph Embedding*. KDD 2016. [DOI:10.1145/2939672.2939751](https://doi.org/10.1145/2939672.2939751)
- **Yin & Wei (KDD 2019 · STRAP)** (`svd(matrix=ppr)` / `strap_ppr`): Yuan Yin, Zhewei Wei. *Scalable Graph Embeddings via Sparse Transpose Proximities*. KDD 2019. [arXiv:1905.07245](https://arxiv.org/abs/1905.07245)
- **Belkin & Niyogi (NeurIPS 2001 / Neural Comput. 2003)** (`laplacian`): Mikhail Belkin, Partha Niyogi. *Laplacian Eigenmaps for Dimensionality Reduction and Data Representation*. Neural Computation 15(6), 1373–1396. [DOI:10.1162/089976603321780317](https://doi.org/10.1162/089976603321780317)
- **Chen et al. (CIKM 2019 · FastRP)** (`diffusion(mode=fastrp)` / `fastrp`): Haochen Chen, Syed Fahad Sultan, Yingtao Tian, Muhao Chen, Steven Skiena. *Fast and Accurate Network Embeddings via Very Sparse Random Projection*. CIKM 2019. [arXiv:1908.11512](https://arxiv.org/abs/1908.11512)
- **Kipf & Welling (NeurIPS 2016 Workshop · GAE)** (`autoencoder(decoder=dot)` / `graph_autoencoder`): Thomas N. Kipf, Max Welling. *Variational Graph Auto-Encoders*. NeurIPS 2016 Bayesian Deep Learning Workshop. [arXiv:1611.07308](https://arxiv.org/abs/1611.07308)
- **Klicpera et al. (ICLR 2019 · APPNP)** (`autoencoder(decoder=cosine_infonce)`): Johannes Klicpera, Aleksandar Bojchevski, Stephan Günnemann. *Predict then Propagate: Graph Neural Networks meet Personalized PageRank*. ICLR 2019. [arXiv:1810.05997](https://arxiv.org/abs/1810.05997)
- **Roy & Vetterli (EUSIPCO 2007)** (`effective_rank` export diagnostic): Olivier Roy, Martin Vetterli. *The Effective Rank: A Measure of Effective Dimensionality*. EUSIPCO 2007. [IEEE](https://ieeexplore.ieee.org/document/7098875)
