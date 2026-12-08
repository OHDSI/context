"""Orthogonal Geometry & Hierarchical Method Registry for OHDSI/context.

Architecture:
  Axis 1 — 4 Independent Geometries (`--geometry` + optional `--geometry_param`):
    - `euclidean`                  : Flat R^d (L2 distance)
    - `poincare` (alias `hyperbolic`): Hyperbolic space in Poincaré ball coordinates B_c^d
    - `lorentz`                    : Hyperbolic space in Lorentz hyperboloid coordinates L_c^d
    - `product`                    : Mixed-curvature Riemannian product M_1 x M_2 x ...

  Axis 2 — 3-Level Method Hierarchy (`METHOD_FAMILIES` -> `PARENT_METHODS` -> `METHOD_PRESETS`):
    6 Families -> 13 Canonical Parent Methods -> 14 Named Parameter Presets (legacy aliases).
    Every method uses ONE consistent sub-parameter API:
      - CLI repeatable `--param key=value`
      - CLI/Python `--method_params '{"key": value}'`
      - All legacy flat CLI flags preserved 100% for backward compatibility.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Iterable, Mapping, Tuple, Type


# ---------------------------------------------------------------------------
# Axis 1: Independent Geometries
# ---------------------------------------------------------------------------

CANONICAL_GEOMETRIES: Tuple[str, ...] = ("euclidean", "hyperbolic", "lorentz", "product")

GEOMETRY_ALIASES: Dict[str, str] = {
    "euclidean": "euclidean",
    "poincare": "hyperbolic",
    "hyperbolic": "hyperbolic",
    "lorentz": "lorentz",
    "product": "product",
    "both": "both",
}

@dataclass(frozen=True)
class Reference:
    """Verified bibliographic reference for a geometry, method, or parameter regime."""
    key: str
    short: str
    authors: str
    year: int
    title: str
    venue: str
    url: str
    scope: str = "general"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "short": self.short,
            "authors": self.authors,
            "year": self.year,
            "title": self.title,
            "venue": self.venue,
            "url": self.url,
            "scope": self.scope,
        }


PAPER_REFERENCES: Dict[str, Reference] = {
    "nickel2017poincare": Reference(
        "nickel2017poincare", "Nickel & Kiela (NeurIPS 2017)",
        "Maximilian Nickel, Douwe Kiela", 2017,
        "Poincaré Embeddings for Learning Hierarchical Representations",
        "NeurIPS 2017", "https://arxiv.org/abs/1705.08039", "poincare / contrastive",
    ),
    "nickel2018lorentz": Reference(
        "nickel2018lorentz", "Nickel & Kiela (ICML 2018)",
        "Maximilian Nickel, Douwe Kiela", 2018,
        "Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry",
        "ICML 2018", "https://arxiv.org/abs/1806.03417", "lorentz / contrastive",
    ),
    "gu2019product": Reference(
        "gu2019product", "Gu et al. (ICLR 2019)",
        "Albert Gu, Frederic Sala, Beliz Gunel, Christopher Ré", 2019,
        "Learning Mixed-Curvature Representations in Product Spaces",
        "ICLR 2019", "https://openreview.net/forum?id=HJxeWnCcF7", "product geometry",
    ),
    "edera2022anc2vec": Reference(
        "edera2022anc2vec", "Edera et al. (Briefings in Bioinformatics 2022)",
        "Alejandro A. Edera, Diego H. Milone, Georgina Stegmayer", 2022,
        "Anc2vec: embedding gene ontology terms by preserving ancestors relationships",
        "Briefings in Bioinformatics 23(2), bbac003", "https://doi.org/10.1093/bib/bbac003",
        "dual_context ancestor supervision",
    ),
    "sanchez2011ic": Reference(
        "sanchez2011ic", "Sánchez et al. (Knowledge-Based Systems 2011)",
        "David Sánchez, Montserrat Batet, David Isern", 2011,
        "Ontology-based information content computation",
        "Knowledge-Based Systems 24(2), 297-303", "https://doi.org/10.1016/j.knosys.2010.10.001",
        "intrinsic IC weighting (ic_tc_svd, dual_context)",
    ),
    "ganea2018cones": Reference(
        "ganea2018cones", "Ganea et al. (ICML 2018)",
        "Octavian-Eugen Ganea, Gary Bécigneul, Thomas Hofmann", 2018,
        "Hyperbolic Entailment Cones for Learning Hierarchical Embeddings",
        "ICML 2018", "https://arxiv.org/abs/1804.01882", "cones (poincare)",
    ),
    "desai2023meru": Reference(
        "desai2023meru", "Desai et al. (ICML 2023 · MERU)",
        "Karan Desai, Maximilian Nickel, Tanmay Rajpurohit, Justin Johnson, Ramakrishna Vedantam", 2023,
        "Hyperbolic Image-Text Representations",
        "ICML 2023", "https://arxiv.org/abs/2304.09172", "cones (lorentz)",
    ),
    "suzuki2019disks": Reference(
        "suzuki2019disks", "Suzuki et al. (ICML 2019)",
        "Ryota Suzuki, Ryusuke Takahama, Shunji Onoda", 2019,
        "Hyperbolic Disk Embeddings for Directed Acyclic Graphs",
        "ICML 2019", "https://arxiv.org/abs/1902.04335", "disks (poincare / lorentz)",
    ),
    "kulmanov2019elem": Reference(
        "kulmanov2019elem", "Kulmanov et al. (IJCAI 2019 · ELEm)",
        "Maxat Kulmanov, Liu-Wei Wang, Yuan Yan, Robert Hoehndorf", 2019,
        "EL Embeddings: Geometric Construction of Models for the Description Logic EL++",
        "IJCAI 2019", "https://arxiv.org/abs/1902.10499", "disks (euclidean balls)",
    ),
    "dasgupta2020gumbel": Reference(
        "dasgupta2020gumbel", "Dasgupta et al. (NeurIPS 2020)",
        "Shib Sankar Dasgupta, Michael Boratko, Dongxu Zhang, Luke Vilnis, Xiang Lorraine Li, Andrew McCallum", 2020,
        "Improving Local Identifiability in Probabilistic Box Embeddings",
        "NeurIPS 2020", "https://arxiv.org/abs/2010.04831", "boxes (Gumbel boxes)",
    ),
    "jackermeier2024box2el": Reference(
        "jackermeier2024box2el", "Jackermeier et al. (WWW 2024 · Box²EL)",
        "Mathias Jackermeier, Jiaoyan Chen, Ian Horrocks", 2024,
        "Dual Box Embeddings for the Description Logic EL++",
        "WWW 2024", "https://arxiv.org/abs/2301.11118", "boxes (+ extra_relationships)",
    ),
    "yang2025transbox": Reference(
        "yang2025transbox", "Yang et al. (WWW 2025 · TransBox)",
        "Hui Yang, Jiaoyan Chen, Uli Sattler", 2025,
        "TransBox: EL++-closed Ontology Embedding",
        "WWW 2025", "https://arxiv.org/abs/2410.14571", "boxes (+ extra_relationships)",
    ),
    "dushnik1941order": Reference(
        "dushnik1941order", "Dushnik & Miller (Am. J. Math. 1941)",
        "Ben Dushnik, E. W. Miller", 1941,
        "Partially Ordered Sets",
        "American Journal of Mathematics 63(3), 600-610", "https://doi.org/10.2307/2371374",
        "order (mode=linext)",
    ),
    "vendrov2016order": Reference(
        "vendrov2016order", "Vendrov et al. (ICLR 2016)",
        "Ivan Vendrov, Ryan Kiros, Sanja Fidler, Raquel Urtasun", 2016,
        "Order-Embeddings of Images and Language",
        "ICLR 2016", "https://arxiv.org/abs/1511.06361", "order (mode=vendrov)",
    ),
    "desilva2004lmds": Reference(
        "desilva2004lmds", "de Silva & Tenenbaum (Stanford 2004 · LMDS)",
        "Vin de Silva, Joshua B. Tenenbaum", 2004,
        "Sparse Multidimensional Scaling using Landmark Points",
        "Stanford University Technical Report",
        "https://graphics.stanford.edu/courses/cs468-05-winter/Papers/Landmarks/Silva_landmarks5.pdf",
        "landmark (euclidean)",
    ),
    "kellerressel2020hydra": Reference(
        "kellerressel2020hydra", "Keller-Ressel & Nargang (J. Complex Netw. 2020 · Hydra/Hydra+)",
        "Martin Keller-Ressel, Stephanie Nargang", 2020,
        "Hydra: a method for strain-minimizing hyperbolic embedding of network- and distance-based data",
        "Journal of Complex Networks 8(1)", "https://doi.org/10.1093/comnet/cnaa002",
        "landmark (refine_epochs>0 Hydra+)",
    ),
    "kellerressel2022lhydra": Reference(
        "kellerressel2022lhydra", "Keller-Ressel & Nargang (2022 · L-Hydra)",
        "Martin Keller-Ressel, Stephanie Nargang", 2022,
        "Strain-Minimizing Hyperbolic Network Embeddings with Landmarks",
        "arXiv preprint", "https://arxiv.org/abs/2207.06775", "landmark (poincare / lorentz)",
    ),
    "perozzi2014deepwalk": Reference(
        "perozzi2014deepwalk", "Perozzi et al. (KDD 2014 · DeepWalk)",
        "Bryan Perozzi, Rami Al-Rfou, Steven Skiena", 2014,
        "DeepWalk: Online Learning of Social Representations",
        "KDD 2014", "https://arxiv.org/abs/1403.6652", "walks (deepwalk)",
    ),
    "grover2016node2vec": Reference(
        "grover2016node2vec", "Grover & Leskovec (KDD 2016 · node2vec)",
        "Aditya Grover, Jure Leskovec", 2016,
        "node2vec: Scalable Feature Learning for Networks",
        "KDD 2016", "https://arxiv.org/abs/1607.00653", "walks (node2vec)",
    ),
    "chen2021owl2vec": Reference(
        "chen2021owl2vec", "Chen et al. (Machine Learning 2021 · OWL2Vec*)",
        "Jiaoyan Chen, Pan Hu, Ernesto Jimenez-Ruiz, Ole Magnus Holter, Denvar Antonyrajah, Ian Horrocks", 2021,
        "OWL2Vec*: Embedding of OWL Ontologies",
        "Machine Learning 110, 1813-1845", "https://arxiv.org/abs/2009.14654",
        "walks / dual_context (+ extra_relationships / synonyms_file)",
    ),
    "halko2011rsvd": Reference(
        "halko2011rsvd", "Halko et al. (SIAM Review 2011 · Randomized SVD)",
        "Nathan Halko, Per-Gunnar Martinsson, Joel A. Tropp", 2011,
        "Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions",
        "SIAM Review 53(2), 217-288", "https://arxiv.org/abs/0909.4061", "svd (randomized SVD solver)",
    ),
    "ou2016hope": Reference(
        "ou2016hope", "Ou et al. (KDD 2016 · HOPE)",
        "Mingdong Ou, Peng Cui, Jian Pei, Ziwei Zhang, Wenwu Zhu", 2016,
        "Asymmetric Transitivity Preserving Graph Embedding",
        "KDD 2016", "https://doi.org/10.1145/2939672.2939751", "svd (matrix=katz)",
    ),
    "yin2019strap": Reference(
        "yin2019strap", "Yin & Wei (KDD 2019 · STRAP)",
        "Yuan Yin, Zhewei Wei", 2019,
        "Scalable Graph Embeddings via Sparse Transpose Proximities",
        "KDD 2019", "https://arxiv.org/abs/1905.07245", "svd (matrix=ppr)",
    ),
    "belkin2001laplacian": Reference(
        "belkin2001laplacian", "Belkin & Niyogi (NeurIPS 2001 / Neural Comput. 2003)",
        "Mikhail Belkin, Partha Niyogi", 2003,
        "Laplacian Eigenmaps for Dimensionality Reduction and Data Representation",
        "Neural Computation 15(6), 1373-1396 (NeurIPS 2001)", "https://doi.org/10.1162/089976603321780317",
        "laplacian",
    ),
    "chen2019fastrp": Reference(
        "chen2019fastrp", "Chen et al. (CIKM 2019 · FastRP)",
        "Haochen Chen, Syed Fahad Sultan, Yingtao Tian, Muhao Chen, Steven Skiena", 2019,
        "Fast and Accurate Network Embeddings via Very Sparse Random Projection",
        "CIKM 2019", "https://arxiv.org/abs/1908.11512", "diffusion (mode=fastrp)",
    ),
    "kipf2016gae": Reference(
        "kipf2016gae", "Kipf & Welling (NeurIPS 2016 Workshop · GAE)",
        "Thomas N. Kipf, Max Welling", 2016,
        "Variational Graph Auto-Encoders",
        "NeurIPS 2016 Bayesian Deep Learning Workshop", "https://arxiv.org/abs/1611.07308",
        "autoencoder (decoder=dot)",
    ),
    "klicpera2019appnp": Reference(
        "klicpera2019appnp", "Klicpera et al. (ICLR 2019 · APPNP)",
        "Johannes Klicpera, Aleksandar Bojchevski, Stephan Günnemann", 2019,
        "Predict then Propagate: Graph Neural Networks meet Personalized PageRank",
        "ICLR 2019", "https://arxiv.org/abs/1810.05997", "autoencoder (decoder=cosine_infonce)",
    ),
    "roy2007erank": Reference(
        "roy2007erank", "Roy & Vetterli (EUSIPCO 2007)",
        "Olivier Roy, Martin Vetterli", 2007,
        "The Effective Rank: A Measure of Effective Dimensionality",
        "EUSIPCO 2007", "https://ieeexplore.ieee.org/document/7098875", "export effective_rank diagnostic",
    ),
}

GEOMETRY_REFERENCES: Dict[str, Tuple[Reference, ...]] = {
    "euclidean": (),
    "poincare": (PAPER_REFERENCES["nickel2017poincare"],),
    "lorentz": (PAPER_REFERENCES["nickel2018lorentz"],),
    "product": (PAPER_REFERENCES["gu2019product"],),
}

GEOMETRY_DESCRIPTIONS: Dict[str, str] = {
    "euclidean": "Flat R^d with straight-line L2 distance (directly ready for linear probes, trees, and MLPs).",
    "poincare": "Hyperbolic space in Poincaré ball coordinates B_c^d (||x|| < 1/sqrt(c); alias: 'hyperbolic').",
    "lorentz": "Hyperbolic space in unbounded Lorentz hyperboloid coordinates L_c^d (exact isometry of Poincaré, zero boundary clamping).",
    "product": "Mixed-curvature Riemannian product manifold combining arbitrary euclidean, poincare, and lorentz blocks via --geometry_param.",
}

_PRODUCT_GEOM_KEYS = frozenset({"blocks", "block_geometries", "block_dims", "block_curvatures", "block_weights"})


def normalize_geometry(geometry: str | None) -> str:
    """Normalize geometry aliases (notably 'poincare' -> canonical internal 'hyperbolic')."""
    if geometry is None:
        return "hyperbolic"
    key = str(geometry).strip().lower()
    if key not in GEOMETRY_ALIASES:
        raise ValueError(
            f"Unknown geometry {geometry!r}. Choose from: euclidean, poincare (alias: hyperbolic), lorentz, product, or both."
        )
    return GEOMETRY_ALIASES[key]


def display_geometry(geometry: str) -> str:
    return "poincare" if geometry == "hyperbolic" else geometry


@dataclass
class ProductGeometryConfig:
    """Independent geometry specification for `--geometry product`."""
    blocks: str | None = None  # Compact form: e.g. "poincare:16@0.05,lorentz:32@0.05,euclidean:16"
    block_geometries: str = "lorentz,euclidean"
    block_dims: str = "auto"
    block_curvatures: str = "auto"
    block_weights: str = "auto"

    def parse_blocks(self, total_dim: int) -> Tuple[list[tuple[int, int]], list[str], list[float], list[float]]:
        if (
            getattr(total_dim, "ndim", 0) != 0
            or isinstance(total_dim, bool)
            or str(getattr(total_dim, "dtype", "")) in ("bool", "torch.bool")
            or type(total_dim).__name__ in ("bool", "bool_")
            or (not isinstance(total_dim, int) and not (hasattr(total_dim, "dtype") and str(total_dim.dtype).startswith(("int", "uint"))))
        ):
            raise ValueError(f"embedding_dim must be a positive integer, got {total_dim!r}")
        total_dim = int(total_dim)
        if total_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if self.blocks is not None:
            if (
                self.block_geometries != "lorentz,euclidean"
                or self.block_dims != "auto"
                or self.block_curvatures != "auto"
                or self.block_weights != "auto"
            ):
                raise ValueError(
                    "Specify either compact product 'blocks' or component keys "
                    "(block_geometries/block_dims/block_curvatures/block_weights), not both"
                )
            # Parse compact syntax: "geom[:dim][@curv][*weight],..." (or JSON list of specs)
            raw_blocks = (
                [str(x).strip() for x in self.blocks if str(x).strip()]
                if isinstance(self.blocks, (list, tuple))
                else [raw_item.strip() for raw_item in str(self.blocks).split(",") if raw_item.strip()]
            )
            geoms, dims, curvs, weights = [], [], [], []
            has_explicit_dim = False
            for item in raw_blocks:
                w = 1.0
                if "*" in item:
                    item, w_s = item.rsplit("*", 1)
                    w = float(w_s.strip())
                c_val: float | None = None
                if "@" in item:
                    item, c_s = item.rsplit("@", 1)
                    c_val = float(c_s.strip())
                d_val: int | None = None
                if ":" in item:
                    item, d_s = item.split(":", 1)
                    d_val = int(d_s.strip())
                    has_explicit_dim = True
                g = normalize_geometry(item)
                if g not in ("euclidean", "hyperbolic", "lorentz"):
                    raise ValueError(f"Unsupported product block geometry {item!r}; choose euclidean, poincare, or lorentz")
                if g == "euclidean" and c_val is not None and c_val != 0.0:
                    raise ValueError(f"Euclidean product block must have zero curvature, got {c_val}")
                geoms.append(g)
                dims.append(d_val)
                curvs.append(0.0 if g == "euclidean" else (0.05 if c_val is None else c_val))
                weights.append(w)
            if not geoms:
                raise ValueError("product geometry 'blocks' must be nonempty")
            if has_explicit_dim:
                if any(d is None for d in dims):
                    raise ValueError("Specify dimensions on either all blocks or none in product 'blocks'")
                dims_i = [int(d) for d in dims]  # type: ignore[arg-type]
            else:
                base, rem = divmod(total_dim, len(geoms))
                dims_i = [base + (1 if i < rem else 0) for i in range(len(geoms))]
            if sum(dims_i) != total_dim or any(d < 1 for d in dims_i):
                raise ValueError(f"Product block dims {dims_i} must be positive and sum to embedding_dim ({total_dim})")
            for g, c in zip(geoms, curvs):
                if g != "euclidean" and (not math.isfinite(c) or c <= 0):
                    raise ValueError(f"Curved product block ({display_geometry(g)}) requires finite positive curvature, got {c}")
            if any(not math.isfinite(w) or w <= 0 for w in weights):
                raise ValueError("Product block weights must be finite positive floats")
            slices, off = [], 0
            for d in dims_i:
                slices.append((off, off + d))
                off += d
            return slices, geoms, curvs, weights

        if isinstance(self.block_geometries, (list, tuple)):
            raw_geoms = [str(g).strip().lower() for g in self.block_geometries if str(g).strip()]
        else:
            raw_geoms = [g.strip().lower() for g in str(self.block_geometries).split(",") if g.strip()]
        if not raw_geoms:
            raise ValueError("product geometry 'block_geometries' must be nonempty")
        geoms = []
        for g in raw_geoms:
            ng = normalize_geometry(g)
            if ng not in ("hyperbolic", "lorentz", "euclidean"):
                raise ValueError(f"Unsupported product block geometry {g!r}; choose euclidean, poincare (hyperbolic), or lorentz")
            geoms.append(ng)
        if isinstance(self.block_dims, str) and self.block_dims.strip().lower() == "auto":
            base, rem = divmod(total_dim, len(geoms))
            dims_i = [base + (1 if i < rem else 0) for i in range(len(geoms))]
            if any(d < 1 for d in dims_i):
                raise ValueError(f"embedding_dim ({total_dim}) must be >= number of product blocks ({len(geoms)})")
        else:
            raw_dims = (
                list(self.block_dims)
                if isinstance(self.block_dims, (list, tuple))
                else [x.strip() for x in str(self.block_dims).split(",") if x.strip()]
            )
            if any(isinstance(x, (bool, float)) or not isinstance(x, (int, str)) for x in raw_dims):
                raise ValueError("product 'block_dims' entries must be positive integers")
            dims_i = [int(x) for x in raw_dims]
            if len(dims_i) != len(geoms) or sum(dims_i) != total_dim or any(d < 1 for d in dims_i):
                raise ValueError(
                    f"product 'block_dims' ({dims_i}) must match block_geometries ({len(geoms)}) and sum to embedding_dim ({total_dim})"
                )
        if isinstance(self.block_curvatures, str) and self.block_curvatures.strip().lower() == "auto":
            curvs = [0.0 if g == "euclidean" else 0.05 for g in geoms]
        else:
            raw_curvs = (
                list(self.block_curvatures)
                if isinstance(self.block_curvatures, (list, tuple))
                else [x.strip() for x in str(self.block_curvatures).split(",") if x.strip()]
            )
            if any(isinstance(x, bool) or not isinstance(x, (int, float, str)) for x in raw_curvs):
                raise ValueError("product 'block_curvatures' entries must be floats")
            try:
                parsed_curvs = [float(x) for x in raw_curvs]
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"product 'block_curvatures' entries must be finite floats: {error}") from error
            if len(parsed_curvs) == 1 and len(geoms) > 1:
                c0 = parsed_curvs[0]
                if not math.isfinite(c0):
                    raise ValueError(f"product 'block_curvatures' must be finite, got {c0}")
                if all(g == "euclidean" for g in geoms):
                    if c0 != 0.0:
                        raise ValueError(f"Euclidean product blocks must have zero curvature, got {c0}")
                    curvs = [0.0] * len(geoms)
                else:
                    if c0 <= 0.0:
                        raise ValueError(f"Curved product blocks require finite positive curvature, got {c0}")
                    curvs = [0.0 if g == "euclidean" else c0 for g in geoms]
            else:
                curvs = parsed_curvs
        if len(curvs) != len(geoms):
            raise ValueError("product 'block_curvatures' count must match block_geometries")
        for g, c in zip(geoms, curvs):
            if g == "euclidean":
                if not math.isfinite(c) or c != 0.0:
                    raise ValueError(f"Euclidean product block must have zero curvature, got {c}")
            elif not math.isfinite(c) or c <= 0:
                raise ValueError(f"Curved product block ({display_geometry(g)}) requires finite positive curvature, got {c}")
        if isinstance(self.block_weights, str) and self.block_weights.strip().lower() == "auto":
            weights = [1.0] * len(geoms)
        else:
            raw_weights = (
                list(self.block_weights)
                if isinstance(self.block_weights, (list, tuple))
                else [x.strip() for x in str(self.block_weights).split(",") if x.strip()]
            )
            if any(isinstance(x, bool) or not isinstance(x, (int, float, str)) for x in raw_weights):
                raise ValueError("product 'block_weights' entries must be positive floats")
            try:
                weights = [float(x) for x in raw_weights]
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"product 'block_weights' entries must be finite positive floats: {error}") from error
            if len(weights) == 1:
                weights = weights * len(geoms)
        if len(weights) != len(geoms) or any((not math.isfinite(w) or w <= 0) for w in weights):
            raise ValueError("product 'block_weights' must be finite positive floats matching block_geometries")
        slices, off = [], 0
        for d in dims_i:
            slices.append((off, off + d))
            off += d
        return slices, geoms, curvs, weights


def resolve_product_geometry(args: Any) -> Tuple[list[tuple[int, int]], list[str], list[float], list[float]]:
    """Resolve `--geometry product` factor blocks from `--geometry_param` (and fallback product keys in `--param`)."""
    raw = parse_param_overrides(None, getattr(args, "geometry_param", None))
    # Also accept product block keys supplied via --method_params / --param for ergonomic compatibility
    m_over = parse_param_overrides(getattr(args, "method_params", None), getattr(args, "param", None))
    merged: Dict[str, Any] = {}
    if "blocks" in m_over and any(k in (_PRODUCT_GEOM_KEYS - {"blocks"}) for k in m_over):
        raise ValueError("Specify either compact product 'blocks' or component keys, not both")
    for k, v in m_over.items():
        if k in _PRODUCT_GEOM_KEYS:
            merged[k] = v
    for k in raw:
        if k not in _PRODUCT_GEOM_KEYS:
            raise ValueError(f"Unknown --geometry_param {k!r}. Allowed: {', '.join(sorted(_PRODUCT_GEOM_KEYS))}")
    if "blocks" in raw and any(k != "blocks" for k in raw):
        raise ValueError("Specify either compact product 'blocks' or component keys in --geometry_param, not both")
    if "blocks" in raw:
        for comp in (_PRODUCT_GEOM_KEYS - {"blocks"}):
            merged.pop(comp, None)
    elif raw:
        merged.pop("blocks", None)
    merged.update(raw)
    cfg = ProductGeometryConfig(**merged)
    raw_dim = getattr(args, "embedding_dim", 16)
    if (
        getattr(raw_dim, "ndim", 0) != 0
        or isinstance(raw_dim, bool)
        or str(getattr(raw_dim, "dtype", "")) in ("bool", "torch.bool")
        or type(raw_dim).__name__ in ("bool", "bool_")
        or not isinstance(raw_dim, int) and not (hasattr(raw_dim, "dtype") and str(raw_dim.dtype).startswith(("int", "uint")))
    ):
        raise ValueError(f"embedding_dim must be a positive integer, got {raw_dim!r}")
    dim_int = int(raw_dim)
    if dim_int < 1:
        raise ValueError(f"embedding_dim must be positive, got {raw_dim!r}")
    return cfg.parse_blocks(dim_int)


# ---------------------------------------------------------------------------
# Axis 2: Typed Sub-Parameter Configs for the 13 Canonical Parent Methods
# ---------------------------------------------------------------------------

@dataclass
class ContrastiveConfig:
    """Parent method: Metric & Contrastive distance learning (Nickel & Kiela 2017/2018; Gu 2019)."""
    pairs: str = "direct"  # "direct" (1-hop `sampled`) | "transitive" (multi-hop `transitive_sampled` / `product_manifold`)
    temperature: float = 1.0
    hop_weighting: str = "none"  # "none" | "inverse"
    target_distance_weight: float = 0.0
    radial_order_weight: float = 0.0
    stress_weight: float = 0.0
    hard_negative_fraction: float = 0.0
    riemannian_grad: bool = True
    init_mode: str = "random"  # "random" | "landmark"
    landmarks: int = 256
    max_hop: int = 8
    samples_per_epoch: int | None = None
    hub_cap: int = 2500

    def validate(self) -> None:
        if self.pairs not in ("direct", "transitive"):
            raise ValueError("contrastive 'pairs' must be 'direct' or 'transitive'")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("contrastive 'temperature' must be finite and positive")
        if self.hop_weighting not in ("none", "inverse"):
            raise ValueError("contrastive 'hop_weighting' must be 'none' or 'inverse'")
        if self.init_mode not in ("random", "landmark"):
            raise ValueError("contrastive 'init_mode' must be 'random' or 'landmark'")
        for name in ("target_distance_weight", "radial_order_weight", "stress_weight"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"contrastive '{name}' must be finite and nonnegative")
        if not (0.0 <= self.hard_negative_fraction <= 1.0):
            raise ValueError("contrastive 'hard_negative_fraction' must lie in [0, 1]")
        if self.max_hop < 1 or self.landmarks < 2 or self.hub_cap < 2:
            raise ValueError("contrastive requires max_hop >= 1, landmarks >= 2, hub_cap >= 2")
        if self.samples_per_epoch is not None and self.samples_per_epoch < 0:
            raise ValueError("contrastive 'samples_per_epoch' must be nonnegative")


@dataclass
class DualContextConfig:
    """Parent method: Decoupled Dual-Context Metric-Hierarchy (Anc2Vec + Stress + Radial IC/Depth + Optional EL++/Lexical)."""
    ancestor_weight: float = 1.0
    local_weight: float = 1.0
    temperature: float = 0.22
    stress_weight: float = 1.2
    depth_weight: float = 0.55
    relation_weight: float = 1.0
    relation_pair_weight: float = 0.14
    lexical_weight: float = 0.25
    disk_weight: float = 0.0  # >0 attaches an explicit disk radius column on any geometry!
    disk_margin: float = 0.5
    riemannian_grad: bool = True
    landmarks: int = 256
    max_hop: int = 6
    hub_cap: int = 2500
    samples_per_epoch: int | None = None

    def validate(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("dual_context 'temperature' must be finite and positive")
        if not math.isfinite(self.disk_margin) or self.disk_margin <= 0:
            raise ValueError("dual_context 'disk_margin' must be finite and positive")
        for name in (
            "ancestor_weight", "local_weight", "stress_weight", "depth_weight",
            "relation_weight", "relation_pair_weight", "lexical_weight", "disk_weight",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"dual_context '{name}' must be finite and nonnegative")
        if self.ancestor_weight + self.local_weight + self.stress_weight + self.depth_weight + self.disk_weight <= 0:
            raise ValueError(
                "dual_context requires at least one positive objective weight "
                "(ancestor_weight, local_weight, stress_weight, depth_weight, or disk_weight)"
            )
        if self.landmarks < 2 or self.max_hop < 1 or self.hub_cap < 2:
            raise ValueError("dual_context requires landmarks >= 2, max_hop >= 1, hub_cap >= 2")
        if self.samples_per_epoch is not None and self.samples_per_epoch < 0:
            raise ValueError("dual_context 'samples_per_epoch' must be nonnegative")


@dataclass
class ConesConfig:
    """Parent method: Hyperbolic Entailment Cones (Poincaré Ganea 2018 or Lorentz MERU 2023)."""
    aperture: float = 0.1
    margin: float = 0.25
    distance_weight: float = 0.15
    stress_weight: float = 0.0
    temperature: float = 1.0
    hard_negative_fraction: float = 0.5
    riemannian_grad: bool = True
    init_mode: str = "transitive"  # "transitive" | "landmark" | "random"
    landmarks: int = 256
    samples_per_epoch: int | None = None

    def validate(self) -> None:
        if not (0.0 < self.aperture < 0.9):
            raise ValueError("cones 'aperture' must lie in (0, 0.9)")
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("cones 'margin' must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("cones 'temperature' must be finite and positive")
        for name in ("distance_weight", "stress_weight"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"cones '{name}' must be finite and nonnegative")
        if not (0.0 <= self.hard_negative_fraction <= 1.0):
            raise ValueError("cones 'hard_negative_fraction' must lie in [0, 1]")
        if self.init_mode not in ("transitive", "landmark", "random"):
            raise ValueError("cones 'init_mode' must be 'transitive', 'landmark', or 'random'")
        if self.landmarks < 2:
            raise ValueError("cones 'landmarks' must be >= 2")
        if self.samples_per_epoch is not None and self.samples_per_epoch < 0:
            raise ValueError("cones 'samples_per_epoch' must be nonnegative")


@dataclass
class DisksConfig:
    """Parent method: Ball / Disk Region Containment in Euclidean (ELEm), Poincaré, or Lorentz (Suzuki 2019)."""
    margin: float = 0.5
    distance_weight: float = 0.8
    stress_weight: float = 0.7
    temperature: float = 0.25
    hard_negative_fraction: float = 0.5
    riemannian_grad: bool = True
    init_mode: str = "landmark"  # "landmark" | "random"
    landmarks: int = 256
    max_hop: int = 5
    samples_per_epoch: int | None = None

    def validate(self) -> None:
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("disks 'margin' must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("disks 'temperature' must be finite and positive")
        for name in ("distance_weight", "stress_weight"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"disks '{name}' must be finite and nonnegative")
        if not (0.0 <= self.hard_negative_fraction <= 1.0):
            raise ValueError("disks 'hard_negative_fraction' must lie in [0, 1]")
        if self.init_mode not in ("landmark", "random"):
            raise ValueError("disks 'init_mode' must be 'landmark' or 'random'")
        if self.landmarks < 2 or self.max_hop < 1:
            raise ValueError("disks requires landmarks >= 2 and max_hop >= 1")
        if self.samples_per_epoch is not None and self.samples_per_epoch < 0:
            raise ValueError("disks 'samples_per_epoch' must be nonnegative")


@dataclass
class BoxesConfig:
    """Parent method: Smooth Gumbel Box Embeddings (Dasgupta 2020) & Box²EL/TransBox (WWW 2024/2025)."""
    beta: float = 0.05
    temp: float = 0.25
    center_metric_weight: float = 0.0
    stress_weight: float = 0.0
    relation_weight: float = 0.6
    relation_pair_weight: float = 0.3
    temperature: float = 0.25
    hard_negative_fraction: float = 0.5
    landmarks: int = 256
    samples_per_epoch: int | None = None

    def validate(self) -> None:
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("boxes 'beta' must be finite and positive")
        if not math.isfinite(self.temp) or self.temp <= 0:
            raise ValueError("boxes 'temp' must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("boxes 'temperature' must be finite and positive")
        for name in ("center_metric_weight", "stress_weight", "relation_weight", "relation_pair_weight"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"boxes '{name}' must be finite and nonnegative")
        if not (0.0 <= self.hard_negative_fraction <= 1.0):
            raise ValueError("boxes 'hard_negative_fraction' must lie in [0, 1]")
        if self.landmarks < 2:
            raise ValueError("boxes 'landmarks' must be >= 2")
        if self.samples_per_epoch is not None and self.samples_per_epoch < 0:
            raise ValueError("boxes 'samples_per_epoch' must be nonnegative")


@dataclass
class OrderConfig:
    """Parent method: Coordinate-wise Partial Order (random topological sorts or learned Vendrov cones)."""
    mode: str = "linext"  # "linext" | "vendrov"
    margin: float = 0.2
    epochs: int = 30
    lr: float = 0.02
    local_pull_weight: float = 0.05
    hard_negative_fraction: float = 0.5
    samples_per_epoch: int | None = None

    def validate(self) -> None:
        if self.mode not in ("linext", "vendrov"):
            raise ValueError("order 'mode' must be 'linext' or 'vendrov'")
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("order 'margin' must be finite and positive")
        if self.epochs < 1 or not math.isfinite(self.lr) or not (0.0 < self.lr <= 1e35):
            raise ValueError("order 'epochs' >= 1 and positive finite 'lr' <= 1e35 required")
        if not math.isfinite(self.local_pull_weight) or self.local_pull_weight < 0:
            raise ValueError("order 'local_pull_weight' must be finite and nonnegative")
        if not (0.0 <= self.hard_negative_fraction <= 1.0):
            raise ValueError("order 'hard_negative_fraction' must lie in [0, 1]")
        if self.samples_per_epoch is not None and self.samples_per_epoch < 0:
            raise ValueError("order 'samples_per_epoch' must be nonnegative")


@dataclass
class LandmarkConfig:
    """Parent method: Shortest-Path Landmark Projection (LMDS / L-Hydra / Hydra+ across all 4 geometries)."""
    landmarks: int | None = None
    edge_length: float | None = None
    refine_epochs: int = 0  # 0 = pure closed-form LMDS / L-Hydra; >0 = Hydra+ local refinement
    refine_lr: float = 0.025
    temperature: float = 0.22
    stress_weight: float = 0.8
    hard_negative_fraction: float = 0.0
    jitter: float = 0.01

    def validate(self) -> None:
        if self.landmarks is not None and self.landmarks < 2:
            raise ValueError("landmark 'landmarks' must be >= 2")
        if self.edge_length is not None and (not math.isfinite(self.edge_length) or self.edge_length <= 0):
            raise ValueError("landmark 'edge_length' must be finite and positive")
        if self.refine_epochs < 0:
            raise ValueError("landmark 'refine_epochs' must be nonnegative")
        if not math.isfinite(self.refine_lr) or not (0.0 < self.refine_lr <= 1e35):
            raise ValueError("landmark 'refine_lr' must be finite, positive, and <= 1e35")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("landmark 'temperature' must be finite and positive")
        if not math.isfinite(self.stress_weight) or self.stress_weight < 0:
            raise ValueError("landmark 'stress_weight' must be finite and nonnegative")
        if not (0.0 <= self.hard_negative_fraction <= 1.0):
            raise ValueError("landmark 'hard_negative_fraction' must lie in [0, 1]")
        if not math.isfinite(self.jitter) or self.jitter < 0:
            raise ValueError("landmark 'jitter' must be finite and nonnegative")


@dataclass
class WalksConfig:
    """Parent method: Random-Walk Skip-Gram (DeepWalk, node2vec, degree-penalized walks, and OWL2Vec*)."""
    walks_per_node: int = 4
    walk_length: int = 24
    window: int = 5
    epochs: int = 5
    negatives: int = 5
    fresh_epochs: bool = False
    return_p: float = 1.0
    inout_q: float = 1.0
    objective: str = "auto"  # "auto" (HS when uniform & no penalty/extras) | "hs" | "ns"
    degree_penalty: float = 0.0
    subsample: float = 0.0
    include_relations: bool = True
    include_lexical: bool = True
    hub_cap: int = 2500

    def validate(self) -> None:
        if not 2 <= self.walk_length <= 10000 or not 1 <= self.window < self.walk_length:
            raise ValueError("walk_length must be 2-10000 and window must be positive and smaller than walk_length")
        if min(self.walks_per_node, self.epochs) < 1 or max(self.walks_per_node, self.epochs) >= (1 << 31):
            raise ValueError("walks_per_node and epochs must be positive 32-bit integers")
        if not (0 <= self.negatives <= 10000):
            raise ValueError("negatives must lie in [0, 10000]")
        if self.objective not in ("auto", "hs", "ns"):
            raise ValueError("walks 'objective' must be 'auto', 'hs', or 'ns'")
        uses_ns = self.objective == "ns" or (
            self.objective == "auto"
            and (self.return_p != 1.0 or self.inout_q != 1.0 or self.degree_penalty > 0.0 or self.subsample > 0.0)
        )
        if uses_ns and self.negatives < 1:
            raise ValueError("walks with negative sampling ('ns' / node2vec / biased / degree-penalized) requires positive negatives")
        if not all(math.isfinite(x) and x > 0 and math.isfinite(1.0 / x) for x in (self.return_p, self.inout_q)):
            raise ValueError("return_p and inout_q must be finite and positive with finite reciprocals")
        if not math.isfinite(self.degree_penalty) or not (0.0 <= self.degree_penalty <= 2.0):
            raise ValueError("degree_penalty must lie in [0, 2]")
        if not math.isfinite(self.subsample) or not (0.0 <= self.subsample < 1.0):
            raise ValueError("subsample must lie in [0, 1)")
        if not (2 <= self.hub_cap < (1 << 31)):
            raise ValueError("hub_cap must lie in [2, 2^31 - 1]")


@dataclass
class SVDConfig:
    """Parent method: Closed-Form Matrix Factorization SVD (adjacency, IC-weighted TC, Katz HOPE, STRAP-PPR)."""
    matrix: str = "ic_tc"  # "adjacency" | "ic_tc" | "katz" | "ppr"
    svd_iterations: int = 3
    # adjacency options
    normalize: bool = False
    two_hop_weight: float = 0.5
    row_normalize: bool = True
    # ic_tc options
    ic_gamma: float = 1.5
    ic_norm_scale: float = 0.7
    # katz / ppr (HOPE / STRAP) options
    katz_beta: float = 0.1
    ppr_alpha: float = 0.25
    ppr_steps: int = 8
    mode: str | None = None  # optional legacy alias inside hope: "katz" | "strap_ppr"

    def __post_init__(self) -> None:
        if self.mode == "katz":
            self.matrix = "katz"
        elif self.mode == "strap_ppr":
            self.matrix = "ppr"

    def validate(self) -> None:
        if self.mode is not None and self.mode not in ("katz", "strap_ppr"):
            raise ValueError("hope 'mode' must be 'katz' or 'strap_ppr'")
        if self.matrix not in ("adjacency", "ic_tc", "katz", "ppr"):
            raise ValueError("svd 'matrix' must be 'adjacency', 'ic_tc', 'katz', or 'ppr'")
        if not (0 <= self.svd_iterations < (1 << 31)):
            raise ValueError("svd 'svd_iterations' must be a nonnegative 32-bit integer")
        if not math.isfinite(self.two_hop_weight) or self.two_hop_weight < 0:
            raise ValueError("svd 'two_hop_weight' must be finite and nonnegative")
        if not math.isfinite(self.ic_gamma) or self.ic_gamma < 0:
            raise ValueError("svd 'ic_gamma' must be finite and nonnegative")
        if not math.isfinite(self.ic_norm_scale) or not (0.0 <= self.ic_norm_scale <= 1.0):
            raise ValueError("svd 'ic_norm_scale' must lie in [0, 1]")
        if not math.isfinite(self.katz_beta) or self.katz_beta <= 0:
            raise ValueError("svd 'katz_beta' must be finite and positive")
        if not (0.0 < self.ppr_alpha < 1.0) or not (1 <= self.ppr_steps < (1 << 31)):
            raise ValueError("svd 'ppr_alpha' must lie in (0, 1) and 'ppr_steps' in [1, 2^31 - 1]")


@dataclass
class LaplacianConfig:
    """Parent method: Laplacian Eigenmaps (bottom eigenvectors of symmetric normalized Laplacian)."""
    tolerance: float = 1e-5
    iterations: int = 300

    def validate(self) -> None:
        if not (0.0 < self.tolerance < 1.0 and 0 < self.iterations < (1 << 31)):
            raise ValueError("laplacian requires tolerance in (0, 1) and iterations in [1, 2^31 - 1]")


@dataclass
class DiffusionConfig:
    """Parent method: Closed-Form Random-Feature Graph Diffusion (FastRP or directed Ancestor pooling)."""
    mode: str = "fastrp"  # "fastrp" | "ancestor"
    diffusion_steps: int = 3
    # fastrp options
    degree_exponent: float = -0.5
    identity_mix: float = 0.0
    hop_weighting: str = "uniform"  # "uniform" | "geometric"
    per_hop_normalize: bool = False
    # ancestor options
    decay: float = 0.5
    mix: float = 0.5

    def validate(self) -> None:
        if self.mode not in ("fastrp", "ancestor"):
            raise ValueError("diffusion 'mode' must be 'fastrp' or 'ancestor'")
        if not (1 <= self.diffusion_steps < (1 << 31)):
            raise ValueError("diffusion 'diffusion_steps' must lie in [1, 2^31 - 1]")
        if not math.isfinite(self.degree_exponent):
            raise ValueError("diffusion 'degree_exponent' must be finite")
        if not (0.0 <= self.identity_mix <= 1.0):
            raise ValueError("diffusion 'identity_mix' must lie in [0, 1]")
        if self.hop_weighting not in ("uniform", "geometric"):
            raise ValueError("diffusion 'hop_weighting' must be 'uniform' or 'geometric'")
        if not (0.0 <= self.mix <= 1.0 and 0.0 < self.decay <= 1.0):
            raise ValueError("ancestor 'mix' (ancestor_mix) must lie in [0, 1] and 'decay' (ancestor_decay) in (0, 1]")


@dataclass
class AutoencoderConfig:
    """Parent method: Graph Neural Autoencoder (2-layer GCN dot decoder or APPNP residual + Cosine InfoNCE)."""
    hidden: int = 32
    epochs: int = 50
    lr: float = 0.01
    edge_budget: int = 32768
    negatives: int = 1
    decoder: str = "dot"  # "dot" | "cosine_infonce"
    appnp_alpha: float = 0.35
    appnp_steps: int = 2
    temperature: float = 0.12

    def validate(self) -> None:
        if self.decoder not in ("dot", "cosine_infonce"):
            raise ValueError("autoencoder 'decoder' must be 'dot' or 'cosine_infonce'")
        if min(self.hidden, self.epochs, self.edge_budget, self.negatives) < 1 or max(self.hidden, self.epochs, self.edge_budget, self.negatives) >= (1 << 31):
            raise ValueError("autoencoder hidden, epochs, edge_budget, negatives must be positive 32-bit integers")
        if not math.isfinite(self.lr) or not (0.0 < self.lr <= 1e35):
            raise ValueError("autoencoder 'lr' must be finite, positive, and <= 1e35")
        if not (0.0 < self.appnp_alpha < 1.0) or not (1 <= self.appnp_steps < (1 << 31)):
            raise ValueError("autoencoder 'appnp_alpha' in (0, 1) and 'appnp_steps' in [1, 2^31 - 1] required")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("autoencoder 'temperature' must be finite and positive")


@dataclass
class RandomConfig:
    """Null control: seeded Gaussian vectors keyed by concept ID (edge-independent)."""
    def validate(self) -> None:
        pass


# Backward-compatible class aliases
SampledConfig = ContrastiveConfig
TransitiveSampledConfig = ContrastiveConfig
EntailmentConesConfig = ConesConfig
HyperbolicDiskConfig = DisksConfig
GumbelBoxesConfig = BoxesConfig
WalkConfig = WalksConfig
FastRPConfig = DiffusionConfig
AncestorConfig = DiffusionConfig
HopeConfig = SVDConfig
AdjacencySVDConfig = SVDConfig
ICTCSVDConfig = SVDConfig
GraphAutoencoderConfig = AutoencoderConfig
ProductManifoldConfig = ProductGeometryConfig


# ---------------------------------------------------------------------------
# Hierarchical Registry: 6 Families -> 13 Canonical Parents -> 14 Presets
# ---------------------------------------------------------------------------

METHOD_FAMILIES: Dict[str, str] = {
    "contrastive": "Metric & Contrastive Learning (pull connected pairs closer than negatives in any geometry)",
    "region": "Asymmetric Region & Partial-Order Embeddings (directed containment via cones, disks, boxes, or orthants)",
    "landmark": "Shortest-Path Landmark Projection (spectral MDS / L-Hydra with optional Hydra+ local refinement)",
    "walks": "Random-Walk Skip-Gram (DeepWalk, node2vec, degree-penalized walks, and OWL2Vec*)",
    "spectral": "Closed-Form Spectral Factorization & Diffusion (SVD of proximity matrices, Laplacian, FastRP, Ancestor)",
    "neural": "Graph Neural Autoencoder & Null Controls (GCN / APPNP-InfoNCE and random identity control)",
}


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str
    geometries: Tuple[str, ...]
    config_cls: Type[Any]
    legacy_arg_map: Mapping[str, str]
    description: str
    references: Tuple[Reference, ...] = ()
    provenance_note: str = ""


@dataclass(frozen=True)
class MethodPreset:
    name: str
    parent: str
    preset_params: Mapping[str, Any]
    description: str
    geometries_override: Tuple[str, ...] | None = None
    ignored_legacy_args: Tuple[str, ...] = ()
    references: Tuple[Reference, ...] | None = None


PARENT_METHODS: Dict[str, MethodSpec] = {
    # 1. Contrastive & Metric
    "contrastive": MethodSpec(
        "contrastive", "contrastive", ("euclidean", "hyperbolic", "lorentz", "product", "both"), ContrastiveConfig,
        {"transitive_samples_per_epoch": "samples_per_epoch", "landmarks": "landmarks"},
        "Nickel & Kiela contrastive distance learning (pairs=direct or pairs=transitive) across all 4 geometries.",
        references=(
            PAPER_REFERENCES["nickel2017poincare"],
            PAPER_REFERENCES["nickel2018lorentz"],
            PAPER_REFERENCES["gu2019product"],
        ),
    ),
    "dual_context": MethodSpec(
        "dual_context", "contrastive", ("euclidean", "hyperbolic", "lorentz", "product", "both"), DualContextConfig,
        {"transitive_samples_per_epoch": "samples_per_epoch", "landmarks": "landmarks"},
        "Decoupled Dual-Context Metric-Hierarchy (Anc2Vec + stress + radial IC/depth + optional EL++/lexical) across all 4 geometries.",
        references=(
            PAPER_REFERENCES["edera2022anc2vec"],
            PAPER_REFERENCES["sanchez2011ic"],
            PAPER_REFERENCES["chen2021owl2vec"],
        ),
        provenance_note="OHDSI/context composite combining Anc2Vec dual ancestor-context, Sánchez intrinsic IC, landmark stress, and optional OWL2Vec*-style EL++/lexical context.",
    ),
    # 2. Asymmetric Regions & Partial Order
    "cones": MethodSpec(
        "cones", "region", ("hyperbolic", "lorentz"), ConesConfig,
        {"cone_aperture": "aperture", "cone_margin": "margin", "cone_distance_weight": "distance_weight",
         "transitive_samples_per_epoch": "samples_per_epoch", "landmarks": "landmarks"},
        "Hyperbolic entailment cones in Poincaré ball (Ganea 2018) or Lorentz hyperboloid (MERU, Desai et al. 2023).",
        references=(
            PAPER_REFERENCES["ganea2018cones"],
            PAPER_REFERENCES["desai2023meru"],
        ),
    ),
    "disks": MethodSpec(
        "disks", "region", ("euclidean", "hyperbolic", "lorentz", "both"), DisksConfig,
        {"transitive_samples_per_epoch": "samples_per_epoch", "landmarks": "landmarks"},
        "Ball / Disk containment (center + radius) in Euclidean (ELEm), Poincaré, or Lorentz space (Suzuki et al. 2019).",
        references=(
            PAPER_REFERENCES["suzuki2019disks"],
            PAPER_REFERENCES["kulmanov2019elem"],
        ),
    ),
    "boxes": MethodSpec(
        "boxes", "region", ("euclidean",), BoxesConfig,
        {"box_beta": "beta", "box_temp": "temp", "transitive_samples_per_epoch": "samples_per_epoch",
         "landmarks": "landmarks"},
        "Smooth Gumbel Box embeddings (Dasgupta et al. 2020) with optional center metric and Box²EL/TransBox EL++ role bumps.",
        references=(
            PAPER_REFERENCES["dasgupta2020gumbel"],
            PAPER_REFERENCES["jackermeier2024box2el"],
            PAPER_REFERENCES["yang2025transbox"],
        ),
    ),
    "order": MethodSpec(
        "order", "region", ("euclidean",), OrderConfig,
        {"transitive_samples_per_epoch": "samples_per_epoch"},
        "Coordinate-wise partial order: random topological sorts (mode=linext) or learned Vendrov cones (mode=vendrov).",
        references=(
            PAPER_REFERENCES["dushnik1941order"],
            PAPER_REFERENCES["vendrov2016order"],
        ),
    ),
    # 3. Landmark Projection
    "landmark": MethodSpec(
        "landmark", "landmark", ("euclidean", "hyperbolic", "lorentz", "product", "both"), LandmarkConfig,
        {"landmarks": "landmarks", "landmark_edge_length": "edge_length"},
        "Closed-form Landmark MDS / L-Hydra across all 4 geometries with optional Hydra+ refinement (refine_epochs>0).",
        references=(
            PAPER_REFERENCES["desilva2004lmds"],
            PAPER_REFERENCES["kellerressel2022lhydra"],
            PAPER_REFERENCES["kellerressel2020hydra"],
        ),
    ),
    # 4. Random Walks
    "walks": MethodSpec(
        "walks", "walks", ("euclidean",), WalksConfig,
        {"walks_per_node": "walks_per_node", "walk_length": "walk_length", "walk_window": "window",
         "walk_epochs": "epochs", "walk_negatives": "negatives", "walk_fresh_epochs": "fresh_epochs",
         "return_p": "return_p", "inout_q": "inout_q"},
        "Skip-Gram random walks unifying DeepWalk (p=1,q=1), node2vec (p,q), anti-hub walks, and OWL2Vec*.",
        references=(
            PAPER_REFERENCES["perozzi2014deepwalk"],
            PAPER_REFERENCES["grover2016node2vec"],
            PAPER_REFERENCES["chen2021owl2vec"],
        ),
    ),
    # 5. Closed-Form Spectral & Diffusion
    "svd": MethodSpec(
        "svd", "spectral", ("euclidean",), SVDConfig,
        {"svd_iterations": "svd_iterations", "katz_beta": "katz_beta"},
        "Closed-form SVD of graph operators: matrix=ic_tc (IC-TC-SVD), adjacency (raw/2-hop), katz (HOPE), or ppr (STRAP-PPR).",
        references=(
            PAPER_REFERENCES["halko2011rsvd"],
            PAPER_REFERENCES["sanchez2011ic"],
            PAPER_REFERENCES["ou2016hope"],
            PAPER_REFERENCES["yin2019strap"],
        ),
        provenance_note="ic_tc_svd is an OHDSI/context closed-form adaptation applying randomized SVD (Halko et al. 2011) to the Sánchez (2011) IC-weighted transitive-closure matrix.",
    ),
    "laplacian": MethodSpec(
        "laplacian", "spectral", ("euclidean",), LaplacianConfig,
        {"spectral_tolerance": "tolerance", "spectral_iterations": "iterations"},
        "Laplacian Eigenmaps (bottom eigenvectors of symmetric normalized graph Laplacian).",
        references=(PAPER_REFERENCES["belkin2001laplacian"],),
    ),
    "diffusion": MethodSpec(
        "diffusion", "spectral", ("euclidean",), DiffusionConfig,
        {"diffusion_steps": "diffusion_steps", "degree_exponent": "degree_exponent",
         "fastrp_identity_mix": "identity_mix", "ancestor_decay": "decay", "ancestor_mix": "mix"},
        "Closed-form feature diffusion: mode=fastrp (undirected ternary) or mode=ancestor (directed parent pooling).",
        references=(PAPER_REFERENCES["chen2019fastrp"],),
        provenance_note="mode=fastrp implements FastRP (Chen et al. 2019); mode=ancestor is an OHDSI/context directed all-parent random-feature pooling baseline.",
    ),
    # 6. Neural GAE & Null Control
    "autoencoder": MethodSpec(
        "autoencoder", "neural", ("euclidean",), AutoencoderConfig,
        {"gae_hidden": "hidden", "gae_epochs": "epochs", "gae_lr": "lr",
         "gae_edge_budget": "edge_budget", "gae_negatives": "negatives"},
        "Graph Autoencoder: 2-layer GCN dot decoder (decoder=dot) or APPNP residual + Cosine InfoNCE (decoder=cosine_infonce).",
        references=(
            PAPER_REFERENCES["kipf2016gae"],
            PAPER_REFERENCES["klicpera2019appnp"],
        ),
    ),
    "random": MethodSpec(
        "random", "neural", ("euclidean",), RandomConfig,
        {},
        "Zero-structure Gaussian null control keyed by concept ID.",
        references=(),
        provenance_note="OHDSI/context edge-independent seeded Gaussian null control (not a graph embedding paper).",
    ),
}


METHOD_PRESETS: Dict[str, MethodPreset] = {
    "sampled": MethodPreset(
        "sampled", "contrastive", {"pairs": "direct"},
        "1-hop contrastive distance preset (Nickel & Kiela).",
        references=(PAPER_REFERENCES["nickel2017poincare"], PAPER_REFERENCES["nickel2018lorentz"]),
    ),
    "transitive_sampled": MethodPreset(
        "transitive_sampled", "contrastive", {"pairs": "transitive"},
        "Multi-hop transitive-closure contrastive preset (Nickel & Kiela).",
        references=(PAPER_REFERENCES["nickel2017poincare"], PAPER_REFERENCES["nickel2018lorentz"]),
    ),
    "product_manifold": MethodPreset(
        "product_manifold", "contrastive",
        {"pairs": "transitive", "hop_weighting": "inverse", "temperature": 0.25, "stress_weight": 0.8, "radial_order_weight": 0.4},
        "Product-space multi-hop contrastive preset (Gu et al., ICLR 2019).",
        geometries_override=("product",),
        references=(PAPER_REFERENCES["gu2019product"],),
    ),
    "entailment_cones": MethodPreset("entailment_cones", "cones", {}, "Alias for parent method 'cones'."),
    "hyperbolic_disk": MethodPreset(
        "hyperbolic_disk", "disks", {},
        "Alias for parent method 'disks' (Suzuki et al., ICML 2019).",
        references=(PAPER_REFERENCES["suzuki2019disks"], PAPER_REFERENCES["kulmanov2019elem"]),
    ),
    "gumbel_boxes": MethodPreset("gumbel_boxes", "boxes", {}, "Alias for parent method 'boxes'."),
    "deepwalk": MethodPreset(
        "deepwalk", "walks", {"return_p": 1.0, "inout_q": 1.0, "objective": "auto"},
        "Uniform unbiased walks preset (Perozzi et al., KDD 2014).",
        ignored_legacy_args=("return_p", "inout_q"),
        references=(PAPER_REFERENCES["perozzi2014deepwalk"],),
    ),
    "node2vec": MethodPreset(
        "node2vec", "walks", {"return_p": 1.0, "inout_q": 0.5, "objective": "ns"},
        "Biased 2nd-order walks preset (Grover & Leskovec, KDD 2016).",
        references=(PAPER_REFERENCES["grover2016node2vec"],),
    ),
    "adjacency_svd": MethodPreset(
        "adjacency_svd", "svd", {"matrix": "adjacency"},
        "Truncated SVD of undirected adjacency preset (Halko et al., 2011).",
        references=(PAPER_REFERENCES["halko2011rsvd"],),
    ),
    "ic_tc_svd": MethodPreset(
        "ic_tc_svd", "svd", {"matrix": "ic_tc"},
        "Intrinsic Sánchez IC-weighted transitive-closure SVD preset.",
        references=(PAPER_REFERENCES["sanchez2011ic"], PAPER_REFERENCES["halko2011rsvd"]),
    ),
    "hope": MethodPreset(
        "hope", "svd", {"matrix": "katz"},
        "Asymmetric dual-role [U, V] Katz/STRAP-PPR SVD preset (Ou et al., 2016; Yin & Wei, 2019).",
        references=(PAPER_REFERENCES["ou2016hope"], PAPER_REFERENCES["yin2019strap"]),
    ),
    "fastrp": MethodPreset(
        "fastrp", "diffusion", {"mode": "fastrp"},
        "Fast Random Projection undirected diffusion preset (Chen et al., CIKM 2019).",
        references=(PAPER_REFERENCES["chen2019fastrp"],),
    ),
    "ancestor": MethodPreset(
        "ancestor", "diffusion", {"mode": "ancestor"},
        "Directed all-parent ancestor diffusion baseline (OHDSI/context).",
        references=(),
    ),
    "graph_autoencoder": MethodPreset("graph_autoencoder", "autoencoder", {}, "Alias for parent method 'autoencoder'."),
}


def method_references(
    method: str,
    geometry: str | None = None,
    *,
    config: Any | None = None,
    has_extra_relations: bool = False,
    has_lexical: bool = False,
) -> Tuple[Reference, ...]:
    """Return deduplicated verified paper references for `method`, optionally narrowed by `geometry` and `config`.

    When `geometry` and `config` are both omitted, returns the full reference set associated with
    the canonical parent method (or named preset). When `geometry` and/or `config` are supplied,
    selects only the papers corresponding to that exact geometry and parameter regime.
    """
    spec, preset = resolve_method_spec(method)
    parent = spec.name
    g_disp = display_geometry(normalize_geometry(geometry)) if geometry is not None else None
    P = PAPER_REFERENCES

    def _param(name: str, default: Any = None) -> Any:
        if config is not None and hasattr(config, name):
            return getattr(config, name)
        if preset is not None and name in preset.preset_params:
            return preset.preset_params[name]
        return default

    keys: list[str] = []
    if geometry is None and config is None:
        base = preset.references if (preset is not None and preset.references is not None) else spec.references
        keys.extend(r.key for r in base)
    elif parent == "contrastive":
        if g_disp == "lorentz":
            keys.append("nickel2018lorentz")
        elif g_disp == "product":
            keys.extend(["gu2019product", "nickel2017poincare", "nickel2018lorentz"])
        else:
            keys.append("nickel2017poincare")
    elif parent == "dual_context":
        keys.extend(["edera2022anc2vec", "sanchez2011ic"])
        if has_extra_relations or has_lexical:
            keys.append("chen2021owl2vec")
        if (_param("disk_weight", 0.0) or 0.0) > 0:
            keys.append("kulmanov2019elem" if g_disp == "euclidean" else "suzuki2019disks")
    elif parent == "cones":
        if g_disp == "lorentz":
            keys.extend(["desai2023meru", "ganea2018cones"])
        elif g_disp == "poincare":
            keys.append("ganea2018cones")
        else:
            keys.extend(["ganea2018cones", "desai2023meru"])
    elif parent == "disks":
        if g_disp == "euclidean":
            keys.append("kulmanov2019elem")
        elif g_disp in ("poincare", "lorentz"):
            keys.append("suzuki2019disks")
        else:
            keys.extend(["suzuki2019disks", "kulmanov2019elem"])
    elif parent == "boxes":
        keys.append("dasgupta2020gumbel")
        if has_extra_relations or config is None:
            keys.extend(["jackermeier2024box2el", "yang2025transbox"])
    elif parent == "order":
        mode = _param("mode", None)
        if mode == "linext":
            keys.append("dushnik1941order")
        elif mode == "vendrov":
            keys.append("vendrov2016order")
        else:
            keys.extend(["dushnik1941order", "vendrov2016order"])
    elif parent == "landmark":
        refine = _param("refine_epochs", 0) or 0
        if g_disp == "euclidean":
            keys.append("desilva2004lmds")
        elif g_disp in ("poincare", "lorentz"):
            keys.append("kellerressel2022lhydra")
            if refine > 0 or config is None:
                keys.append("kellerressel2020hydra")
        elif g_disp == "product":
            keys.extend(["desilva2004lmds", "kellerressel2022lhydra", "gu2019product"])
            if refine > 0:
                keys.append("kellerressel2020hydra")
        else:
            keys.extend(["desilva2004lmds", "kellerressel2022lhydra", "kellerressel2020hydra"])
    elif parent == "walks":
        if (has_extra_relations and _param("include_relations", True)) or (has_lexical and _param("include_lexical", True)):
            keys.append("chen2021owl2vec")
        p_val = _param("return_p", 1.0)
        q_val = _param("inout_q", 1.0)
        obj = _param("objective", "auto")
        if preset is not None and preset.name == "deepwalk" and config is None:
            keys.append("perozzi2014deepwalk")
        elif preset is not None and preset.name == "node2vec" and config is None:
            keys.append("grover2016node2vec")
        elif p_val == 1.0 and q_val == 1.0 and obj != "ns":
            keys.append("perozzi2014deepwalk")
        else:
            keys.append("grover2016node2vec")
    elif parent == "svd":
        mat = _param("matrix", None)
        if mat == "ic_tc":
            keys.extend(["sanchez2011ic", "halko2011rsvd"])
        elif mat == "adjacency":
            keys.append("halko2011rsvd")
        elif mat == "katz":
            keys.extend(["ou2016hope", "halko2011rsvd"])
        elif mat == "ppr":
            keys.extend(["yin2019strap", "halko2011rsvd"])
        else:
            keys.extend(r.key for r in spec.references)
    elif parent == "laplacian":
        keys.append("belkin2001laplacian")
    elif parent == "diffusion":
        mode = _param("mode", None)
        if mode == "fastrp":
            keys.append("chen2019fastrp")
        elif mode == "ancestor":
            pass  # OHDSI/context original baseline
        else:
            keys.append("chen2019fastrp")
    elif parent == "autoencoder":
        dec = _param("decoder", None)
        if dec == "dot":
            keys.append("kipf2016gae")
        elif dec == "cosine_infonce":
            keys.extend(["klicpera2019appnp", "kipf2016gae"])
        else:
            keys.extend(["kipf2016gae", "klicpera2019appnp"])
    elif parent == "random":
        pass  # OHDSI/context null control

    seen: Dict[str, Reference] = {}
    for k in keys:
        seen.setdefault(k, P[k])
    if g_disp is not None:
        for ref in GEOMETRY_REFERENCES.get(g_disp, ()):
            seen.setdefault(ref.key, ref)
    return tuple(seen.values())


def resolve_method_spec(method: str) -> Tuple[MethodSpec, MethodPreset | None]:
    """Return `(parent_spec, preset_or_None)` for any canonical parent method or named preset."""
    if not isinstance(method, str):
        raise ValueError(f"training_method must be a string, got {method!r}")
    if method in PARENT_METHODS:
        return PARENT_METHODS[method], None
    if method in METHOD_PRESETS:
        preset = METHOD_PRESETS[method]
        return PARENT_METHODS[preset.parent], preset
    valid = ", ".join((*PARENT_METHODS.keys(), *METHOD_PRESETS.keys()))
    raise ValueError(f"Unknown training_method {method!r}. Valid methods/presets: {valid}")


def allowed_geometries(method: str) -> Tuple[str, ...]:
    spec, preset = resolve_method_spec(method)
    return preset.geometries_override if (preset and preset.geometries_override) else spec.geometries


# Unified lookup map for callers expecting METHOD_SPECS[name]
METHOD_SPECS: Dict[str, MethodSpec] = {
    **PARENT_METHODS,
    **{
        pname: MethodSpec(
            pname,
            PARENT_METHODS[pr.parent].family,
            pr.geometries_override or PARENT_METHODS[pr.parent].geometries,
            PARENT_METHODS[pr.parent].config_cls,
            PARENT_METHODS[pr.parent].legacy_arg_map,
            pr.description,
            references=pr.references if pr.references is not None else PARENT_METHODS[pr.parent].references,
            provenance_note=PARENT_METHODS[pr.parent].provenance_note,
        )
        for pname, pr in METHOD_PRESETS.items()
    },
}

CANONICAL_METHOD_NAMES: Tuple[str, ...] = tuple(PARENT_METHODS.keys())
PRESET_METHOD_NAMES: Tuple[str, ...] = tuple(METHOD_PRESETS.keys())
# Classic 19 historical + new benchmark names retained for panel/ranking completeness checks
ALL_METHOD_NAMES: Tuple[str, ...] = (
    "sampled", "transitive_sampled", "dual_context", "product_manifold",
    "entailment_cones", "gumbel_boxes", "hyperbolic_disk", "order",
    "landmark",
    "deepwalk", "node2vec",
    "ic_tc_svd", "adjacency_svd", "hope", "laplacian", "fastrp", "ancestor",
    "graph_autoencoder", "random",
)


def _coerce_value(raw: Any, default_val: Any, field_name: str, field_type: Any) -> Any:
    ann = str(field_type)
    allow_none = default_val is None or "None" in ann
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"Parameter '{field_name}' cannot be None")
    if isinstance(raw, str):
        txt = raw.strip()
        if txt.lower() in ("none", "null"):
            if allow_none:
                return None
            if isinstance(default_val, str):
                return txt
            raise ValueError(f"Parameter '{field_name}' cannot be None")
        if isinstance(default_val, bool):
            low = txt.lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off"):
                return False
            raise ValueError(f"Expected boolean for parameter '{field_name}', got {raw!r}")
        if isinstance(default_val, int):
            ival = int(txt)
            if not (-(1 << 63) <= ival < (1 << 63)):
                raise ValueError(f"Integer parameter '{field_name}' outside 64-bit range: {raw!r}")
            return ival
        if isinstance(default_val, float):
            try:
                return float(txt)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Expected finite float for parameter '{field_name}', got {raw!r}") from error
        if default_val is None:
            if "int" in ann and "float" not in ann:
                ival = int(txt)
                if not (-(1 << 63) <= ival < (1 << 63)):
                    raise ValueError(f"Integer parameter '{field_name}' outside 64-bit range: {raw!r}")
                return ival
            if "float" in ann:
                try:
                    return float(txt)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"Expected finite float for parameter '{field_name}', got {raw!r}") from error
            return txt
        return txt
    # Non-string values (e.g., decoded from --method_params JSON / dict)
    if isinstance(default_val, bool):
        if isinstance(raw, bool):
            return raw
        raise ValueError(f"Expected boolean for parameter '{field_name}', got {raw!r}")
    if isinstance(default_val, int):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"Expected integer for parameter '{field_name}', got {raw!r}")
        if not (-(1 << 63) <= raw < (1 << 63)):
            raise ValueError(f"Integer parameter '{field_name}' outside 64-bit range: {raw!r}")
        return raw
    if isinstance(default_val, float):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Expected float for parameter '{field_name}', got {raw!r}")
        try:
            return float(raw)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Expected finite float for parameter '{field_name}', got {raw!r}") from error
    if default_val is None:
        if "int" in ann and "float" not in ann:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"Expected integer for parameter '{field_name}', got {raw!r}")
            if not (-(1 << 63) <= raw < (1 << 63)):
                raise ValueError(f"Integer parameter '{field_name}' outside 64-bit range: {raw!r}")
            return raw
        if "float" in ann:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Expected float for parameter '{field_name}', got {raw!r}")
            try:
                return float(raw)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Expected finite float for parameter '{field_name}', got {raw!r}") from error
        if not isinstance(raw, str):
            raise ValueError(f"Expected string for parameter '{field_name}', got {raw!r}")
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"Expected string for parameter '{field_name}', got {raw!r}")
    return raw


def _split_param_item(raw_item: str) -> list[str]:
    """Split comma-joined `k1=v1,k2=v2` pairs while preserving comma-valued specs like `blocks=a,b,c`."""
    text = str(raw_item).strip()
    if "," not in text:
        return [text]
    segments = text.split(",")
    chunks: list[str] = []
    for seg in segments:
        if "=" in seg or not chunks:
            chunks.append(seg)
        else:
            chunks[-1] = chunks[-1] + "," + seg
    return chunks


def parse_param_overrides(method_params: Any = None, param_list: Iterable[str] | None = None) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    if method_params is not None:
        if isinstance(method_params, str):
            s = method_params.strip()
            if s:
                parsed = json.loads(s)
                if not isinstance(parsed, dict):
                    raise ValueError("method_params JSON must decode to an object/dict")
                for k, v in parsed.items():
                    merged[str(k).strip().replace("-", "_")] = v
        elif isinstance(method_params, Mapping):
            for k, v in method_params.items():
                merged[str(k).strip().replace("-", "_")] = v
        else:
            raise ValueError("method_params must be a dict or JSON object string")
    if param_list is not None:
        if isinstance(param_list, str):
            param_list = [param_list]
        elif not isinstance(param_list, (list, tuple)):
            raise ValueError(f"param must be a string or list of key=value strings, got {type(param_list).__name__}")
        for raw_item in param_list:
            if not isinstance(raw_item, str):
                raise ValueError(f"Expected key=value string in --param, got {raw_item!r}")
            for item in _split_param_item(raw_item):
                if "=" not in item:
                    raise ValueError(f"Expected key=value in --param, got {raw_item!r}")
                k, v = item.split("=", 1)
                k = k.strip().replace("-", "_")
                if not k:
                    raise ValueError(f"Empty key in --param {raw_item!r}")
                merged[k] = v.strip()
    return merged


def resolve_method_config(args: Any, method: str | None = None, *, validate: bool = True) -> Any:
    """Resolve and strictly validate the typed sub-parameter config for `args.training_method`.

    Merge order (later wins):
      1. Parent MethodConfig dataclass defaults
      2. Preset defaults (when `training_method` is a named preset like `node2vec`, `ic_tc_svd`, `transitive_sampled`)
      3. Legacy flat Args flags (when explicitly differing from Args() default or filling None)
      4. `--method_params` JSON/dict and repeatable `--param key=value` overrides
    """
    chosen = getattr(args, "training_method", "sampled") if method is None else method
    spec, preset = resolve_method_spec(chosen)
    cfg_cls = spec.config_cls
    base_cfg = cfg_cls()
    valid_fields = {f.name: f for f in fields(cfg_cls)}
    values = asdict(base_cfg)

    # Layer 2: named preset defaults
    if preset is not None:
        values.update(preset.preset_params)

    # Layer 3: legacy flat flags on Args
    from context.args import Args
    default_args = Args()
    ignored = set(preset.ignored_legacy_args) if preset is not None else set()
    for legacy_attr, cfg_field in spec.legacy_arg_map.items():
        if legacy_attr in ignored:
            continue
        if hasattr(args, legacy_attr):
            cur_v = getattr(args, legacy_attr)
            def_v = getattr(default_args, legacy_attr, None)
            if getattr(cur_v, "ndim", 0) != 0:
                raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) must be a scalar, got {cur_v!r}")
            cur_dtype = str(getattr(cur_v, "dtype", ""))
            if isinstance(cur_v, complex) or "complex" in cur_dtype or "datetime" in cur_dtype or "timedelta" in cur_dtype:
                raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) has unsupported type: {cur_v!r}")
            is_bool_cur = (
                isinstance(cur_v, bool)
                or cur_dtype in ("bool", "torch.bool")
                or (type(cur_v).__module__ == "numpy" and type(cur_v).__name__ in ("bool", "bool_"))
            )
            if cur_v is None:
                if def_v is not None:
                    f = valid_fields[cfg_field]
                    values[cfg_field] = _coerce_value(None, getattr(base_cfg, cfg_field), cfg_field, f.type)
                continue
            # Iteratively unwrap 0-D arrays/tensors safely after rejecting non-scalar / complex / bool / temporal
            for _ in range(8):
                cur_ndim = getattr(cur_v, "ndim", None)
                if cur_ndim is not None:
                    if cur_ndim != 0:
                        raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) must be a scalar, got {cur_ndim}-D value")
                    u_dt = str(getattr(cur_v, "dtype", "")).lower()
                    u_cls = type(cur_v).__name__.lower()
                    if (
                        "complex" in u_dt or "datetime" in u_dt or "timedelta" in u_dt
                        or (type(cur_v).__module__ == "numpy" and u_cls.startswith(("complex", "datetime", "timedelta")))
                    ):
                        raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) has unsupported type: {cur_v!r}")
                    if "bool" in u_dt or (type(cur_v).__module__ == "numpy" and u_cls in ("bool", "bool_")):
                        is_bool_cur = True
                    if type(cur_v).__module__ == "numpy" and hasattr(cur_v, "dtype"):
                        if cur_v.dtype.kind in ("M", "m"):
                            raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) has unsupported temporal type: {cur_v!r}")
                        if type(cur_v).__name__ == "ndarray":
                            cur_v = cur_v.item()
                            continue
                        if not is_bool_cur:
                            if cur_v.dtype.kind in ("i", "u"):
                                cur_v = int(cur_v)
                            elif cur_v.dtype.kind == "f":
                                cur_v = float(cur_v)
                        break
                    elif hasattr(cur_v, "item") and u_dt.startswith("torch."):
                        cur_v = cur_v.item()
                        continue
                    else:
                        raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) has unsupported array type: {cur_v!r}")
                break
            if getattr(cur_v, "ndim", 0) != 0 or type(cur_v).__name__ == "ndarray":
                raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) must be a scalar")
            u_cls_post = type(cur_v).__name__.lower()
            if (
                isinstance(cur_v, complex)
                or (type(cur_v).__module__ == "numpy" and u_cls_post.startswith(("complex", "datetime", "timedelta")))
            ):
                raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) has unsupported type: {cur_v!r}")
            if isinstance(cur_v, bool) or (type(cur_v).__module__ == "numpy" and u_cls_post in ("bool", "bool_")):
                is_bool_cur = True
            type_mismatch = (
                (is_bool_cur and not isinstance(def_v, bool))
                or (isinstance(def_v, bool) and not is_bool_cur)
                or (isinstance(def_v, int) and not isinstance(def_v, bool) and not isinstance(cur_v, int))
                or (isinstance(def_v, float) and (is_bool_cur or not isinstance(cur_v, (int, float))))
                or (isinstance(def_v, str) and not isinstance(cur_v, str))
            )
            if type_mismatch or values.get(cfg_field) is None:
                f = valid_fields[cfg_field]
                values[cfg_field] = _coerce_value(cur_v, getattr(base_cfg, cfg_field), cfg_field, f.type)
            else:
                try:
                    differs = bool(cur_v != def_v)
                except Exception as error:
                    raise ValueError(f"Parameter {cfg_field!r} (via {legacy_attr!r}) has invalid value {cur_v!r}: {error}") from error
                if differs:
                    f = valid_fields[cfg_field]
                    values[cfg_field] = _coerce_value(cur_v, getattr(base_cfg, cfg_field), cfg_field, f.type)

    # Layer 4: unified `--method_params` and `--param key=value` overrides
    overrides = parse_param_overrides(getattr(args, "method_params", None), getattr(args, "param", None))
    geom_norm = normalize_geometry(getattr(args, "geometry", "hyperbolic"))
    for k, raw_v in overrides.items():
        if k in _PRODUCT_GEOM_KEYS and geom_norm == "product":
            # Forwarded to resolve_product_geometry(args) cleanly!
            continue
        if k not in valid_fields:
            allowed = ", ".join(sorted(valid_fields)) or "(none)"
            raise ValueError(f"Unknown sub-parameter {k!r} for method {chosen!r} (parent {spec.name!r}). Allowed parameters: {allowed}")
        f = valid_fields[k]
        values[k] = _coerce_value(raw_v, getattr(base_cfg, k), k, f.type)

    cfg = cfg_cls(**values)
    if validate:
        cfg.validate()
    return cfg


def format_methods_table() -> str:
    """Render the clean hierarchical reference: 4 Independent Geometries + 6 Families -> 13 Parent Methods -> Presets."""
    lines = [
        "OHDSI/context — Independent Geometries & Hierarchical Method Catalog",
        "",
        "AXIS 1: 4 INDEPENDENT GEOMETRIES (--geometry <name>, optional --geometry_param key=value)",
    ]
    for gname, gdesc in GEOMETRY_DESCRIPTIONS.items():
        grefs = GEOMETRY_REFERENCES.get(gname, ())
        ref_tag = f"  [Ref: {'; '.join(r.short for r in grefs)}]" if grefs else ""
        lines.append(f"  {gname:12s}  {gdesc}{ref_tag}")
    lines.append("")
    lines.append("AXIS 2: 6 FAMILIES -> 13 PARENT METHODS -> SUB-PARAMETERS (--param key=value) & PRESETS")
    presets_by_parent: Dict[str, list[MethodPreset]] = {p: [] for p in PARENT_METHODS}
    for pr in METHOD_PRESETS.values():
        presets_by_parent[pr.parent].append(pr)

    for fam_id, fam_desc in METHOD_FAMILIES.items():
        lines.append("")
        lines.append(f"[{fam_id.upper()}] {fam_desc}")
        for pname, spec in PARENT_METHODS.items():
            if spec.family != fam_id:
                continue
            geoms = ",".join(display_geometry(g) for g in spec.geometries if g != "both")
            defaults = asdict(spec.config_cls())
            params_str = ", ".join(f"{k}={v!r}" for k, v in defaults.items()) if defaults else "(none)"
            lines.append(f"  * {pname:14s} geometries=[{geoms}]")
            lines.append(f"      {spec.description}")
            if spec.references:
                ref_str = "; ".join(f"{r.short} ({r.url})" for r in spec.references)
                lines.append(f"      papers:  {ref_str}")
            if spec.provenance_note:
                lines.append(f"      origin:  {spec.provenance_note}")
            lines.append(f"      --param: {params_str}")
            prs = presets_by_parent[pname]
            if prs:
                pr_desc = "; ".join(
                    f"{pr.name} ({', '.join(f'{k}={v}' for k, v in pr.preset_params.items()) or 'alias'})"
                    for pr in prs
                )
                lines.append(f"      presets: {pr_desc}")
    return "\n".join(lines)
