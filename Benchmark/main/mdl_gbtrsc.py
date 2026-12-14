"""
    Title: Minimum Description Length based Granular-Ball Tree Regularization for Spectral Clustering

    Description: The algorithm grows an MDL granular-ball tree under a reciprocal graph-continuity regularized split criterion. MDL-stable leaf balls then regularize the original sample-level affinity graph through their local structural scales. Reciprocal/completed symmetrizations are retained only for fixed-K topology-aware graph selection and partitioning. No shared-neighbor bridge or cross-leaf support refinement is used.
    Version: R5.9-review-deterministic-partition
    Dependencies: numpy, scipy, scikit-learn.
"""

from __future__ import annotations
import heapq
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.io import arff, loadmat
from scipy.linalg import qr, svd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix, issparse
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, laplacian as csgraph_laplacian
from scipy.sparse.linalg import eigsh
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EPS = float(np.finfo(float).eps)
POSITIVE_FLOOR = float(np.finfo(float).tiny)
MAX_EXP_CODE = float(-np.log(POSITIVE_FLOOR))
LOG_TWO = math.log(2.0)
BINARY_MODEL_CODE = LOG_TWO
LOG_2PI = math.log(2.0 * math.pi)



def _canonicalize_vector_signs(vectors: np.ndarray) -> np.ndarray:
    """Deterministically orient eigenvectors without changing their span."""
    V = np.asarray(vectors, dtype=float).copy()
    if V.ndim != 2:
        raise ValueError("vectors must be a 2D array")
    for j in range(V.shape[1]):
        col = V[:, j]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            V[:, j] *= -1.0
    return V


def _cluster_qr_deterministic(vectors: np.ndarray) -> np.ndarray:
    """Deterministic ClusterQR assignment (Damle et al., 2019).

    This is the same QR/SVD discretization used by scikit-learn's
    ``assign_labels='cluster_qr'`` path, implemented locally so the proposed
    method does not depend on any random initialization or random-state API.
    """
    V = np.asarray(vectors, dtype=float)
    if V.ndim != 2 or V.shape[0] == 0 or V.shape[1] == 0:
        raise ValueError("vectors must have shape (n_samples, n_clusters)")
    k = int(V.shape[1])
    _, _, piv = qr(V.T, pivoting=True)
    anchors = V[np.asarray(piv[:k], dtype=int), :].T
    u, _, vh = svd(anchors, full_matrices=False)
    rotated = np.abs(V @ (u @ vh))
    return np.asarray(np.argmax(rotated, axis=1), dtype=int)


def _deterministic_spectral_partition(graph: csr_matrix, k: int) -> Tuple[np.ndarray, Dict[str, object]]:
    """Normalized spectral embedding + ClusterQR with no RNG dependency.

    For small problems a dense symmetric eigendecomposition is used.  For
    larger sparse graphs ARPACK is initialized by a fixed analytic vector, not
    by a pseudorandom vector.  Hence the implementation contains no seed and
    no stochastic fallback.
    """
    A = graph.tocsr().astype(np.float64, copy=True) if issparse(graph) else csr_matrix(np.asarray(graph, dtype=np.float64))
    n = int(A.shape[0])
    if A.shape[1] != n:
        raise ValueError("graph must be square")
    k = int(min(max(int(k), 1), n))
    if k == 1:
        return np.zeros(n, dtype=int), {"spectral_solver": "single_cluster", "seed_free": True}
    if k >= n:
        return np.arange(n, dtype=int), {"spectral_solver": "identity_partition", "seed_free": True}

    # Match the normalized-Laplacian geometry used by standard spectral
    # clustering.  scipy returns dd=sqrt(degree), with isolated-node entries
    # safely handled by the normalized Laplacian implementation.
    L, dd = csgraph_laplacian(A, normed=True, return_diag=True)
    dd = np.asarray(dd, dtype=np.float64).ravel()
    dd[~np.isfinite(dd) | (np.abs(dd) <= EPS)] = 1.0

    # The diagonal convention mirrors scikit-learn's normalized spectral
    # embedding path and is especially relevant for isolated vertices.
    if issparse(L):
        L = L.tolil(copy=False)
        L.setdiag(1.0)
        L = L.tocsr()
    else:
        L = np.asarray(L, dtype=np.float64)
        np.fill_diagonal(L, 1.0)

    solver = "dense_eigh"
    eigvals = None
    try:
        # Dense eigh is exact and deterministic for modest n; sparse ARPACK is
        # used beyond that regime to keep the method scalable.
        if n <= max(256, 5 * k + 1):
            dense = L.toarray() if issparse(L) else np.asarray(L, dtype=np.float64)
            vals, vecs = np.linalg.eigh(dense)
            order = np.argsort(vals, kind="mergesort")[:k]
            eigvals = np.asarray(vals[order], dtype=float)
            embedding = np.asarray(vecs[:, order], dtype=float)
        else:
            solver = "arpack_fixed_v0"
            Ls = L.tocsr() if issparse(L) else csr_matrix(L)
            # A fixed nonconstant analytic start vector removes RNG dependence.
            v0 = np.linspace(-1.0, 1.0, n, dtype=np.float64)
            v0 -= float(np.mean(v0))
            norm = float(np.linalg.norm(v0))
            if norm <= EPS:
                v0 = np.ones(n, dtype=np.float64)
                norm = float(np.linalg.norm(v0))
            v0 /= norm
            # Shift-invert on -L around sigma=1 targets the eigenvalues of L
            # nearest zero, matching the usual normalized spectral embedding.
            vals_neg, vecs = eigsh(-Ls, k=k, sigma=1.0, which="LM", tol=0.0, v0=v0)
            vals = -np.asarray(vals_neg, dtype=float)
            order = np.argsort(vals, kind="mergesort")
            eigvals = vals[order]
            embedding = np.asarray(vecs[:, order], dtype=float)
    except Exception as exc:
        # Deterministic fallback: dense symmetric eigendecomposition.  This can
        # be memory intensive but preserves correctness and does not introduce
        # a stochastic rescue path.
        solver = "dense_eigh_fallback"
        dense = L.toarray() if issparse(L) else np.asarray(L, dtype=np.float64)
        vals, vecs = np.linalg.eigh(dense)
        order = np.argsort(vals, kind="mergesort")[:k]
        eigvals = np.asarray(vals[order], dtype=float)
        embedding = np.asarray(vecs[:, order], dtype=float)
        fallback_error = f"{type(exc).__name__}: {exc}"
    else:
        fallback_error = ""

    embedding = embedding / dd[:, None]
    embedding = _canonicalize_vector_signs(embedding)
    labels = _cluster_qr_deterministic(embedding)
    labels = _relabel(labels)
    if len(np.unique(labels)) != k:
        raise RuntimeError(
            f"Deterministic ClusterQR returned {len(np.unique(labels))} labels for requested K={k}; "
            "no stochastic fallback is permitted."
        )
    diag = {
        "spectral_solver": solver,
        "spectral_assignment": "cluster_qr",
        "seed_free": True,
        "eigenvalues": [float(v) for v in np.asarray(eigvals).ravel()],
    }
    if fallback_error:
        diag["sparse_solver_error"] = fallback_error
    return labels, diag


def _validate_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if X.shape[0] < 2:
        raise ValueError("X must contain at least two samples")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values")
    return X


def _relabel(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    uniq = np.unique(labels)
    mapping = {int(v): i for i, v in enumerate(uniq)}
    return np.asarray([mapping[int(v)] for v in labels], dtype=int)


def _entropy_from_counts(counts: Sequence[int], total: Optional[int] = None) -> float:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0
    total = int(np.sum(counts)) if total is None else int(total)
    p = counts / float(max(total, 1))
    return float(-np.sum(p * np.log(np.maximum(p, EPS))))


def _sse_from_stats(n: int, s: np.ndarray, ss: float) -> float:
    if n <= 0:
        return math.inf
    return max(float(ss - float(np.dot(s, s)) / float(n)), 0.0)


def _prefix_stats(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sums = np.cumsum(X, axis=0)
    sumsqs = np.cumsum(np.einsum("ij,ij->i", X, X))
    return sums, sumsqs


def _sse_vec(ns: np.ndarray, sums: np.ndarray, sumsqs: np.ndarray) -> np.ndarray:
    ns = np.maximum(np.asarray(ns, dtype=float), 1.0)
    return np.maximum(sumsqs - np.einsum("ij,ij->i", sums, sums) / ns, 0.0)


def _majority(values: np.ndarray) -> int:
    values = np.asarray(values, dtype=int)
    return int(np.argmax(np.bincount(values)))


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = _relabel(np.asarray(y_true, dtype=int))
    y_pred = _relabel(np.asarray(y_pred, dtype=int))
    w = np.zeros((int(y_pred.max()) + 1, int(y_true.max()) + 1), dtype=int)
    np.add.at(w, (y_pred, y_true), 1)
    row, col = linear_sum_assignment(-w)
    return float(w[row, col].sum() / max(len(y_true), 1))


@dataclass
class BallNode:
    indices: np.ndarray
    level: int
    node_id: int
    parent_id: Optional[int] = None
    metadata: Dict = field(default_factory=dict)

    n: int = 0
    d: int = 0
    center: Optional[np.ndarray] = None
    radius: float = 0.0
    sse: float = 0.0
    sigma2: float = 0.0
    leaf_cost: float = math.inf
    leaf_model: str = "iso"
    direction: Optional[np.ndarray] = None
    children: List["BallNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class MDLGranularBallTreeRegularizedSpectralClustering:
    """
    n_clusters:
        Required target number of clusters K. The current revision is explicitly
        formulated as fixed-K spectral clustering; model-order estimation is not
        part of the proposed method.
    scale_data:
        Whether to min-max normalize the input before fitting.
    use_subspace_ball:
        Whether to compare isotropic and PCA-subspace leaf codes.
    compute_partition_code:
        Whether to compute the final reporting objective after fitting.
    split_search:
        "screened" uses the paper's deterministic screening budget.
        "exhaustive" evaluates every admissible cut position along the same
        deterministic ordering family and is intended for revision diagnostics.
    """

    def __init__(
        self,
        n_clusters: int,
        *,
        scale_data: bool = True,
        use_subspace_ball: bool = True,
        compute_partition_code: bool = False,
        split_search: str = "screened",
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.scale_data = bool(scale_data)
        self.use_subspace_ball = bool(use_subspace_ball)
        self.compute_partition_code = bool(compute_partition_code)
        split_search = str(split_search).strip().lower()
        if split_search not in {"screened", "exhaustive"}:
            raise ValueError("split_search must be either 'screened' or 'exhaustive'")
        self.split_search = split_search

        self.scaler_: Optional[MinMaxScaler] = None
        self.X_: Optional[np.ndarray] = None
        self.n_samples_: int = 0
        self.n_features_: int = 0
        self.sigma2_floor_: float = EPS
        self.use_subspace_ball_: bool = bool(use_subspace_ball)

        self.root_: Optional[BallNode] = None
        self.nodes_: Dict[int, BallNode] = {}
        self.leaf_nodes_: List[BallNode] = []
        self.sample_to_ball_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.ball_labels_: Optional[np.ndarray] = None
        self.base_graph_: Optional[csr_matrix] = None
        self.reciprocal_graph_: Optional[csr_matrix] = None
        self.completed_graph_: Optional[csr_matrix] = None
        self.graph_: Optional[csr_matrix] = None
        self.partition_code_: float = math.nan
        self.history_: List[Dict] = []
        self.diagnostics_: Dict = {}

        self._knn_order_: Optional[int] = None
        self._knn_dist_: Optional[np.ndarray] = None
        self._knn_ind_: Optional[np.ndarray] = None
        self._knn_local_scale_: Optional[np.ndarray] = None
        self._split_mark_: Optional[np.ndarray] = None
        self._split_stamp_: int = 0

        self._graph_rows_: Optional[np.ndarray] = None
        self._graph_cols_: Optional[np.ndarray] = None
        self._graph_bridge_: Optional[np.ndarray] = None
        self._graph_base_vals_: Optional[np.ndarray] = None

        # Revision diagnostics. These counters do not alter the default algorithm.
        self._admissible_cut_count_: int = 0
        self._full_split_evals_: int = 0

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "MDLGranularBallTreeRegularizedSpectralClustering":
        del y
        t0 = time.time()
        X = _validate_X(X)
        n, d = X.shape
        if not (1 <= self.n_clusters <= n):
            raise ValueError("n_clusters must be an integer in [1, n_samples]")

        self.n_samples_, self.n_features_ = int(n), int(d)
        self.use_subspace_ball_ = bool(self.use_subspace_ball)
        self.scaler_ = MinMaxScaler() if self.scale_data else None
        self.X_ = self.scaler_.fit_transform(X) if self.scaler_ is not None else X.copy()

        self.nodes_.clear()
        self.leaf_nodes_ = []
        self.history_ = []
        self.diagnostics_ = {}
        self.reciprocal_graph_ = None
        self.completed_graph_ = None
        self.graph_ = None
        self._split_mark_ = np.zeros(n, dtype=np.int32)
        self._split_stamp_ = 0
        self._knn_order_ = None
        self._knn_dist_ = None
        self._knn_ind_ = None
        self._knn_local_scale_ = None
        self._graph_rows_ = None
        self._graph_cols_ = None
        self._graph_bridge_ = None
        self._graph_base_vals_ = None
        self._admissible_cut_count_ = 0
        self._full_split_evals_ = 0

        graph_order = self._graph_order()
        self._prepare_neighbor_cache(graph_order)
        self.sigma2_floor_ = self._estimate_resolution_variance()
        self.base_graph_ = self._build_base_continuity_graph(graph_order)

        self._build_tree()
        self._build_sample_to_ball()
        self.graph_ = self._build_tree_regularized_graph(graph_order)

        k = int(self.n_clusters)
        self.labels_ = self._partition_graph(self.graph_, k)
        self.diagnostics_["target_K"] = int(k)
        self.diagnostics_["spectral_random_state"] = None
        self.diagnostics_["deterministic_partition"] = True
        self.ball_labels_ = self._labels_to_ball_labels(self.labels_)
        self.partition_code_ = self._partition_total_code(self.labels_) if self.compute_partition_code else math.nan

        leaf_sizes = np.asarray([b.n for b in self.leaf_nodes_], dtype=int)
        tree_depth = max((b.level for b in self.leaf_nodes_), default=0)
        self.diagnostics_.update({
            "runtime_sec": float(time.time() - t0),
            "n_samples": int(n),
            "n_features": int(d),
            "n_tree_nodes": int(len(self.nodes_)),
            "n_leaf_balls": int(len(self.leaf_nodes_)),
            "tree_depth": int(tree_depth),
            "leaf_size_min": int(np.min(leaf_sizes)) if leaf_sizes.size else 0,
            "leaf_size_median": float(np.median(leaf_sizes)) if leaf_sizes.size else 0.0,
            "leaf_size_mean": float(np.mean(leaf_sizes)) if leaf_sizes.size else 0.0,
            "leaf_size_max": int(np.max(leaf_sizes)) if leaf_sizes.size else 0,
            "n_clusters": int(len(np.unique(self.labels_))),
            "partition_code": float(self.partition_code_),
            "use_subspace_ball": bool(self.use_subspace_ball_),
            "split_search": str(self.split_search),
            "admissible_cut_count": int(self._admissible_cut_count_),
            "full_split_evals": int(self._full_split_evals_),
        })
        return self

    def fit_predict(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        self.fit(X, y=y)
        assert self.labels_ is not None
        return self.labels_.copy()

    def repartition(self, k: int) -> np.ndarray:
        """Repartition the already learned K-independent graph structure for K'.

        This method does not rebuild the reciprocal continuity graph, MDL tree,
        stable leaf scales, or affinity weights. It is intended for model-order
        sensitivity analysis in the fixed-K formulation.
        """
        if self.X_ is None or self.reciprocal_graph_ is None or self.completed_graph_ is None:
            raise RuntimeError("The model has not been fitted")
        k = int(k)
        if not (1 <= k <= self.n_samples_):
            raise ValueError("k must be an integer in [1, n_samples]")
        graph, graph_mode, n_comp = self._select_final_graph(k)
        self.graph_ = graph
        self.labels_ = self._partition_graph(graph, k)
        self.ball_labels_ = self._labels_to_ball_labels(self.labels_)
        self.diagnostics_["target_K"] = int(k)
        self.diagnostics_["sample_graph"]["mode"] = graph_mode
        self.diagnostics_["sample_graph"]["components"] = int(n_comp)
        self.diagnostics_["repartitioned_without_refit"] = True
        if self.compute_partition_code:
            self.partition_code_ = self._partition_total_code(self.labels_)
            self.diagnostics_["partition_code"] = float(self.partition_code_)
        return self.labels_.copy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_ is None or self.labels_ is None:
            raise RuntimeError("The model has not been fitted")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Xw = self.scaler_.transform(X) if self.scaler_ is not None else X.copy()

        centers = np.vstack([b.center for b in self.leaf_nodes_])
        sigmas = np.array([max(b.sigma2, self.sigma2_floor_) for b in self.leaf_nodes_])
        sq = np.sum((Xw[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        nearest_ball = np.argmin(sq / np.maximum(sigmas[None, :], EPS), axis=1)

        ball_labels = np.zeros(len(self.leaf_nodes_), dtype=int)
        for bi, b in enumerate(self.leaf_nodes_):
            ball_labels[bi] = _majority(self.labels_[b.indices])
        return ball_labels[nearest_ball]

    def get_ball_summary(self) -> List[Dict]:
        return [
            {
                "ball": int(i),
                "n": int(b.n),
                "level": int(b.level),
                "radius": float(b.radius),
                "sigma2": float(b.sigma2),
                "leaf_model": str(b.leaf_model),
                "leaf_cost": float(b.leaf_cost),
            }
            for i, b in enumerate(self.leaf_nodes_)
        ]

    def materialize_partition_code(self) -> float:
        if self.labels_ is None or self.graph_ is None:
            raise RuntimeError("The model has not been fitted")
        if not np.isfinite(self.partition_code_):
            self.partition_code_ = self._partition_total_code(self.labels_)
            self.diagnostics_["partition_code"] = float(self.partition_code_)
        return float(self.partition_code_)

    # ------------------------- tree construction -------------------------
    def _build_tree(self) -> None:
        assert self.X_ is not None
        root = BallNode(np.arange(self.n_samples_, dtype=int), level=0, node_id=0)
        self.root_ = root
        self.nodes_[0] = root
        self._refresh(root)

        next_id = 1
        leaf_count = 1
        queue: List[Tuple[float, int, int, Dict]] = []
        counter = 0

        root_res = self._evaluate_split(root)
        self.history_.append(root_res)
        if root_res["winner"] == "M2" and root_res["split"] is not None:
            heapq.heappush(queue, (-root_res["gain"], counter, root.node_id, root_res))
            counter += 1

        while queue:
            neg_gain, _, node_id, res = heapq.heappop(queue)
            if -float(neg_gain) <= EPS:
                break

            node = self.nodes_.get(node_id)
            if node is None or not node.is_leaf or res["split"] is None:
                continue

            left_idx, right_idx = res["split"]
            if len(left_idx) == 0 or len(right_idx) == 0:
                continue

            left = BallNode(left_idx, node.level + 1, next_id, parent_id=node.node_id)
            next_id += 1
            right = BallNode(right_idx, node.level + 1, next_id, parent_id=node.node_id)
            next_id += 1

            self._refresh(left, res.get("left_leaf_info"))
            self._refresh(right, res.get("right_leaf_info"))
            node.children = [left, right]
            self.nodes_[left.node_id] = left
            self.nodes_[right.node_id] = right
            leaf_count += 1

            for child in (left, right):
                child_res = self._evaluate_split(child)
                self.history_.append(child_res)
                if child_res["winner"] == "M2" and child_res["split"] is not None:
                    heapq.heappush(queue, (-child_res["gain"], counter, child.node_id, child_res))
                    counter += 1

        self.leaf_nodes_ = self._collect_leaves(root)

    def _refresh(self, node: BallNode, leaf_info: Optional[Tuple[float, str, Optional[np.ndarray]]] = None) -> None:
        assert self.X_ is not None
        X = self.X_[node.indices]
        node.n, node.d = X.shape
        s = np.sum(X, axis=0)
        ss = float(np.einsum("ij,ij->", X, X))
        node.center = s / float(node.n)
        node.sse = _sse_from_stats(node.n, s, ss)
        node.sigma2 = max(node.sse / max(float(node.n * node.d), 1.0), self.sigma2_floor_)
        diff = X - node.center
        node.radius = float(math.sqrt(max(float(np.max(np.einsum("ij,ij->i", diff, diff))), EPS)))
        if leaf_info is None:
            node.leaf_cost, node.leaf_model, node.direction = self._leaf_code(X)
        else:
            node.leaf_cost = float(leaf_info[0])
            node.leaf_model = str(leaf_info[1])
            node.direction = None if leaf_info[2] is None else np.asarray(leaf_info[2], dtype=float).copy()

    def _collect_leaves(self, node: BallNode) -> List[BallNode]:
        if node.is_leaf:
            return [node]
        leaves: List[BallNode] = []
        for child in node.children:
            leaves.extend(self._collect_leaves(child))
        return leaves

    def _n_min(self, n: int, d: int) -> int:
        if n <= 3:
            return 1
        denom = math.log(max(math.sqrt(float(d + 2)), 1.0 + EPS))
        val = min(math.sqrt(float(n)) / max(denom, EPS), float(d + 2))
        return int(min(max(2, math.ceil(val)), max(1, n // 2)))

    def _evaluate_split(self, node: BallNode) -> Dict:
        assert self.X_ is not None
        n, d = self.X_[node.indices].shape
        n_min = self._n_min(n, d)
        retain = node.leaf_cost + BINARY_MODEL_CODE
        best, best_split, best_order, child_leaf_info = math.inf, None, None, None
        if n >= 2 * n_min:
            best, best_split, best_order, child_leaf_info = self._best_threshold_split(node, n_min)
        gain = float(retain - best)
        winner = "M2" if gain > EPS else "M1"
        left_leaf_info = child_leaf_info[0] if winner == "M2" and child_leaf_info is not None else None
        right_leaf_info = child_leaf_info[1] if winner == "M2" and child_leaf_info is not None else None
        return {
            "node_id": int(node.node_id),
            "n": int(n),
            "d": int(d),
            "n_min": int(n_min),
            "L_M1": float(retain),
            "L_M2": float(best),
            "gain": float(max(gain, 0.0)),
            "winner": winner,
            "ordering": best_order,
            "split": best_split if winner == "M2" else None,
            "left_leaf_info": left_leaf_info,
            "right_leaf_info": right_leaf_info,
        }

    def _best_threshold_split(
        self, node: BallNode, n_min: int
    ) -> Tuple[float, Optional[Tuple[np.ndarray, np.ndarray]], Optional[str], Optional[Tuple[Tuple[float, str, Optional[np.ndarray]], Tuple[float, str, Optional[np.ndarray]]]]]:
        assert self.X_ is not None
        X = self.X_[node.indices]
        n, d = X.shape
        valid = np.arange(n_min, n - n_min + 1, dtype=int)
        if valid.size == 0:
            return math.inf, None, None, None

        orderings = self._candidate_orderings(X, node)
        if not orderings:
            return math.inf, None, None, None

        model_code = BINARY_MODEL_CODE
        ordering_code = math.log(len(orderings) + 1.0)
        cut_code = math.log(len(valid) + 1.0)
        n_refine = int(max(2, math.ceil(math.sqrt(n))))

        best = math.inf
        best_split = None
        best_name = None
        best_leaf_info = None

        for name, score in orderings:
            order = np.argsort(score, kind="mergesort")
            Xs = X[order]
            Is = node.indices[order]
            psum, psumsq = _prefix_stats(Xs)
            total_sum = psum[-1]
            total_ss = float(psumsq[-1])

            left_sum = psum[valid - 1]
            left_ss = psumsq[valid - 1]
            right_sum = total_sum - left_sum
            right_ss = total_ss - left_ss
            n1 = valid.astype(float)
            n2 = (n - valid).astype(float)

            approx = (
                self._iso_code_array(n1, d, _sse_vec(n1, left_sum, left_ss))
                + self._iso_code_array(n2, d, _sse_vec(n2, right_sum, right_ss))
                + model_code
                + ordering_code
                + cut_code
            )
            cut_by_valid = self._ordered_split_cut_codes(Is, valid)
            self._admissible_cut_count_ += int(valid.size)
            if self.split_search == "exhaustive":
                top = np.arange(valid.size, dtype=int)
            else:
                top = np.argsort(approx, kind="mergesort")[: min(valid.size, n_refine)]
            self._full_split_evals_ += int(len(top))

            for pos in top:
                k = int(valid[int(pos)])
                left_idx = Is[:k].copy()
                right_idx = Is[k:].copy()
                left_leaf = self._leaf_code(Xs[:k])
                right_leaf = self._leaf_code(Xs[k:])
                cost = (
                    left_leaf[0]
                    + right_leaf[0]
                    + float(cut_by_valid[int(pos)])
                    + model_code
                    + ordering_code
                    + cut_code
                )
                if cost < best:
                    best = float(cost)
                    best_split = (left_idx, right_idx)
                    best_name = name
                    best_leaf_info = (left_leaf, right_leaf)

        return best, best_split, best_name, best_leaf_info

    def _candidate_orderings(self, X: np.ndarray, node: BallNode) -> List[Tuple[str, np.ndarray]]:
        orderings: List[Tuple[str, np.ndarray]] = []
        seen: List[np.ndarray] = []

        def add(name: str, score: np.ndarray) -> None:
            score = np.asarray(score, dtype=float).ravel()
            if score.size != len(X) or float(np.ptp(score)) <= EPS:
                return
            z = (score - np.mean(score)) / max(float(np.std(score)), EPS)
            for old in seen:
                if abs(float(np.dot(old, z)) / max(len(z), 1)) > 1.0 - 1e-8:
                    return
            seen.append(z)
            orderings.append((name, score))

        for i, direction in enumerate(self._candidate_directions(X, node)):
            add(f"linear_{i}", X[:, 0] if X.shape[1] == 1 else X @ direction)
        if node.center is not None:
            diff = X - node.center
            add("radial", np.einsum("ij,ij->i", diff, diff))
        return orderings

    def _candidate_directions(self, X: np.ndarray, node: BallNode) -> List[np.ndarray]:
        directions: List[np.ndarray] = []
        n, d = X.shape

        def add(v: np.ndarray) -> None:
            v = np.asarray(v, dtype=float).ravel()
            if v.size != d:
                return
            norm = float(np.linalg.norm(v))
            if norm <= EPS:
                return
            v = v / norm
            j = int(np.argmax(np.abs(v)))
            if v[j] < 0:
                v = -v
            for old in directions:
                if abs(float(np.dot(old, v))) > 1.0 - 1e-8:
                    return
            directions.append(v)

        add(node.direction if node.direction is not None else self._first_pc(X))
        if n >= 2:
            i = int(np.argmax(np.sum((X - X[0]) ** 2, axis=1)))
            j = int(np.argmax(np.sum((X - X[i]) ** 2, axis=1)))
            add(X[j] - X[i])
        e = np.zeros(d)
        e[int(np.argmax(np.var(X, axis=0)))] = 1.0
        add(e)
        return directions

    # ------------------------------ MDL codes ------------------------------
    def _leaf_code(self, X: np.ndarray) -> Tuple[float, str, Optional[np.ndarray]]:
        iso = self._iso_code(X)
        if X.shape[1] <= 1:
            return iso, "iso", None
        if not self.use_subspace_ball_:
            return iso, "iso", self._first_pc(X)
        sub, direction = self._subspace_code(X)
        return (float(sub + BINARY_MODEL_CODE), "subspace", direction) if sub < iso else (float(iso + BINARY_MODEL_CODE), "iso", direction)

    def _iso_code(self, X: np.ndarray) -> float:
        n, d = X.shape
        s = np.sum(X, axis=0)
        ss = float(np.einsum("ij,ij->", X, X))
        sse = _sse_from_stats(n, s, ss)
        sigma2 = max(sse / max(float(n * d), 1.0), self.sigma2_floor_)
        return float(0.5 * n * d * (LOG_2PI + 1.0 + math.log(sigma2)) + 0.5 * (d + 1) * math.log(max(n, 2)))

    def _iso_code_array(self, ns: np.ndarray, d: int, sse: np.ndarray) -> np.ndarray:
        ns = np.maximum(np.asarray(ns, dtype=float), 1.0)
        sigma2 = np.maximum(sse / np.maximum(ns * float(d), 1.0), self.sigma2_floor_)
        return 0.5 * ns * float(d) * (LOG_2PI + 1.0 + np.log(sigma2)) + 0.5 * (d + 1) * np.log(np.maximum(ns, 2.0))

    def _subspace_code(self, X: np.ndarray) -> Tuple[float, np.ndarray]:
        n, d = X.shape
        if n <= 1:
            return self._iso_code(X), self._first_pc(X)

        Z = X - np.mean(X, axis=0, keepdims=True)
        try:
            if d <= n:
                mat = Z.T @ Z
                eig_all, vecs = np.linalg.eigh(mat)
                order = np.argsort(eig_all)[::-1]
                eig = eig_all[order]
                direction = vecs[:, int(order[0])].copy()
            else:
                mat = Z @ Z.T
                eig_all, uvecs = np.linalg.eigh(mat)
                order = np.argsort(eig_all)[::-1]
                eig = eig_all[order]
                direction = Z.T @ uvecs[:, int(order[0])]
        except Exception:
            var = np.var(Z, axis=0)
            order = np.argsort(var)[::-1]
            eig = var[order] * float(n)
            direction = np.zeros(d)
            direction[int(order[0])] = 1.0

        if eig.size < d:
            eig = np.r_[eig, np.zeros(d - eig.size)]
        eig = np.maximum(eig[:d], 0.0)
        csum = np.r_[0.0, np.cumsum(eig)]
        total = float(csum[-1])

        best = math.inf
        for q in range(d + 1):
            code = 0.0
            if q > 0:
                var_par = max(float(csum[q]) / max(float(n * q), 1.0), self.sigma2_floor_)
                code += 0.5 * n * q * (LOG_2PI + 1.0 + math.log(var_par))
            if d - q > 0:
                var_perp = max(float(total - csum[q]) / max(float(n * (d - q)), 1.0), self.sigma2_floor_)
                code += 0.5 * n * (d - q) * (LOG_2PI + 1.0 + math.log(var_perp))
            k_center = d
            k_var = (1 if q > 0 else 0) + (1 if d - q > 0 else 0)
            k_basis = q * max(d - q, 0)
            best = min(best, float(code + 0.5 * (k_center + k_var + k_basis) * math.log(max(n, 2)) + math.log(d + 1.0)))

        norm = float(np.linalg.norm(direction))
        if norm > EPS:
            direction = direction / norm
        return best, direction

    def _first_pc(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        if d == 1:
            return np.ones(1)
        Z = X - np.mean(X, axis=0, keepdims=True)
        try:
            if d <= n:
                vals, vecs = np.linalg.eigh(Z.T @ Z)
                v = vecs[:, int(np.argmax(vals))]
            else:
                vals, vecs = np.linalg.eigh(Z @ Z.T)
                v = Z.T @ vecs[:, int(np.argmax(vals))]
        except Exception:
            v = np.zeros(d)
            v[int(np.argmax(np.var(Z, axis=0)))] = 1.0
        norm = float(np.linalg.norm(v))
        v = v / norm if norm > EPS else np.r_[1.0, np.zeros(d - 1)]
        j = int(np.argmax(np.abs(v)))
        return -v if v[j] < 0 else v

    # ------------------------------ graph code ------------------------------
    def _graph_order(self) -> int:
        if self.n_samples_ <= 2:
            return 1
        k = math.ceil(math.log2(self.n_samples_ + 1) + math.sqrt(max(self.n_features_, 1)))
        return int(min(max(2, k), self.n_samples_ - 1))

    def _refresh_graph_edge_cache(self) -> None:
        assert self.X_ is not None
        assert self._knn_dist_ is not None and self._knn_ind_ is not None and self._knn_local_scale_ is not None
        n = self.X_.shape[0]
        k = int(self._knn_order_ or 0)
        if n <= 1 or k <= 0:
            self._graph_rows_ = np.empty(0, dtype=int)
            self._graph_cols_ = np.empty(0, dtype=int)
            self._graph_bridge_ = np.empty((n, 0), dtype=float)
            self._graph_base_vals_ = np.empty(0, dtype=float)
            return

        rows = np.repeat(np.arange(n, dtype=int), k)
        cols = self._knn_ind_.ravel()
        denom = np.maximum(self._knn_local_scale_[:, None] * self._knn_local_scale_[self._knn_ind_], EPS)
        bridge = 0.5 * (self._knn_dist_ * self._knn_dist_) / denom
        vals = np.exp(-np.minimum(np.maximum(bridge, 0.0), MAX_EXP_CODE)).ravel()
        vals = np.minimum(np.maximum(vals, POSITIVE_FLOOR), 1.0 - EPS)

        self._graph_rows_ = rows
        self._graph_cols_ = cols
        self._graph_bridge_ = bridge
        self._graph_base_vals_ = vals

    def _prepare_neighbor_cache(self, graph_order: Optional[int] = None) -> None:
        assert self.X_ is not None
        n = self.X_.shape[0]
        if n <= 1:
            self._knn_order_ = 0
            self._knn_dist_ = np.empty((n, 0), dtype=float)
            self._knn_ind_ = np.empty((n, 0), dtype=int)
            self._knn_local_scale_ = np.ones(n, dtype=float)
            self._refresh_graph_edge_cache()
            return

        k = int(graph_order) if graph_order is not None else self._graph_order()
        k = int(min(max(1, k), n - 1))
        if self._knn_order_ == k and self._knn_dist_ is not None and self._knn_ind_ is not None:
            if self._graph_rows_ is None or self._graph_cols_ is None or self._graph_bridge_ is None or self._graph_base_vals_ is None:
                self._refresh_graph_edge_cache()
            return

        nn = NearestNeighbors(n_neighbors=k + 1).fit(self.X_)
        dist, ind = nn.kneighbors(self.X_, return_distance=True)
        self._knn_order_ = k
        self._knn_dist_ = np.asarray(dist[:, 1:], dtype=float)
        self._knn_ind_ = np.asarray(ind[:, 1:], dtype=int)
        self._knn_local_scale_ = np.maximum(self._knn_dist_[:, -1], EPS)
        self._refresh_graph_edge_cache()

    def _estimate_resolution_variance(self) -> float:
        assert self.X_ is not None
        n, d = self.X_.shape
        if n <= 2:
            return float(max(np.mean(np.var(self.X_, axis=0)) / max(n, 1), EPS))
        if self._knn_dist_ is not None and self._knn_dist_.shape[1] >= 1:
            sq = self._knn_dist_[:, 0] ** 2
            sq = sq[np.isfinite(sq) & (sq > EPS)]
            if sq.size > 0:
                return float(max(np.median(sq) / max(d, 1), EPS))
        return float(max(np.mean(np.var(self.X_, axis=0)) / max(n, 1), EPS))

    def _build_base_continuity_graph(self, graph_order: Optional[int] = None) -> csr_matrix:
        """
            Build the reciprocal continuity graph used by the local MDL split code.
        """
        assert self.X_ is not None
        n = self.X_.shape[0]
        if n <= 1:
            return csr_matrix((n, n))

        self._prepare_neighbor_cache(graph_order)
        assert self._graph_rows_ is not None and self._graph_cols_ is not None and self._graph_base_vals_ is not None
        k = int(self._knn_order_)
        directed = coo_matrix((self._graph_base_vals_, (self._graph_rows_, self._graph_cols_)), shape=(n, n)).tocsr()
        graph = directed.minimum(directed.T)
        graph.setdiag(0.0)
        graph.eliminate_zeros()
        n_comp, _ = connected_components(graph, directed=False)
        self.diagnostics_["base_graph"] = self._graph_diagnostics(graph, k, n_comp)
        self.diagnostics_["base_graph"]["symmetrization"] = "reciprocal"
        return graph

    def _ordered_split_cut_codes(self, ordered_indices: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """
            Return graph-cut code for every prefix split in "valid".
        """
        if self.base_graph_ is None:
            return np.zeros(valid.size, dtype=float)
        ordered_indices = np.asarray(ordered_indices, dtype=int)
        valid = np.asarray(valid, dtype=int)
        n_local = int(ordered_indices.size)
        if n_local <= 1 or valid.size == 0:
            return np.zeros(valid.size, dtype=float)

        pos = np.full(self.n_samples_, -1, dtype=np.int32)
        pos[ordered_indices] = np.arange(n_local, dtype=np.int32)
        diff = np.zeros(n_local + 1, dtype=float)
        graph = self.base_graph_

        for i in ordered_indices:
            i = int(i)
            p = int(pos[i])
            start, end = graph.indptr[i], graph.indptr[i + 1]
            nbr = graph.indices[start:end]
            if nbr.size == 0:
                continue
            q = pos[nbr]
            mask = q > p  # each symmetric reciprocal edge is counted once
            if not np.any(mask):
                continue
            q = q[mask].astype(np.int32, copy=False)
            w = graph.data[start:end][mask]
            costs = -np.log(np.maximum(1.0 - w, EPS))
            diff[p + 1] += float(np.sum(costs))
            np.add.at(diff, q + 1, -costs)

        return np.cumsum(diff)[valid]

    def _split_graph_cut_code(self, left_idx: np.ndarray, right_idx: np.ndarray) -> float:
        if self.base_graph_ is None:
            return 0.0
        left_idx = np.asarray(left_idx, dtype=int)
        right_idx = np.asarray(right_idx, dtype=int)
        if left_idx.size == 0 or right_idx.size == 0:
            return math.inf

        if self._split_mark_ is None or self._split_mark_.size != self.n_samples_:
            self._split_mark_ = np.zeros(self.n_samples_, dtype=np.int32)
            self._split_stamp_ = 0
        self._split_stamp_ += 1
        if self._split_stamp_ >= np.iinfo(np.int32).max:
            self._split_mark_.fill(0)
            self._split_stamp_ = 1

        scan_idx, mark_idx = (left_idx, right_idx) if left_idx.size <= right_idx.size else (right_idx, left_idx)
        self._split_mark_[mark_idx] = self._split_stamp_

        graph = self.base_graph_
        cut = 0.0
        for i in scan_idx:
            start, end = graph.indptr[int(i)], graph.indptr[int(i) + 1]
            nbr = graph.indices[start:end]
            if nbr.size == 0:
                continue
            mask = self._split_mark_[nbr] == self._split_stamp_
            if np.any(mask):
                cut += float(np.sum(-np.log(np.maximum(1.0 - graph.data[start:end][mask], EPS))))
        return float(cut)

    def _build_sample_to_ball(self) -> None:
        sample_to_ball = np.full(self.n_samples_, -1, dtype=int)
        for bi, ball in enumerate(self.leaf_nodes_):
            sample_to_ball[ball.indices] = bi
        if np.any(sample_to_ball < 0):
            raise RuntimeError("Some samples are not covered by leaf balls")
        self.sample_to_ball_ = sample_to_ball

    def _build_tree_regularized_graph(self, graph_order: Optional[int] = None) -> csr_matrix:
        """Build the leaf-scale regularized sample graph.

        The directed cost contains only two terms: the self-tuning sample-level
        distance code and the log-ratio of MDL-stable leaf scales. No
        shared-neighbor bridge/support term is used in the proposed R5 method.
        Reciprocal and completed symmetrizations are constructed from the same
        K-independent directed affinity and are selected only at the final
        fixed-K partition stage.
        """
        assert self.sample_to_ball_ is not None
        n = self.n_samples_
        if n <= 1:
            return csr_matrix((n, n))

        self._prepare_neighbor_cache(graph_order)
        assert self._knn_ind_ is not None
        assert self._graph_rows_ is not None and self._graph_cols_ is not None
        assert self._graph_bridge_ is not None
        k = int(self._knn_order_)
        ind = self._knn_ind_

        ball_sigma = np.array([max(b.sigma2, self.sigma2_floor_) for b in self.leaf_nodes_])
        ball_radius = np.array([max(b.radius, EPS) for b in self.leaf_nodes_])
        ball_scale = ball_radius + np.sqrt(np.maximum(ball_sigma, EPS)) + EPS

        bi = self.sample_to_ball_[:, None]
        bj = self.sample_to_ball_[ind]
        scale_code = np.abs(
            np.log(np.maximum(ball_scale[bi], EPS) / np.maximum(ball_scale[bj], EPS))
        )
        final_code = self._graph_bridge_ + scale_code
        vals = np.exp(-np.minimum(np.maximum(final_code, 0.0), MAX_EXP_CODE)).ravel()
        vals = np.minimum(np.maximum(vals, POSITIVE_FLOOR), 1.0 - EPS)

        directed = coo_matrix(
            (vals, (self._graph_rows_, self._graph_cols_)), shape=(n, n)
        ).tocsr()

        reciprocal = directed.minimum(directed.T)
        reciprocal.setdiag(0.0)
        reciprocal.eliminate_zeros()
        n_comp_reciprocal, _ = connected_components(reciprocal, directed=False)

        completed = directed.maximum(directed.T)
        completed.setdiag(0.0)
        completed.eliminate_zeros()
        n_comp_completed, _ = connected_components(completed, directed=False)

        self.reciprocal_graph_ = reciprocal.copy()
        self.completed_graph_ = completed.copy()

        graph, mode, n_comp = self._select_final_graph(int(self.n_clusters))
        self.diagnostics_["sample_graph"] = self._graph_diagnostics(graph, k, n_comp)
        self.diagnostics_["sample_graph"].update({
            "mode": mode,
            "reciprocal_components": int(n_comp_reciprocal),
            "completed_components": int(n_comp_completed),
            "symmetrization_topology_stable": bool(
                int(n_comp_reciprocal) == int(n_comp_completed)
            ),
            "shared_neighbor_refinement": False,
        })
        return graph

    def _select_final_graph(self, k: int) -> Tuple[csr_matrix, str, int]:
        """Select reciprocal components only when they already define K blocks.

        This is the only graph-construction decision that depends on the requested
        fixed cluster number. The learned tree and both affinity graphs have already
        been constructed before this selection is made.
        """
        if self.reciprocal_graph_ is None or self.completed_graph_ is None:
            raise RuntimeError("Final reciprocal/completed graphs are not available")
        c_rec, _ = connected_components(self.reciprocal_graph_, directed=False)
        if int(c_rec) == int(k):
            return self.reciprocal_graph_, "reciprocal_components", int(c_rec)
        c_com, _ = connected_components(self.completed_graph_, directed=False)
        return self.completed_graph_, "completed_spectral", int(c_com)

    @staticmethod
    def _graph_diagnostics(graph: csr_matrix, graph_order: int, n_components: int) -> Dict:
        degree_nnz = np.diff(graph.indptr)
        return {
            "graph_order": int(graph_order),
            "nnz": int(graph.nnz),
            "components": int(n_components),
            "isolated_vertices": int(np.count_nonzero(degree_nnz == 0)),
            "weight_mean": float(np.mean(graph.data)) if graph.nnz else 0.0,
            "weight_min": float(np.min(graph.data)) if graph.nnz else 0.0,
            "weight_max": float(np.max(graph.data)) if graph.nnz else 0.0,
        }

    # ---------------------------- final partition ----------------------------
    def _partition_graph(self, graph: csr_matrix, k: int) -> np.ndarray:
        n = graph.shape[0]
        if k <= 1:
            self.diagnostics_["partition_mode"] = "single_cluster"
            return np.zeros(n, dtype=int)
        k = int(min(max(k, 1), n))
        n_comp, comp_labels = connected_components(graph, directed=False)
        n_comp = int(n_comp)
        if n_comp == k:
            self.diagnostics_["partition_mode"] = "connected_components"
            return _relabel(comp_labels)
        if 1 < n_comp < k:
            self.diagnostics_["partition_mode"] = "componentwise_spectral"
            return self._componentwise_spectral_partition(graph, comp_labels, n_comp, k)
        self.diagnostics_["partition_mode"] = "global_spectral"
        labels, spectral_diag = _deterministic_spectral_partition(graph, k)
        self.diagnostics_["spectral_partition"] = spectral_diag
        return _relabel(labels)

    @staticmethod
    def _allocate_component_budget(sizes: np.ndarray, k: int) -> np.ndarray:
        """Exact discrete-concave allocation of K labels over graph components.

        Let n_t be the size of connected component t and K_t its assigned number
        of clusters.  Under 1 <= K_t <= n_t and sum_t K_t = K, consider

            U(K_1,...,K_c) = sum_t n_t H_{K_t},

        where H_q = sum_{r=1}^q 1/r is the q-th harmonic number.  The marginal
        utility of increasing K_t from q to q+1 is n_t/(q+1), and these marginal
        utilities decrease with q.  Therefore, after assigning one cluster to
        every disconnected component, repeatedly choosing the largest available
        quotient n_t/(K_t+1) is the exact global maximizer of this separable
        discrete-concave objective (an exchange argument / highest-averages rule).

        Since H_q = log(q) + gamma + O(1/q), the continuous relaxation approaches
        max sum_t n_t log K_t, whose stationary solution is K_t proportional to
        n_t.  Hence the rule has a direct size-proportional refinement meaning,
        while preserving at least one cluster for every disconnected component.

        Ties are resolved deterministically by the smallest component index via
        np.argmax.  The upper bound K_t <= n_t prevents empty local clusters.
        """
        sizes = np.asarray(sizes, dtype=float)
        n_comp = int(sizes.size)
        allocation = np.ones(n_comp, dtype=int)
        remaining = int(k - n_comp)
        for _ in range(max(0, remaining)):
            eligible = allocation < sizes.astype(int)
            if not np.any(eligible):
                break
            score = np.full(n_comp, -np.inf, dtype=float)
            score[eligible] = sizes[eligible] / (allocation[eligible].astype(float) + 1.0)
            chosen = int(np.argmax(score))
            allocation[chosen] += 1
        return allocation

    @staticmethod
    def _component_allocation_utility(sizes: np.ndarray, allocation: np.ndarray) -> float:
        """Return U = sum_t n_t H_{K_t} for diagnostics only."""
        sizes = np.asarray(sizes, dtype=float)
        allocation = np.asarray(allocation, dtype=int)
        total = 0.0
        for n_t, k_t in zip(sizes, allocation):
            if k_t < 1:
                return -math.inf
            total += float(n_t) * sum(1.0 / r for r in range(1, int(k_t) + 1))
        return float(total)

    def _componentwise_spectral_partition(self, graph: csr_matrix, comp_labels: np.ndarray, n_comp: int, k: int) -> np.ndarray:
        """Partition a disconnected graph without mixing independent components.

        If 1 < c < K, the c disconnected components already define mutually
        independent blocks of the affinity matrix. They are therefore kept
        separate. The remaining K-c labels are apportioned by the deterministic
        size-aware quotient rule in `_allocate_component_budget`, after which
        spectral clustering is applied only within components receiving more
        than one label. This is an explicit tie-resolution rule for a fixed-K
        partition of a disconnected graph; it is not claimed to solve an exact
        global MDL model-order problem.
        """
        n = graph.shape[0]
        sizes = np.bincount(comp_labels, minlength=n_comp).astype(int)
        allocation = self._allocate_component_budget(sizes, k)

        labels = np.full(n, -1, dtype=int)
        offset = 0
        for comp_id, q in enumerate(allocation):
            idx = np.where(comp_labels == comp_id)[0]
            q = int(min(max(q, 1), idx.size))
            if q <= 1 or idx.size <= 1:
                labels[idx] = offset
                offset += 1
                continue
            subgraph = graph[idx][:, idx]
            sub_labels, sub_diag = _deterministic_spectral_partition(subgraph, q)
            self.diagnostics_.setdefault("component_spectral_partitions", []).append({
                "component_id": int(comp_id),
                "requested_clusters": int(q),
                **sub_diag,
            })
            labels[idx] = _relabel(sub_labels) + offset
            offset += q

        if np.any(labels < 0):
            raise RuntimeError("Component-wise partition failed to assign all samples")
        self.diagnostics_["component_sizes"] = [int(v) for v in sizes]
        self.diagnostics_["component_allocation"] = [int(v) for v in allocation]
        self.diagnostics_["component_allocation_rule"] = "harmonic_highest_averages"
        self.diagnostics_["component_allocation_utility"] = self._component_allocation_utility(sizes, allocation)
        return _relabel(labels)

    def _labels_to_ball_labels(self, labels: np.ndarray) -> np.ndarray:
        ball_labels = np.zeros(len(self.leaf_nodes_), dtype=int)
        for bi, ball in enumerate(self.leaf_nodes_):
            ball_labels[bi] = _majority(labels[ball.indices])
        return _relabel(ball_labels)

    def _partition_total_code(self, labels: np.ndarray) -> float:
        assert self.X_ is not None and self.graph_ is not None
        labels = _relabel(labels)
        n = self.X_.shape[0]
        K = int(len(np.unique(labels)))
        counts = np.bincount(labels, minlength=K)
        total = math.log(K + 1.0) + n * _entropy_from_counts(counts, total=n)

        for lab in range(K):
            total += self._component_code(np.where(labels == lab)[0])

        coo = self.graph_.tocoo()
        upper = coo.row < coo.col
        for i, j, w in zip(coo.row[upper], coo.col[upper], coo.data[upper]):
            if labels[int(i)] != labels[int(j)]:
                total += -math.log(max(1.0 - float(w), EPS))
        return float(total)

    def _component_code(self, idx: np.ndarray) -> float:
        assert self.X_ is not None and self.graph_ is not None and self.sample_to_ball_ is not None
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            return math.inf

        macro = self._leaf_code(self.X_[idx])[0]
        if idx.size <= 1:
            graph_code = 0.0
        else:
            sub = self.graph_[idx][:, idx].copy().tolil()
            sub.setdiag(0.0)
            sub = sub.tocsr()
            if sub.nnz == 0:
                graph_code = idx.size * math.log(idx.size + 1.0)
            else:
                cost_graph = sub.copy()
                cost_graph.data = -np.log(np.maximum(cost_graph.data, EPS))
                n_comp, _ = connected_components(sub, directed=False)
                mst = minimum_spanning_tree(cost_graph).tocoo()
                graph_code = float(np.sum(mst.data) + max(0, n_comp - 1) * idx.size * math.log(idx.size + 1.0))

        ball_ids = self.sample_to_ball_[idx]
        atom_code = float(np.sum([self.leaf_nodes_[int(bi)].leaf_cost / max(self.leaf_nodes_[int(bi)].n, 1) for bi in ball_ids]))
        return float(min(macro, graph_code + atom_code) + BINARY_MODEL_CODE)

import matplotlib.pyplot as plt
import numpy as np

COLOR_LIST_50 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363",
    "#9ecae1", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
    "#e6ab02", "#a6761d", "#666666", "#a6cee3", "#1f78b4",
    "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c", "#fdbf6f",
    "#ff7f00", "#cab2d6", "#6a3d9a", "#ffff99", "#b15928",
]

def visualize_save(path, h, color, title='', point_size=50, alpha=0.7):
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    h = np.asarray(h, dtype=float)
    labels = np.asarray(color).astype(int)

    if h.ndim != 2 or h.shape[0] != labels.size:
        raise ValueError("h must be a 2-D array and labels must match its rows.")

    dim = h.shape[1]
    color_list = COLOR_LIST_50
    n_colors = len(color_list)

    if dim == 2:
        fig = plt.figure(figsize=(10, 10))

        for label in np.unique(labels):
            mask = labels == label
            plt.scatter(
                h[mask, 0],
                h[mask, 1],
                s=point_size,
                alpha=alpha,
                color=color_list[int(label) % n_colors],
            )

        ax = plt.gca()
        ax.axes.xaxis.set_visible(False)
        ax.axes.yaxis.set_visible(False)
        plt.grid(False)

    elif dim >= 3:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        for label in np.unique(labels):
            mask = labels == label
            cluster_points = h[mask, :3]
            ax.scatter(
                cluster_points[:, 0],
                cluster_points[:, 1],
                cluster_points[:, 2],
                s=point_size,
                alpha=alpha,
                color=color_list[int(label) % n_colors],
            )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.grid(False)

    else:
        return

    safe_title = (
        str(title)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )

    pdf_path = output_dir / f"{safe_title}.pdf"
    png_path = output_dir / f"{safe_title}.png"

    plt.savefig(pdf_path, bbox_inches='tight', dpi=300)
    plt.savefig(png_path, bbox_inches='tight', dpi=600, transparent=True)
    plt.close(fig)

# if __name__ == "__main__":
#
#     road = 'Real'
#     fname = 'seeds'
#     ftype = 'mat'
#
#     data = loadmat(f"Datasets/{road}/{fname}.{ftype}")
#     X = data['Feature']
#     y = data['ClassificationResult']
#
#     # with open(f'Datasets/{road}/{fname}.{ftype}', 'r', encoding='utf-8') as f:
#     #     data, meta = arff.loadarff(f)
#     # df = pd.DataFrame(data).values
#     # print(df.shape)
#     # X = df[:, :-1].astype(float)
#     # y = df[:, -1]
#
#     # data = np.loadtxt(f'Datasets/Synthetic/db2.txt')
#     # X = data[:, :-1] # 选择前两列作为特征
#     # print(X.shape)
#     # y = data[:, -1]  # 选择最后一列作为标签
#
#     # df = pd.read_csv(f'Datasets/Synthetic/N_y.csv',header=None)
#     # numpy_array = df.values
#     # X = numpy_array[:,1:]
#     # y = numpy_array[:,0]
#     # print(X.shape, y.shape)
#
#     # data = pd.read_csv('Datasets/Synthetic/banana.csv', header=0)
#     # print(data)
#     # # 分割特征和标签
#     # X = np.array(data.iloc[:, :-1])  # 所有行，去掉第一列（标签列）
#     # y = data.iloc[:, -1]
#
#     y = LabelEncoder().fit_transform(y)
#
#     k = len(set(y))
#     start = time.time()
#     model = MDLGranularBallTreeRegularizedSpectralClustering(n_clusters=k, scale_data=True)
#     pred = model.fit_predict(X)
#     elapsed = time.time() - start
#     rows = []
#     rows.append({
#         "Mode": "MDL-GBTRSC",
#         "K_true": k,
#         "K_pred": int(len(np.unique(pred))),
#         "TreeNodes": int(len(model.nodes_)),
#         "LeafBalls": int(len(model.leaf_nodes_)),
#         "GraphOrder": int(model.diagnostics_["sample_graph"]["graph_order"]),
#         "ARI": float(adjusted_rand_score(y, pred)),
#         "NMI": float(normalized_mutual_info_score(y, pred)),
#         "ACC": float(clustering_accuracy(y, pred)),
#         "Time(s)": float(elapsed),
#         "PartitionCode": float(model.partition_code_) if np.isfinite(model.partition_code_) else None,
#     })
#
#     for r in rows:
#         print(
#             f"K={r['K_pred']} | leaves={r['LeafBalls']:3d} | "
#             f"g={r['GraphOrder']:2d} | ARI={r['ARI']:.4f}  ACC={r['ACC']:.4f}   "
#             f"NMI={r['NMI']:.4f} | {r['Time(s)']:.4f}s"
#         )
#
#     save_path = 'Visualization/'
#     visualize_save(save_path, X, pred, title=fname)

import time
import traceback
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _as_feature_matrix(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _as_label_vector(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr).ravel()


def load_mat_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = loadmat(file_path)
    keys = [key for key in data.keys() if not key.startswith("__")]

    feature_keys = ["Feature", "fea", "X", "data", "features"]
    label_keys = ["ClassificationResult", "gnd", "Y", "y", "labels", "label", "target"]

    X = None
    y = None

    for key in feature_keys:
        if key in data:
            X = _as_feature_matrix(data[key])
            break

    for key in label_keys:
        if key in data:
            y = _as_label_vector(data[key])
            break

    if X is None:
        candidates = []
        for key in keys:
            arr = np.asarray(data[key])
            if arr.ndim == 2 and min(arr.shape) > 1:
                candidates.append((key, arr))
        if not candidates:
            raise ValueError("No valid feature matrix found.")
        candidates.sort(key=lambda item: item[1].size, reverse=True)
        X = _as_feature_matrix(candidates[0][1])

    if y is None:
        for key in keys:
            arr = np.asarray(data[key]).ravel()
            if arr.size in X.shape:
                n_unique = len(np.unique(arr))
                if 1 < n_unique < max(100, arr.size // 2):
                    y = arr
                    break

    if y is None:
        raise ValueError("No valid label vector found.")

    if X.shape[0] != y.size and X.shape[1] == y.size:
        X = X.T

    if X.shape[0] != y.size:
        raise ValueError(f"Feature-label size mismatch: X={X.shape}, y={y.shape}")

    return np.asarray(X, dtype=float), y


def load_arff_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with open(file_path, "r", encoding="utf-8") as f:
        data, _ = arff.loadarff(f)

    df = pd.DataFrame(data)
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy()

    if y.dtype.kind in {"S", "O"}:
        y = np.array([
            v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
            for v in y
        ])

    return X, y


def load_csv_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(file_path)

    values = df.values
    X = values[:, :-1].astype(float)
    y = values[:, -1]

    return X, y


def load_txt_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(file_path)

    X = data[:, :-1]
    y = data[:, -1]

    return X, y


def load_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    suffix = file_path.suffix.lower()

    if suffix == ".mat":
        return load_mat_dataset(file_path)

    if suffix == ".arff":
        return load_arff_dataset(file_path)

    if suffix == ".csv":
        return load_csv_dataset(file_path)

    if suffix == ".txt":
        return load_txt_dataset(file_path)

    raise ValueError(f"Unsupported file type: {suffix}")


def safe_value(value, default=np.nan):
    if value is None:
        return default
    try:
        if np.isfinite(value):
            return value
        return default
    except Exception:
        return value


def get_graph_order(model) -> float:
    diagnostics = getattr(model, "diagnostics_", {})
    sample_graph = diagnostics.get("sample_graph", {}) if isinstance(diagnostics, dict) else {}
    return safe_value(sample_graph.get("graph_order", np.nan))


def _canonicalize_labels(labels: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(np.asarray(labels, dtype=int), return_inverse=True)
    return inverse.astype(int, copy=False)


def compute_clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = _canonicalize_labels(LabelEncoder().fit_transform(np.asarray(y_true)))
    y_pred = _canonicalize_labels(np.asarray(y_pred, dtype=int))

    w = np.zeros((int(y_pred.max()) + 1, int(y_true.max()) + 1), dtype=int)
    np.add.at(w, (y_pred, y_true), 1)

    row, col = linear_sum_assignment(-w)
    return float(w[row, col].sum() / max(len(y_true), 1))


def _is_noise_label(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    mask = np.zeros(labels.shape[0], dtype=bool)

    for i, v in enumerate(labels):
        if isinstance(v, (bytes, bytearray)):
            v = v.decode("utf-8")

        if isinstance(v, str):
            if v.lower() in {"noise", "outlier", "-1"}:
                mask[i] = True
        else:
            try:
                if float(v) == -1:
                    mask[i] = True
            except Exception:
                pass

    return mask


def evaluate_clustering_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    ignore_noise: bool = True,
    ignore_pred_noise: bool = False,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length.")

    removed_samples = 0

    if ignore_noise:
        invalid = _is_noise_label(y_true)

        if ignore_pred_noise:
            invalid = invalid | _is_noise_label(y_pred)

        removed_samples = int(np.sum(invalid))
        valid = ~invalid

        y_true = y_true[valid]
        y_pred = y_pred[valid]

    if y_true.size == 0:
        raise ValueError("No valid samples remain after removing noise labels.")

    yt = LabelEncoder().fit_transform(y_true)
    yp = _canonicalize_labels(LabelEncoder().fit_transform(y_pred))

    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "ACC": float(compute_clustering_accuracy(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "valid_samples": int(y_true.size),
        "removed_samples": int(removed_samples),
    }


def run_one_dataset(
    dataset_name: str,
    dataset_type: str,
    file_path: Path,
    *,
    visualization_dir: Optional[Path] = None,
) -> Dict[str, object]:
    total_start = time.time()

    try:
        if dataset_type == "arff":
            X, y = load_arff_dataset(file_path)

        elif dataset_type == "mat":
            X, y = load_mat_dataset(file_path)

        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")

        raw_y = np.asarray(y).ravel()
        noise_mask = _is_noise_label(raw_y)

        if np.all(noise_mask):
            raise ValueError("All samples are detected as noise labels.")

        n_samples, n_features = X.shape

        n_clusters = len(np.unique(raw_y[~noise_mask]))

        fit_start = time.time()

        model = MDLGranularBallTreeRegularizedSpectralClustering(
            n_clusters=n_clusters,
            scale_data=True,
        )
        pred = model.fit_predict(X)

        runtime = time.time() - fit_start

        pred = LabelEncoder().fit_transform(np.asarray(pred).ravel())

        metric = evaluate_clustering_performance(
            raw_y,
            pred,
            ignore_noise=True,
            ignore_pred_noise=False,
        )

        if dataset_type == "arff" and visualization_dir is not None:
            try:
                visualize_save(visualization_dir, X, pred, title=dataset_name)
            except Exception as exc:
                print(f"  Visualization skipped | {dataset_name}: {type(exc).__name__}: {exc}")

        partition_code = getattr(model, "partition_code_", np.nan)

        return {
            "dataset": dataset_name,
            "type": dataset_type,
            "path": str(file_path),
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "n_clusters": int(n_clusters),
            "K_pred": int(len(np.unique(pred))),
            "TreeNodes": int(len(getattr(model, "nodes_", []))),
            "LeafBalls": int(len(getattr(model, "leaf_nodes_", []))),
            "TreeDepth": model.diagnostics_.get("tree_depth", np.nan),
            "LeafSizeMin": model.diagnostics_.get("leaf_size_min", np.nan),
            "LeafSizeMedian": model.diagnostics_.get("leaf_size_median", np.nan),
            "LeafSizeMean": model.diagnostics_.get("leaf_size_mean", np.nan),
            "LeafSizeMax": model.diagnostics_.get("leaf_size_max", np.nan),
            "GraphOrder": get_graph_order(model),
            "GraphComponents": model.diagnostics_.get("sample_graph", {}).get("components", np.nan),
            "ReciprocalComponents": model.diagnostics_.get("sample_graph", {}).get("reciprocal_components", np.nan),
            "CompletedComponents": model.diagnostics_.get("sample_graph", {}).get("completed_components", np.nan),
            "IsolatedVertices": model.diagnostics_.get("sample_graph", {}).get("isolated_vertices", np.nan),
            "GraphMode": model.diagnostics_.get("sample_graph", {}).get("mode", ""),
            "CrossLeafSupportActive": model.diagnostics_.get("sample_graph", {}).get("cross_leaf_support_active", False),
            "CrossLeafDirectedEdges": model.diagnostics_.get("sample_graph", {}).get("cross_leaf_directed_edges", 0),
            "PartitionMode": model.diagnostics_.get("partition_mode", ""),
            "ComponentAllocation": str(model.diagnostics_.get("component_allocation", [])),
            "AdmissibleCuts": model.diagnostics_.get("admissible_cut_count", np.nan),
            "FullSplitEvals": model.diagnostics_.get("full_split_evals", np.nan),
            "ARI": metric["ARI"],
            "ACC": metric["ACC"],
            "NMI": metric["NMI"],
            "valid_samples": metric["valid_samples"],
            "removed_samples": metric["removed_samples"],
            "runtime_sec": float(runtime),
            "total_sec": float(time.time() - total_start),
            "PartitionCode": safe_value(partition_code, None),
            "status": "ok",
            "error": "",
        }

    except Exception as exc:
        return {
            "dataset": dataset_name,
            "type": dataset_type,
            "path": str(file_path),
            "n_samples": np.nan,
            "n_features": np.nan,
            "n_clusters": np.nan,
            "K_pred": np.nan,
            "TreeNodes": np.nan,
            "LeafBalls": np.nan,
            "GraphOrder": np.nan,
            "ARI": np.nan,
            "ACC": np.nan,
            "NMI": np.nan,
            "valid_samples": np.nan,
            "removed_samples": np.nan,
            "runtime_sec": np.nan,
            "total_sec": float(time.time() - total_start),
            "PartitionCode": np.nan,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def run_batch_experiments(
    root_dir: str = "datasets",
    synthetic_folder: str = "Synthetic1",
    real_folder: str = "Real",
    result_dir: str = "results",
    visualization_dir: str = "results/visualization",
    result_filename: str = "mdl_gbtrsc_batch_results.csv",
) -> pd.DataFrame:
    root_dir = Path(root_dir)
    result_dir = Path(result_dir)
    visualization_dir = Path(visualization_dir)

    result_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir.mkdir(parents=True, exist_ok=True)

    synthetic_dir = root_dir / synthetic_folder
    real_dir = root_dir / real_folder

    synthetic_files = sorted(synthetic_dir.glob("*.arff"))
    real_files = sorted(real_dir.glob("*.mat"))

    tasks = []
    tasks.extend((p.stem, "arff", p) for p in synthetic_files)
    tasks.extend((p.stem, "mat", p) for p in real_files)

    if not tasks:
        raise FileNotFoundError(
            f"No datasets found in {synthetic_dir}/*.arff or {real_dir}/*.mat"
        )

    print(f"Synthetic1 ARFF files: {len(synthetic_files)}")
    print(f"Real MAT files: {len(real_files)}")
    print(f"Total datasets: {len(tasks)}")
    print("-" * 80)

    results = []
    result_path = result_dir / result_filename

    for index, (dataset_name, dataset_type, file_path) in enumerate(tasks, 1):
        print(f"[{index:03d}/{len(tasks):03d}] {dataset_name} ({dataset_type})")

        row = run_one_dataset(
            dataset_name=dataset_name,
            dataset_type=dataset_type,
            file_path=file_path,
            visualization_dir=visualization_dir if dataset_type == "arff" else None,
        )

        results.append(row)

        pd.DataFrame(results).to_csv(
            result_path,
            index=False,
            encoding="utf-8-sig",
        )

        if row["status"] == "ok":
            print(
                f"  OK | K={int(row['n_clusters'])}, pred={int(row['K_pred'])}, "
                f"leaves={int(row['LeafBalls'])}, "
                f"g={int(row['GraphOrder']) if pd.notna(row['GraphOrder']) else -1}, "
                f"ARI={row['ARI']:.6f}, ACC={row['ACC']:.6f}, "
                f"NMI={row['NMI']:.6f}, time={row['runtime_sec']:.3f}s"
            )
        else:
            print(f"  ERROR | {row['error']}")

    df = pd.DataFrame(results)

    df.to_csv(
        result_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("-" * 80)
    print(f"Results saved to: {result_path}")

    ok_df = df[df["status"] == "ok"]

    if not ok_df.empty:
        print("\nSuccessful runs:")
        print(
            ok_df[[
                "dataset",
                "type",
                "n_samples",
                "n_features",
                "n_clusters",
                "K_pred",
                "TreeNodes",
                "LeafBalls",
                "GraphOrder",
                "ARI",
                "ACC",
                "NMI",
                "valid_samples",
                "removed_samples",
                "runtime_sec",
                "PartitionCode",
            ]].to_string(index=False)
        )

    failed_df = df[df["status"] != "ok"]

    if not failed_df.empty:
        print("\nFailed runs:")
        print(
            failed_df[[
                "dataset",
                "type",
                "status",
                "error",
            ]].to_string(index=False)
        )

    return df


# ============================================================================
# Reviewer revision diagnostics (standalone direct-execution section)
# ============================================================================
# This section intentionally keeps reviewer-only ablations outside the R5 core
# computation path above. The whole file is nevertheless self-contained.

from scipy.sparse.csgraph import connected_components as _diag_connected_components

Base = MDLGranularBallTreeRegularizedSpectralClustering


class NoGraphContinuity(Base):
    """Ablation: remove reciprocal graph-continuity regularization from tree splitting."""
    def _ordered_split_cut_codes(self, ordered_indices, valid):
        return np.zeros(np.asarray(valid).size, dtype=float)

    def _split_graph_cut_code(self, left_idx, right_idx):
        return 0.0


class NoLeafScale(Base):
    """Ablation: construct the final sample graph without stable-leaf scale regularization."""
    def _build_tree_regularized_graph(self, graph_order: Optional[int] = None) -> csr_matrix:
        n = self.n_samples_
        if n <= 1:
            return csr_matrix((n, n))
        self._prepare_neighbor_cache(graph_order)
        assert self._graph_rows_ is not None and self._graph_cols_ is not None
        assert self._graph_base_vals_ is not None
        k = int(self._knn_order_)
        directed = coo_matrix(
            (self._graph_base_vals_, (self._graph_rows_, self._graph_cols_)), shape=(n, n)
        ).tocsr()
        reciprocal = directed.minimum(directed.T)
        reciprocal.setdiag(0.0); reciprocal.eliminate_zeros()
        completed = directed.maximum(directed.T)
        completed.setdiag(0.0); completed.eliminate_zeros()
        c_rec, _ = _diag_connected_components(reciprocal, directed=False)
        c_com, _ = _diag_connected_components(completed, directed=False)
        self.reciprocal_graph_ = reciprocal.copy()
        self.completed_graph_ = completed.copy()
        graph, mode, n_comp = self._select_final_graph(int(self.n_clusters))
        self.diagnostics_["sample_graph"] = self._graph_diagnostics(graph, k, n_comp)
        self.diagnostics_["sample_graph"].update({
            "mode": mode,
            "reciprocal_components": int(c_rec),
            "completed_components": int(c_com),
            "symmetrization_topology_stable": bool(int(c_rec) == int(c_com)),
            "shared_neighbor_refinement": False,
        })
        return graph


class AlwaysCompletedGraph(Base):
    """Ablation: always select the completed affinity graph."""
    def _select_final_graph(self, k: int):
        if self.completed_graph_ is None:
            raise RuntimeError("Completed graph is not available")
        c, _ = _diag_connected_components(self.completed_graph_, directed=False)
        return self.completed_graph_, "ablation_always_completed", int(c)


class UnifiedGlobalSpectral(Base):
    """Ablation: bypass component-aware partitioning."""
    def _partition_graph(self, graph, k: int):
        n = graph.shape[0]
        k = int(k)
        if k <= 1:
            self.diagnostics_["partition_mode"] = "ablation_global_single_cluster"
            return np.zeros(n, dtype=int)
        self.diagnostics_["partition_mode"] = "ablation_unified_global_spectral"
        labels, spectral_diag = _deterministic_spectral_partition(graph, k)
        self.diagnostics_["spectral_partition"] = spectral_diag
        return _relabel(labels)


class AlwaysCompletedGlobal(AlwaysCompletedGraph, UnifiedGlobalSpectral):
    """Ablation: completed graph + unified global spectral partition."""
    pass


# ============================================================================
# CONFIG -- normally only this block needs to be edited.
# ============================================================================
# Dataset root must contain:
#   DATASET_ROOT/Real/
#   DATASET_ROOT/Synthetic1/
DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets"

# Any subset of: "ablation", "split", "k".
# The default runs all reviewer-requested diagnostic experiments in sequence.
RUN_SUITES = ("ablation", "split", "k")

# None -> save to <this script>/RevisionDiagnostics/
# Example alternative:

RESULT_DIR = None

# Print the complete table after each suite.
PRINT_FULL_TABLE = True


PAPER_SYNTHETIC = [
    "zelnik6", "zelnik1", "blobs", "zelnik2", "3-spiral", "db2", "jain",
    "zelnik4", "target", "aggregation", "chainlink", "fourty", "wingnut",
    "complex8", "diamond9", "cure-t2-4k", "banana", "cluto-t8-8k",
]


HERE = Path(__file__).resolve().parent


def _resolve_dataset_root() -> Path:
    candidates = [
        Path(DATASET_ROOT),
        HERE / "Datasets",
        HERE,
    ]
    for root in candidates:
        if (root / "Real").is_dir() and (root / "Synthetic1").is_dir():
            return root
    tried = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        "Dataset root not found. The root must contain Real/ and Synthetic1/.\n"
        f"Checked:\n{tried}\n"
        "Edit DATASET_ROOT in the CONFIG block near the end of this file."
    )


def _resolve_result_dir() -> Path:
    out = Path(RESULT_DIR) if RESULT_DIR is not None else HERE / "RevisionDiagnostics"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _diag_load_path(path: Path):
    ext = path.suffix.lower()
    if ext == ".arff":
        return load_arff_dataset(path)
    if ext == ".mat":
        return load_mat_dataset(path)
    if ext == ".csv":
        df = pd.read_csv(path)
        return df.iloc[:, :-1].to_numpy(float), df.iloc[:, -1].to_numpy()
    if ext == ".txt":
        a = np.loadtxt(path)
        return a[:, :-1].astype(float), a[:, -1]
    raise ValueError(f"Unsupported file type: {path}")


def _find_synthetic(root: Path, name: str) -> Path:
    for ext in (".arff", ".mat", ".csv", ".txt"):
        p = root / "Synthetic1" / f"{name}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Synthetic dataset not found: {name}")


def _diag_metrics(y, pred):
    yt = LabelEncoder().fit_transform(np.asarray(y).ravel())
    yp = LabelEncoder().fit_transform(np.asarray(pred).ravel())
    return (
        float(adjusted_rand_score(yt, yp)),
        float(normalized_mutual_info_score(yt, yp)),
    )


def _diag_row(name: str, variant: str, model, y, pred, runtime: float) -> Dict:
    ari, nmi = _diag_metrics(y, pred)
    sg = model.diagnostics_.get("sample_graph", {})
    return {
        "dataset": name,
        "variant": variant,
        "ARI": ari,
        "NMI": nmi,
        "runtime_sec": float(runtime),
        "leaf_balls": int(len(model.leaf_nodes_)),
        "tree_depth": model.diagnostics_.get("tree_depth"),
        "leaf_size_median": model.diagnostics_.get("leaf_size_median"),
        "reciprocal_components": sg.get("reciprocal_components"),
        "completed_components": sg.get("completed_components"),
        "selected_components": sg.get("components"),
        "graph_mode": sg.get("mode"),
        "isolated_vertices": sg.get("isolated_vertices"),
        "symmetrization_topology_stable": sg.get("symmetrization_topology_stable"),
        "partition_mode": model.diagnostics_.get("partition_mode"),
        "component_allocation": str(model.diagnostics_.get("component_allocation", [])),
        "admissible_cuts": model.diagnostics_.get("admissible_cut_count"),
        "full_split_evals": model.diagnostics_.get("full_split_evals"),
    }


def run_revision_ablation(root: Path, out: Path) -> pd.DataFrame:
    variants = [
        ("R5", Base),
        ("w/o graph continuity", NoGraphContinuity),
        ("w/o leaf scale", NoLeafScale),
        ("always completed graph", AlwaysCompletedGraph),
        ("unified global spectral", UnifiedGlobalSpectral),
        ("always completed + global", AlwaysCompletedGlobal),
    ]
    rows: List[Dict] = []
    for di, name in enumerate(PAPER_SYNTHETIC, 1):
        try:
            p = _find_synthetic(root, name)
        except FileNotFoundError:
            print(f"  [skip] {name}: file not found")
            continue
        X, y = _diag_load_path(p)
        K = len(np.unique(np.asarray(y).ravel()))
        print(f"  [{di:02d}/{len(PAPER_SYNTHETIC):02d}] {name} | n={len(X)}, d={X.shape[1]}, K={K}")
        for vname, Cls in variants:
            t0 = time.time()
            model = Cls(K, scale_data=True)
            pred = model.fit_predict(X)
            row = _diag_row(name, vname, model, y, pred, time.time() - t0)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
            print(
                f"      {vname:<28s} ARI={row['ARI']:.6f} "
                f"NMI={row['NMI']:.6f} time={row['runtime_sec']:.3f}s"
            )
    return pd.DataFrame(rows)


def run_revision_split(root: Path, out: Path) -> pd.DataFrame:
    real_tasks = [
        (root / "Real" / "Iris.mat", "Iris"),
        (root / "Real" / "Wine.mat", "Wine"),
        (root / "Real" / "seeds.mat", "Seeds"),
    ]
    synth_names = ["zelnik6", "3-spiral", "aggregation"]
    tasks = list(real_tasks)
    for name in synth_names:
        try:
            tasks.append((_find_synthetic(root, name), name))
        except FileNotFoundError:
            pass

    rows: List[Dict] = []
    for di, (p, name) in enumerate(tasks, 1):
        if not p.exists():
            print(f"  [skip] {name}: {p} not found")
            continue
        X, y = _diag_load_path(p)
        K = len(np.unique(np.asarray(y).ravel()))
        print(f"  [{di:02d}/{len(tasks):02d}] {name} | n={len(X)}, d={X.shape[1]}, K={K}")
        preds = {}
        pair_rows = []
        for mode in ("screened", "exhaustive"):
            t0 = time.time()
            model = Base(K, scale_data=True, split_search=mode)
            pred = model.fit_predict(X)
            preds[mode] = pred
            row = _diag_row(name, mode, model, y, pred, time.time() - t0)
            rows.append(row)
            pair_rows.append(row)
            print(
                f"      {mode:<10s} ARI={row['ARI']:.6f} NMI={row['NMI']:.6f} "
                f"evals={row['full_split_evals']} time={row['runtime_sec']:.3f}s"
            )
        agreement = adjusted_rand_score(
            LabelEncoder().fit_transform(preds["screened"]),
            LabelEncoder().fit_transform(preds["exhaustive"]),
        )
        pair_rows[0]["screened_exhaustive_partition_ARI"] = float(agreement)
        pair_rows[1]["screened_exhaustive_partition_ARI"] = float(agreement)
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"      partition agreement ARI={agreement:.6f}")
    return pd.DataFrame(rows)


def run_revision_k(root: Path, out: Path) -> pd.DataFrame:
    tasks = []
    for name in ("zelnik6", "aggregation", "complex8"):
        try:
            tasks.append((_find_synthetic(root, name), name))
        except FileNotFoundError:
            pass
    tasks += [
        (root / "Real" / "Iris.mat", "Iris"),
        (root / "Real" / "Banknote Authentication.mat", "Banknote"),
        (root / "Real" / "Statlog (Image Segmentation).mat", "Segment"),
    ]

    rows: List[Dict] = []
    for di, (p, name) in enumerate(tasks, 1):
        if not p.exists():
            print(f"  [skip] {name}: {p} not found")
            continue
        X, y = _diag_load_path(p)
        true_k = len(np.unique(np.asarray(y).ravel()))
        print(f"  [{di:02d}/{len(tasks):02d}] {name} | n={len(X)}, d={X.shape[1]}, K={true_k}")
        model = Base(true_k, scale_data=True)
        t_fit = time.time()
        model.fit(X)
        print(f"      fixed tree/affinity fit: {time.time()-t_fit:.3f}s")
        fixed_tree_nodes = len(model.nodes_)
        fixed_leaf_balls = len(model.leaf_nodes_)

        for used_k in sorted(set([max(1, true_k - 1), true_k, true_k + 1])):
            t0 = time.time()
            pred = model.repartition(used_k)
            ari, nmi = _diag_metrics(y, pred)
            sg = model.diagnostics_.get("sample_graph", {})
            row = {
                "dataset": name,
                "true_K": true_k,
                "used_K": used_k,
                "delta_K": used_k - true_k,
                "ARI": ari,
                "NMI": nmi,
                "repartition_sec": time.time() - t0,
                "tree_nodes": fixed_tree_nodes,
                "leaf_balls": fixed_leaf_balls,
                "graph_mode": sg.get("mode"),
                "selected_components": sg.get("components"),
                "partition_mode": model.diagnostics_.get("partition_mode"),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
            print(
                f"      used_K={used_k:<3d} ARI={ari:.6f} NMI={nmi:.6f} "
                f"repartition={row['repartition_sec']:.4f}s"
            )
    return pd.DataFrame(rows)


def run_revision_diagnostics():
    root = _resolve_dataset_root()
    out_dir = _resolve_result_dir()
    suites = tuple(str(s).strip().lower() for s in RUN_SUITES)
    invalid = [s for s in suites if s not in {"ablation", "split", "k"}]
    if invalid:
        raise ValueError(f"Unknown RUN_SUITES entries: {invalid}")

    print("=" * 88)
    print("MDL-GBTRSC R5 Reviewer Diagnostics -- Standalone Direct Version")
    print(f"Dataset root : {root}")
    print(f"Result dir   : {out_dir}")
    print(f"Suites       : {', '.join(suites)}")
    print("=" * 88)

    outputs = {}
    for suite in suites:
        out = out_dir / f"revision_{suite}.csv"
        print(f"\n>>> [{suite.upper()}] START")
        t0 = time.time()
        if suite == "ablation":
            df = run_revision_ablation(root, out)
        elif suite == "split":
            df = run_revision_split(root, out)
        else:
            df = run_revision_k(root, out)
        elapsed = time.time() - t0
        outputs[suite] = df
        print(f">>> [{suite.upper()}] DONE | rows={len(df)} | {elapsed:.3f}s")
        print(f">>> Saved: {out}")
        if PRINT_FULL_TABLE and not df.empty:
            print(df.to_string(index=False))

    manifest = out_dir / "revision_run_manifest.txt"
    with manifest.open("w", encoding="utf-8") as f:
        f.write("MDL-GBTRSC R5 Reviewer Diagnostics\n")
        f.write(f"Dataset root: {root}\n")
        f.write(f"Suites: {', '.join(suites)}\n")
        for suite, df in outputs.items():
            f.write(f"{suite}: {len(df)} rows -> revision_{suite}.csv\n")
    print(f"\nAll requested suites finished. Manifest: {manifest}")


# if __name__ == "__main__":
#     run_revision_diagnostics()

if __name__ == "__main__":
    from sklearn.datasets import make_moons
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    road = 'Real'
    fname = 'HTRU2'
    ftype = 'mat'

    data = loadmat(f"Datasets/{road}/{fname}.{ftype}")
    X = data['Feature']
    y = data['ClassificationResult'].ravel()

    # with open(f'Datasets/{road}/{fname}.{ftype}', 'r', encoding='utf-8') as f:
    #     data, meta = arff.loadarff(f)
    # df = pd.DataFrame(data).values
    # print(df.shape)
    # X = df[:, :-1].astype(float)
    # y = df[:, -1]

    # data = np.loadtxt(f'Datasets/Synthetic/db2.txt')
    # X = data[:, :-1] # 选择前两列作为特征
    # print(X.shape)
    # y = data[:, -1]  # 选择最后一列作为标签

    # df = pd.read_csv(f'Datasets/Synthetic/N_y.csv',header=None)
    # numpy_array = df.values
    # X = numpy_array[:,1:]
    # y = numpy_array[:,0]
    # print(X.shape, y.shape)

    # data = pd.read_csv('Datasets/Synthetic/banana.csv', header=0)
    # print(data)
    # # 分割特征和标签
    # X = np.array(data.iloc[:, :-1])  # 所有行，去掉第一列（标签列）
    # y = data.iloc[:, -1]
    k = len(set(y)) - (1 if (b'noise' in set(y) or -1 in set(y)) else 0)
    y = LabelEncoder().fit_transform(y)

    # X, y = make_moons(n_samples=300, noise=0.05, random_state=0)
    start_time = time.time()
    model = MDLGranularBallTreeRegularizedSpectralClustering(n_clusters=k)
    pred = model.fit_predict(X)

    print("MDL-GBTRSC demo")
    print(f"ARI: {adjusted_rand_score(y, pred):.4f}")
    print(f"NMI: {normalized_mutual_info_score(y, pred):.4f}")
    print(f"time: {time.time() - start_time:.2f}")