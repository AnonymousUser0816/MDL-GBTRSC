# -*- coding: utf-8 -*-
"""
GMM-SC stochastic benchmark runner
==================================

Protocol
--------
- Common feature-wise Min-Max preprocessing.
- Fixed GMM-SC parameters across datasets:
      tau = 0.8
      M   = 250
      s   = 15
- Quantitative evaluation:
      20 independent runs with seeds 0,1,...,19.
      Report mean ± std over the 20 runs.
- Visualization:
      always reuse the prediction from seed=0;
      seed=0 is already one of the 20 quantitative trials and is NOT rerun.
- All stochastic components use the same per-trial seed:
      GaussianMixture,
      Gaussian anchor sampling,
      KMeans.
- Ground-truth noise labels ("noise", "outlier", -1) are excluded only from
  metric calculation and from determining the target K, matching the existing
  benchmark protocol.
- Results are checkpointed once per dataset using atomic CSV writes.

Default folder structure
------------------------
datasets/
    Synthetic1/*.arff
    Real/*.mat

Outputs
-------
GMM_SC_Results/
    gmm_sc_trials.csv
    gmm_sc_dataset_mean_std.csv
    gmm_sc_summary.csv
    gmm_sc_failures.csv
    run_manifest.txt
    visualizations_seed0/

Main-table usage
----------------
Use gmm_sc_dataset_mean_std.csv:
    ARI_mean ± ARI_std
    ACC_mean ± ACC_std
    NMI_mean ± NMI_std

Only rows with complete_20=True should enter the formal main comparison table.
"""

from __future__ import annotations

import argparse
import io
import os
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg
from scipy.io import arff, loadmat
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

warnings.filterwarnings("ignore")


# ============================================================================
# CONFIGURATION
# ============================================================================

PROTOCOL_VERSION = "GMM-SC-20seeds-0to19-seed0-viz-v2-115formats"

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[4] / "datasets"
DEFAULT_RESULT_DIR = None

GMM_SC_SEEDS = tuple(range(20))
VISUALIZATION_SEED = 0

TAU = 0.8
N_ANCHORS = 250
N_NEAREST_ANCHORS = 15

SAVE_VISUALIZATIONS = True
VISUALIZE_SYNTHETIC_ONLY = True

SUPPORTED_SYNTHETIC_EXTENSIONS = (".arff",)
SUPPORTED_REAL_EXTENSIONS = (".mat",)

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

HERE = Path(__file__).resolve().parent


# ============================================================================
# EVALUATION
# ============================================================================

def _canonicalize_labels(labels: Sequence) -> np.ndarray:
    _, inverse = np.unique(np.asarray(labels), return_inverse=True)
    return inverse.astype(int, copy=False)


def compute_clustering_accuracy(
    y_true: Sequence,
    y_pred: Sequence,
) -> float:
    y_true = _canonicalize_labels(y_true)
    y_pred = _canonicalize_labels(y_pred)

    w = np.zeros(
        (int(y_pred.max()) + 1, int(y_true.max()) + 1),
        dtype=np.int64,
    )
    np.add.at(w, (y_pred, y_true), 1)

    row, col = linear_sum_assignment(-w)
    return float(w[row, col].sum() / max(len(y_true), 1))


def _is_noise_label(labels: Sequence) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    mask = np.zeros(labels.shape[0], dtype=bool)

    for i, value in enumerate(labels):
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8", errors="replace")

        if isinstance(value, str):
            mask[i] = value.strip().lower() in {"noise", "outlier", "-1"}
        else:
            try:
                mask[i] = float(value) == -1.0
            except Exception:
                pass

    return mask


def evaluate_clustering_performance(
    y_true: Sequence,
    y_pred: Sequence,
    *,
    ignore_noise: bool = True,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same length.")

    removed_samples = 0

    if ignore_noise:
        invalid = _is_noise_label(y_true)
        removed_samples = int(np.sum(invalid))
        valid = ~invalid
        y_true = y_true[valid]
        y_pred = y_pred[valid]

    if y_true.size == 0:
        raise ValueError("No valid samples remain after removing noise labels.")

    yt = _canonicalize_labels(y_true)
    yp = _canonicalize_labels(y_pred)

    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "ACC": float(compute_clustering_accuracy(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "valid_samples": int(y_true.size),
        "removed_samples": int(removed_samples),
    }


# ============================================================================
# GMM-SC CORE
# ============================================================================

def construct_sparse_anchor_graph(
    X: np.ndarray,
    anchors: np.ndarray,
    s: int = 10,
) -> np.ndarray:
    """
    Construct the object-anchor representation matrix B.
    """
    X = np.asarray(X, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)

    n = X.shape[0]
    M = anchors.shape[0]

    s = min(int(s), M - 1)
    if s <= 0:
        raise ValueError("The number of anchors must be larger than 1.")

    dist = cdist(X, anchors, metric="sqeuclidean")
    B = np.zeros((n, M), dtype=np.float64)

    for i in range(n):
        order = np.argsort(dist[i], kind="mergesort")

        nearest = order[:s]
        next_anchor = order[s]

        e_s1 = float(dist[i, next_anchor])
        e_nearest = dist[i, nearest]

        denominator = s * e_s1 - float(np.sum(e_nearest))

        if denominator <= 1.0e-12:
            B[i, nearest] = 1.0 / s
        else:
            B[i, nearest] = (e_s1 - e_nearest) / denominator

    return B


def run_gmm_sc(
    X: np.ndarray,
    n_clusters: int,
    *,
    M: int = 250,
    tau: float = 0.8,
    s: int = 15,
    random_state: int = 0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    GMM Enhanced Anchor-Based Spectral Clustering.

    All stochastic operations in one trial are controlled by random_state.
    """
    X = np.asarray(X, dtype=np.float64)

    rng = np.random.default_rng(int(random_state))

    n, d = X.shape
    K = int(n_clusters)
    M = min(int(M), n)

    if not (1 <= K <= n):
        raise ValueError(f"Invalid cluster number K={K} for n={n}.")

    # ------------------------------------------------------------------
    # 1. GMM partition
    # ------------------------------------------------------------------
    gmm = GaussianMixture(
        n_components=K,
        covariance_type="full",
        n_init=1,
        random_state=int(random_state),
        reg_covar=1.0e-6,
    )

    gmm.fit(X)
    probs = gmm.predict_proba(X)

    entropy = -np.sum(probs * np.log(probs + 1.0e-12), axis=1)
    entropy_threshold = float(np.quantile(entropy, tau))

    consistent_mask = entropy < entropy_threshold
    uncertain_mask = ~consistent_mask

    consistent_idx = np.where(consistent_mask)[0]
    uncertain_idx = np.where(uncertain_mask)[0]

    final_labels = np.zeros(n, dtype=int)

    if consistent_idx.size > 0:
        final_labels[consistent_idx] = np.argmax(
            probs[consistent_idx],
            axis=1,
        )

    if uncertain_idx.size < K:
        if uncertain_idx.size > 0:
            final_labels[uncertain_idx] = np.argmax(
                probs[uncertain_idx],
                axis=1,
            )

        return final_labels, {
            "n_consistent": int(consistent_idx.size),
            "n_uncertain": int(uncertain_idx.size),
            "n_anchors": 0,
            "entropy_threshold": entropy_threshold,
            "fallback": True,
        }

    X_uncertain = X[uncertain_idx]
    P_uncertain = probs[uncertain_idx]

    # ------------------------------------------------------------------
    # 2. Gaussian anchor sampling
    # ------------------------------------------------------------------
    weights = gmm.weights_
    means = gmm.means_
    covariances = gmm.covariances_

    component_counts = np.floor(weights * M).astype(int)

    while component_counts.sum() < M:
        component_counts[int(np.argmax(weights))] += 1

    while component_counts.sum() > M:
        idx = int(np.argmax(component_counts))
        component_counts[idx] -= 1

    anchors_list: List[np.ndarray] = []

    for k in range(K):
        num_k = int(component_counts[k])

        if num_k <= 0:
            continue

        cov_k = covariances[k] + 1.0e-6 * np.eye(d)

        sampled = rng.multivariate_normal(
            mean=means[k],
            cov=cov_k,
            size=num_k,
        )

        anchors_list.append(np.asarray(sampled, dtype=np.float64))

    if not anchors_list:
        final_labels[uncertain_idx] = np.argmax(
            P_uncertain,
            axis=1,
        )

        return final_labels, {
            "n_consistent": int(consistent_idx.size),
            "n_uncertain": int(uncertain_idx.size),
            "n_anchors": 0,
            "entropy_threshold": entropy_threshold,
            "fallback": True,
        }

    anchors = np.vstack(anchors_list)
    anchors = np.clip(anchors, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 3. Anchor-based spectral clustering of uncertain objects
    # ------------------------------------------------------------------
    B = construct_sparse_anchor_graph(
        X_uncertain,
        anchors,
        s=s,
    )

    col_sum = np.sum(B, axis=0)
    valid_anchor_mask = col_sum > 1.0e-12

    B = B[:, valid_anchor_mask]
    col_sum = col_sum[valid_anchor_mask]

    if B.shape[1] < K:
        final_labels[uncertain_idx] = np.argmax(
            P_uncertain,
            axis=1,
        )

        return final_labels, {
            "n_consistent": int(consistent_idx.size),
            "n_uncertain": int(uncertain_idx.size),
            "n_anchors": int(B.shape[1]),
            "entropy_threshold": entropy_threshold,
            "fallback": True,
        }

    delta_inv_sqrt = np.diag(
        1.0 / np.sqrt(col_sum + 1.0e-12)
    )
    G = B @ delta_inv_sqrt

    U, _, _ = scipy.linalg.svd(
        G,
        full_matrices=False,
        check_finite=False,
    )

    embedding = U[:, :K]

    row_norm = np.linalg.norm(
        embedding,
        axis=1,
        keepdims=True,
    )
    embedding = embedding / (row_norm + 1.0e-12)

    km = KMeans(
        n_clusters=K,
        n_init=10,
        random_state=int(random_state),
    )

    uncertain_cluster_labels = km.fit_predict(embedding)

    # ------------------------------------------------------------------
    # 4. Cluster alignment
    # ------------------------------------------------------------------
    aligned_uncertain_labels = np.zeros_like(
        uncertain_cluster_labels
    )

    for cluster_id in range(K):
        members = np.where(
            uncertain_cluster_labels == cluster_id
        )[0]

        if members.size == 0:
            continue

        component_scores = np.sum(
            P_uncertain[members],
            axis=0,
        )
        aligned_label = int(np.argmax(component_scores))

        aligned_uncertain_labels[members] = aligned_label

    final_labels[uncertain_idx] = aligned_uncertain_labels

    return final_labels, {
        "n_consistent": int(consistent_idx.size),
        "n_uncertain": int(uncertain_idx.size),
        "n_anchors": int(anchors.shape[0]),
        "entropy_threshold": entropy_threshold,
        "fallback": False,
    }


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_save(
    path: Path,
    h: np.ndarray,
    color: Sequence,
    title: str = "",
    point_size: int = 50,
    alpha: float = 0.7,
) -> Optional[Tuple[Path, Path]]:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    h = np.asarray(h, dtype=float)
    labels = _canonicalize_labels(color)

    if h.ndim != 2 or h.shape[0] != labels.size:
        raise ValueError(
            "h must be a 2-D array and labels must match its rows."
        )

    dim = h.shape[1]

    if dim < 2:
        return None

    n_colors = len(COLOR_LIST_50)

    if dim == 2:
        fig = plt.figure(figsize=(10, 10))

        for label in np.unique(labels):
            mask = labels == label
            plt.scatter(
                h[mask, 0],
                h[mask, 1],
                s=point_size,
                alpha=alpha,
                color=COLOR_LIST_50[int(label) % n_colors],
            )

        ax = plt.gca()
        ax.axes.xaxis.set_visible(False)
        ax.axes.yaxis.set_visible(False)
        plt.grid(False)

    else:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection="3d")

        for label in np.unique(labels):
            mask = labels == label
            cluster_points = h[mask, :3]

            ax.scatter(
                cluster_points[:, 0],
                cluster_points[:, 1],
                cluster_points[:, 2],
                s=point_size,
                alpha=alpha,
                color=COLOR_LIST_50[int(label) % n_colors],
            )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.grid(False)

    safe_title = (
        str(title)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )

    pdf_path = output_dir / f"{safe_title}.pdf"
    png_path = output_dir / f"{safe_title}.png"

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
        dpi=300,
    )
    plt.savefig(
        png_path,
        bbox_inches="tight",
        dpi=600,
        transparent=True,
    )
    plt.close(fig)

    return pdf_path, png_path


# ============================================================================
# DATA LOADING
# ============================================================================

def _as_feature_matrix(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    return arr


def _as_label_vector(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr).ravel()


def load_arff_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Windows-safe ARFF reader:
        utf-8-sig -> utf-8 -> latin-1.
    """
    raw = Path(file_path).read_bytes()

    text = None

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise UnicodeError(f"Unable to decode ARFF: {file_path}")

    data, _ = arff.loadarff(io.StringIO(text))
    df = pd.DataFrame(data)

    if df.shape[1] < 2:
        raise ValueError(
            "ARFF must contain at least one feature and one label column."
        )

    X = (
        df.iloc[:, :-1]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    y = df.iloc[:, -1].to_numpy()

    if y.dtype.kind in {"S", "O"}:
        y = np.asarray(
            [
                value.decode("utf-8", errors="replace")
                if isinstance(value, (bytes, bytearray))
                else str(value)
                for value in y
            ]
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("ARFF features contain NaN/Inf.")

    return X, y


def load_mat_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    data = loadmat(file_path)
    keys = [key for key in data if not key.startswith("__")]

    feature_keys = (
        "Feature",
        "fea",
        "X",
        "data",
        "features",
    )
    label_keys = (
        "ClassificationResult",
        "gnd",
        "Y",
        "y",
        "labels",
        "label",
        "target",
        "truth",
    )

    X = next(
        (
            _as_feature_matrix(data[key])
            for key in feature_keys
            if key in data
        ),
        None,
    )
    y = next(
        (
            _as_label_vector(data[key])
            for key in label_keys
            if key in data
        ),
        None,
    )

    if X is None:
        candidates = []

        for key in keys:
            arr = np.asarray(data[key])

            if arr.ndim == 2 and min(arr.shape) > 1:
                candidates.append(arr)

        if not candidates:
            raise ValueError(
                "No valid feature matrix found in MAT file."
            )

        X = _as_feature_matrix(
            max(candidates, key=lambda a: a.size)
        )

    if y is None:
        for key in keys:
            arr = np.asarray(data[key]).ravel()

            if arr.size not in X.shape:
                continue

            n_unique = len(np.unique(arr))

            if 1 < n_unique < max(100, arr.size // 2):
                y = arr
                break

    if y is None:
        raise ValueError(
            "No valid label vector found in MAT file."
        )

    y = np.asarray(y).ravel()

    if X.shape[0] != y.size and X.shape[1] == y.size:
        X = X.T

    if X.shape[0] != y.size:
        raise ValueError(
            f"Feature-label mismatch: X={X.shape}, y={y.shape}"
        )

    X = np.asarray(X, dtype=np.float64)

    if not np.all(np.isfinite(X)):
        raise ValueError("MAT features contain NaN/Inf.")

    return X, y



def load_csv_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(file_path)

    if df.shape[1] < 2:
        raise ValueError(
            "CSV must contain at least one feature and one label column."
        )

    values = df.values
    X = values[:, :-1].astype(float)
    y = values[:, -1]

    if not np.all(np.isfinite(X)):
        raise ValueError("CSV features contain NaN/Inf.")

    return X, y


def load_txt_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    first = ""

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        errors="replace",
    ) as fh:
        for line in fh:
            stripped = line.strip()

            if stripped and not stripped.startswith("#"):
                first = stripped
                break

    if not first:
        raise ValueError(f"Empty TXT dataset: {file_path}")

    if "," in first:
        delimiter = ","
    elif ";" in first:
        delimiter = ";"
    elif "\t" in first:
        delimiter = "\t"
    else:
        delimiter = None

    data = np.loadtxt(
        file_path,
        delimiter=delimiter,
    )
    data = np.asarray(data, dtype=float)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            "TXT dataset must contain at least one feature and one label column."
        )

    X = data[:, :-1]
    y = data[:, -1]

    if not np.all(np.isfinite(X)):
        raise ValueError("TXT features contain NaN/Inf.")

    return X, y


def load_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    suffix = file_path.suffix.lower()

    if suffix == ".arff":
        return load_arff_dataset(file_path)

    if suffix == ".mat":
        return load_mat_dataset(file_path)

    if suffix == ".csv":
        return load_csv_dataset(file_path)

    if suffix == ".txt":
        return load_txt_dataset(file_path)

    raise ValueError(f"Unsupported dataset type: {suffix}")


def discover_tasks(
    root_dir: Path,
    synthetic_folder: str,
    real_folder: str,
) -> List[Tuple[str, str, Path]]:
    """
    Discover the formal MDL-GBTRSC benchmark formats:
    .arff, .mat, .csv, .txt.
    """
    root_dir = Path(root_dir)

    synthetic_dir = root_dir / synthetic_folder
    real_dir = root_dir / real_folder

    supported = {".arff", ".mat", ".csv", ".txt"}
    tasks: List[Tuple[str, str, Path]] = []

    if synthetic_dir.is_dir():
        for path in synthetic_dir.iterdir():
            if path.is_file() and path.suffix.lower() in supported:
                tasks.append(
                    ("Synthetic1", path.suffix.lower(), path)
                )

    if real_dir.is_dir():
        for path in real_dir.iterdir():
            if path.is_file() and path.suffix.lower() in supported:
                tasks.append(
                    ("Real", path.suffix.lower(), path)
                )

    tasks.sort(
        key=lambda item: (
            item[0],
            item[2].name.lower(),
        )
    )

    return tasks


# ============================================================================
# OUTPUT HELPERS
# ============================================================================

def atomic_to_csv(
    df: pd.DataFrame,
    path: Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(
        tmp,
        index=False,
        encoding="utf-8-sig",
    )
    os.replace(tmp, path)


def replace_trial_rows(
    rows: List[dict],
    new_rows: List[dict],
    suite: str,
    dataset: str,
) -> List[dict]:
    rows = [
        row
        for row in rows
        if not (
            str(row.get("suite")) == str(suite)
            and str(row.get("dataset")) == str(dataset)
        )
    ]

    rows.extend(new_rows)
    return rows


def build_dataset_mean_std(
    trials: pd.DataFrame,
) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()

    ok = trials[trials["status"] == "ok"].copy()

    rows = []

    for (suite, dataset), group in ok.groupby(
        ["suite", "dataset"],
        sort=True,
    ):
        seeds = sorted(
            int(v)
            for v in group["seed"].tolist()
        )

        expected = list(GMM_SC_SEEDS)
        complete = seeds == expected

        first = group.iloc[0]

        seed0_group = group[
            group["seed"].astype(int) == VISUALIZATION_SEED
        ]

        row = {
            "method": "GMM-SC",
            "suite": suite,
            "dataset": dataset,
            "n_samples": int(first["n_samples"]),
            "n_features": int(first["n_features"]),
            "K": int(first["K"]),
            "tau": float(first["tau"]),
            "M": int(first["M"]),
            "s": int(first["s"]),
            "trials_ok": int(len(group)),
            "complete_20": bool(complete),
            "ARI_mean": float(group["ARI"].mean()),
            "ARI_std": float(group["ARI"].std(ddof=1))
            if len(group) > 1 else 0.0,
            "ACC_mean": float(group["ACC"].mean()),
            "ACC_std": float(group["ACC"].std(ddof=1))
            if len(group) > 1 else 0.0,
            "NMI_mean": float(group["NMI"].mean()),
            "NMI_std": float(group["NMI"].std(ddof=1))
            if len(group) > 1 else 0.0,
            "runtime_mean_sec": float(
                group["runtime_sec"].mean()
            ),
            "runtime_std_sec": float(
                group["runtime_sec"].std(ddof=1)
            )
            if len(group) > 1 else 0.0,
            "fallback_rate": float(
                group["fallback"].astype(float).mean()
            ),
            "n_consistent_mean": float(
                group["n_consistent"].mean()
            ),
            "n_uncertain_mean": float(
                group["n_uncertain"].mean()
            ),
            "n_anchors_mean": float(
                group["n_anchors"].mean()
            ),
            "protocol_version": PROTOCOL_VERSION,
        }

        if not seed0_group.empty:
            seed0 = seed0_group.iloc[0]
            row.update(
                {
                    "seed0_ARI": float(seed0["ARI"]),
                    "seed0_ACC": float(seed0["ACC"]),
                    "seed0_NMI": float(seed0["NMI"]),
                }
            )

        rows.append(row)

    return pd.DataFrame(rows)


def build_suite_summary(
    dataset_summary: pd.DataFrame,
) -> pd.DataFrame:
    if dataset_summary.empty:
        return pd.DataFrame()

    complete = dataset_summary[
        dataset_summary["complete_20"] == True
    ].copy()

    rows = []

    for suite_name in ("Synthetic1", "Real", "ALL"):
        subset = (
            complete
            if suite_name == "ALL"
            else complete[complete["suite"] == suite_name]
        )

        if subset.empty:
            continue

        rows.append(
            {
                "suite": suite_name,
                "datasets_complete_20": int(len(subset)),
                "mean_of_dataset_ARI_means": float(
                    subset["ARI_mean"].mean()
                ),
                "mean_of_dataset_ACC_means": float(
                    subset["ACC_mean"].mean()
                ),
                "mean_of_dataset_NMI_means": float(
                    subset["NMI_mean"].mean()
                ),
                "mean_runtime_sec": float(
                    subset["runtime_mean_sec"].mean()
                ),
                "mean_within_dataset_ARI_std": float(
                    subset["ARI_std"].mean()
                ),
                "mean_within_dataset_ACC_std": float(
                    subset["ACC_std"].mean()
                ),
                "mean_within_dataset_NMI_std": float(
                    subset["NMI_std"].mean()
                ),
                "protocol_version": PROTOCOL_VERSION,
            }
        )

    return pd.DataFrame(rows)


def write_all_outputs(
    trial_rows: List[dict],
    trials_file: Path,
    dataset_file: Path,
    summary_file: Path,
    failures_file: Path,
) -> None:
    trials = pd.DataFrame(trial_rows)

    if not trials.empty:
        trials = trials.sort_values(
            ["suite", "dataset", "seed"]
        ).reset_index(drop=True)

    atomic_to_csv(trials, trials_file)

    dataset_summary = build_dataset_mean_std(trials)
    atomic_to_csv(dataset_summary, dataset_file)

    suite_summary = build_suite_summary(dataset_summary)
    atomic_to_csv(suite_summary, summary_file)

    if trials.empty:
        failures = pd.DataFrame()
    else:
        failures = trials[
            trials["status"] != "ok"
        ].copy()

    atomic_to_csv(failures, failures_file)


# ============================================================================
# ONE DATASET: 20 INDEPENDENT RUNS
# ============================================================================

def run_one_dataset_20_seeds(
    *,
    suite: str,
    dataset_type: str,
    file_path: Path,
    visualization_dir: Optional[Path],
    tau: float,
    M: int,
    s: int,
) -> List[dict]:
    dataset_name = file_path.stem

    X_raw, y = load_dataset(file_path)

    raw_y = np.asarray(y).ravel()
    noise_mask = _is_noise_label(raw_y)

    if np.all(noise_mask):
        raise ValueError(
            "All samples are detected as ground-truth noise."
        )

    n_samples, n_features = X_raw.shape
    K = int(len(np.unique(raw_y[~noise_mask])))

    X = MinMaxScaler(
        feature_range=(0.0, 1.0)
    ).fit_transform(X_raw)

    rows: List[dict] = []

    # Reused exactly from the quantitative seed=0 trial.
    seed0_prediction: Optional[np.ndarray] = None

    for seed in GMM_SC_SEEDS:
        print(f"    seed={seed:02d}", end="")

        row = {
            "method": "GMM-SC",
            "suite": suite,
            "dataset": dataset_name,
            "type": dataset_type,
            "path": str(file_path),
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "K": K,
            "tau": float(tau),
            "M": int(M),
            "s": int(s),
            "seed": int(seed),
            "protocol_version": PROTOCOL_VERSION,
        }

        try:
            fit_start = time.perf_counter()

            y_pred, info = run_gmm_sc(
                X=X,
                n_clusters=K,
                M=M,
                tau=tau,
                s=s,
                random_state=int(seed),
            )

            runtime = time.perf_counter() - fit_start

            y_pred = _canonicalize_labels(y_pred)

            if y_pred.size != raw_y.size:
                raise ValueError(
                    f"Prediction size mismatch: "
                    f"y={raw_y.shape}, pred={y_pred.shape}"
                )

            metric = evaluate_clustering_performance(
                raw_y,
                y_pred,
                ignore_noise=True,
            )

            row.update(
                {
                    "K_pred": int(len(np.unique(y_pred))),
                    "n_consistent": int(info["n_consistent"]),
                    "n_uncertain": int(info["n_uncertain"]),
                    "n_anchors": int(info["n_anchors"]),
                    "entropy_threshold": float(
                        info["entropy_threshold"]
                    ),
                    "fallback": bool(info["fallback"]),
                    "ARI": metric["ARI"],
                    "ACC": metric["ACC"],
                    "NMI": metric["NMI"],
                    "valid_samples": metric["valid_samples"],
                    "removed_samples": metric["removed_samples"],
                    "runtime_sec": float(runtime),
                    "status": "ok",
                    "error": "",
                }
            )

            if seed == VISUALIZATION_SEED:
                seed0_prediction = y_pred.copy()

            print(
                f" | ARI={row['ARI']:.4f}"
                f" ACC={row['ACC']:.4f}"
                f" NMI={row['NMI']:.4f}"
                f" time={runtime:.3f}s"
            )

        except Exception as exc:
            row.update(
                {
                    "K_pred": np.nan,
                    "n_consistent": np.nan,
                    "n_uncertain": np.nan,
                    "n_anchors": np.nan,
                    "entropy_threshold": np.nan,
                    "fallback": np.nan,
                    "ARI": np.nan,
                    "ACC": np.nan,
                    "NMI": np.nan,
                    "valid_samples": np.nan,
                    "removed_samples": np.nan,
                    "runtime_sec": np.nan,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=5),
                }
            )

            print(f" | ERROR: {row['error']}")

        rows.append(row)

    # Visualization reuses the seed=0 quantitative prediction.
    if (
        visualization_dir is not None
        and seed0_prediction is not None
    ):
        try:
            visualize_save(
                visualization_dir,
                X,
                seed0_prediction,
                title=(
                    f"{dataset_name}_GMM-SC_"
                    f"seed{VISUALIZATION_SEED}"
                ),
            )
        except Exception as exc:
            print(
                "    visualization skipped: "
                f"{type(exc).__name__}: {exc}"
            )

    return rows


# ============================================================================
# FULL BENCHMARK
# ============================================================================

def run_batch_experiments(
    *,
    root_dir: Path,
    synthetic_folder: str,
    real_folder: str,
    result_dir: Path,
    tau: float,
    M: int,
    s: int,
    save_visualizations: bool,
    fresh: bool,
    rerun_errors: bool,
) -> pd.DataFrame:
    root_dir = Path(root_dir)
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    trials_file = result_dir / "gmm_sc_trials.csv"
    dataset_file = result_dir / "gmm_sc_dataset_mean_std.csv"
    summary_file = result_dir / "gmm_sc_summary.csv"
    failures_file = result_dir / "gmm_sc_failures.csv"
    manifest_file = result_dir / "run_manifest.txt"
    visualization_dir = result_dir / "visualizations_seed0"

    tasks = discover_tasks(
        root_dir,
        synthetic_folder,
        real_folder,
    )

    if not tasks:
        raise FileNotFoundError(
            f"No datasets found under {root_dir}."
        )

    if not fresh and trials_file.exists():
        old = pd.read_csv(trials_file)
        trial_rows = old.to_dict("records")
    else:
        old = pd.DataFrame()
        trial_rows: List[dict] = []

    done = set()

    if not old.empty:
        for (suite, dataset), group in old.groupby(
            ["suite", "dataset"]
        ):
            seeds_ok = sorted(
                int(v)
                for v in group.loc[
                    group["status"] == "ok",
                    "seed",
                ].tolist()
            )

            all_20_ok = seeds_ok == list(GMM_SC_SEEDS)

            if all_20_ok:
                done.add((str(suite), str(dataset)))
            elif not rerun_errors:
                done.add((str(suite), str(dataset)))

    manifest = [
        "GMM-SC stochastic full benchmark",
        f"Protocol version: {PROTOCOL_VERSION}",
        f"Timestamp: {pd.Timestamp.now().isoformat()}",
        f"Dataset root: {root_dir}",
        f"Datasets discovered: {len(tasks)}",
        "Preprocessing: feature-wise MinMax",
        f"tau: {tau}",
        f"M anchors: {M}",
        f"s nearest anchors: {s}",
        f"Evaluation seeds: {list(GMM_SC_SEEDS)}",
        f"Number of independent trials: {len(GMM_SC_SEEDS)}",
        (
            "Visualization prediction: exact quantitative "
            f"seed={VISUALIZATION_SEED} result"
        ),
        (
            "Randomness controlled per trial in: "
            "GaussianMixture, Gaussian anchor sampling, KMeans"
        ),
        "Main table: dataset-wise mean ± sample std over 20 seeds",
        f"Save visualizations: {save_visualizations}",
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
    ]

    manifest_file.write_text(
        "\n".join(manifest) + "\n",
        encoding="utf-8",
    )

    print(f"Datasets: {len(tasks)}")
    print(f"Seeds   : {list(GMM_SC_SEEDS)}")
    print("-" * 80)

    for index, (suite, dataset_type, file_path) in enumerate(
        tasks,
        start=1,
    ):
        dataset_name = file_path.stem
        key = (suite, dataset_name)

        if key in done:
            print(
                f"[{index:03d}/{len(tasks):03d}] "
                f"skip {suite}/{file_path.name}"
            )
            continue

        print(
            f"\n[{index:03d}/{len(tasks):03d}] "
            f"{suite}/{file_path.name}"
        )

        try:
            use_viz = (
                save_visualizations
                and (
                    not VISUALIZE_SYNTHETIC_ONLY
                    or suite == "Synthetic1"
                )
            )

            dataset_rows = run_one_dataset_20_seeds(
                suite=suite,
                dataset_type=dataset_type,
                file_path=file_path,
                visualization_dir=(
                    visualization_dir
                    if use_viz
                    else None
                ),
                tau=tau,
                M=M,
                s=s,
            )

        except Exception as exc:
            dataset_rows = []

            for seed in GMM_SC_SEEDS:
                dataset_rows.append(
                    {
                        "method": "GMM-SC",
                        "suite": suite,
                        "dataset": dataset_name,
                        "type": dataset_type,
                        "path": str(file_path),
                        "seed": int(seed),
                        "tau": float(tau),
                        "M": int(M),
                        "s": int(s),
                        "protocol_version": PROTOCOL_VERSION,
                        "status": "error",
                        "error": (
                            f"{type(exc).__name__}: {exc}"
                        ),
                        "traceback": traceback.format_exc(
                            limit=5
                        ),
                    }
                )

            print(
                f"  DATASET ERROR: "
                f"{type(exc).__name__}: {exc}"
            )

        trial_rows = replace_trial_rows(
            trial_rows,
            dataset_rows,
            suite,
            dataset_name,
        )

        # Checkpoint once per dataset, not once per seed.
        write_all_outputs(
            trial_rows,
            trials_file,
            dataset_file,
            summary_file,
            failures_file,
        )

    # Final consistency write.
    write_all_outputs(
        trial_rows,
        trials_file,
        dataset_file,
        summary_file,
        failures_file,
    )

    print("\nFinished.")
    print(f"Trials          : {trials_file}")
    print(f"Dataset mean±std: {dataset_file}")
    print(f"Suite summary   : {summary_file}")
    print(f"Failures        : {failures_file}")

    return pd.DataFrame(trial_rows)


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run GMM-SC with 20 seeds (0-19), "
            "report mean±std, and reuse seed=0 for visualization."
        )
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root containing Synthetic1/ and Real/.",
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help=(
            "Output directory. Default: GMM_SC_Results beside this script."
        ),
    )

    parser.add_argument(
        "--tau",
        type=float,
        default=TAU,
    )

    parser.add_argument(
        "--anchors",
        type=int,
        default=N_ANCHORS,
    )

    parser.add_argument(
        "--nearest-anchors",
        type=int,
        default=N_NEAREST_ANCHORS,
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoints and rerun all datasets.",
    )

    parser.add_argument(
        "--keep-errors",
        action="store_true",
        help=(
            "When resuming, do not rerun incomplete/error datasets."
        ),
    )

    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable seed=0 PDF/PNG visualization export.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    result_dir = (
        args.result_dir
        if args.result_dir is not None
        else HERE / "GMM_SC_Results"
    )

    run_batch_experiments(
        root_dir=args.data_root,
        synthetic_folder="Synthetic1",
        real_folder="Real",
        result_dir=result_dir,
        tau=float(args.tau),
        M=int(args.anchors),
        s=int(args.nearest_anchors),
        save_visualizations=not args.no_viz,
        fresh=bool(args.fresh),
        rerun_errors=not bool(args.keep_errors),
    )


if __name__ == "__main__":
    main()
