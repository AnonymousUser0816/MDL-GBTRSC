"""
STSC-FK: Fixed-K Self-Tuning Spectral Clustering
================================================

Basis
-----
L. Zelnik-Manor and P. Perona,
"Self-Tuning Spectral Clustering," NeurIPS 2004.

This benchmark retains the self-tuning local affinity from the original paper:

    sigma_i = distance from x_i to its 7th nearest neighbor

    W_ij = exp( -||x_i-x_j||^2 / (sigma_i sigma_j) ),  i != j

The original paper additionally proposes automatic model-order selection through
eigenvector rotation. That part is intentionally NOT used here because the
MDL-GBTRSC benchmark supplies the target cluster number K to fixed-K methods.

Accordingly, this baseline should be named:
    STSC-FK
or:
    STSC (fixed-K)

Fixed-K partition
-----------------
The self-tuning affinity is passed to a deterministic fixed-K spectral
partition using scikit-learn's cluster_qr assignment. This avoids introducing
random K-means variability and isolates the contribution of the self-tuning
local-scale affinity.

Experimental protocol
---------------------
- Common feature-wise Min-Max preprocessing.
- Local-scale neighbor: 7.
- Fixed K supplied by the benchmark protocol.
- Deterministic execution: one run per dataset.
- VISUALIZATION_SEED = 0 is retained as the common paper-figure convention,
  although STSC-FK itself is deterministic under cluster_qr.
- Seed-0 visualizations are exported as PDF and transparent PNG.
- Dense self-tuning affinity is constructed blockwise to reduce temporary
  memory; the mathematical affinity remains dense and unchanged.
- A hardware memory guard may record ME for datasets whose dense spectral
  working set is unsafe. It never changes the algorithm.

Default dataset root
--------------------
datasets
with subfolders:
    Synthetic1
    Real

Output
------
STSC_FK_Results/
    stsc_fk_results.csv
    stsc_fk_summary.csv
    stsc_fk_failures.csv
    visualizations_seed0/
    run_manifest.txt

Usage
-----
python stsc_fk.py

python stsc_fk.py \
    --data-root "datasets" \
    --result-dir "results/stsc_fk" \
    --fresh

Dependencies
------------
pip install numpy pandas scipy scikit-learn matplotlib psutil
"""

from __future__ import annotations

import argparse
import io
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.io.arff import loadarff
from scipy.optimize import linear_sum_assignment

from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[4] / "datasets"
DEFAULT_RESULT_DIR = None

RUN_SYNTHETIC = True
RUN_REAL = True

LOCAL_SCALE_NEIGHBOR = 7

# Dense affinity is mathematically intrinsic to this STSC-FK implementation.
# The block size changes temporary memory only, never the affinity values.
AFFINITY_BLOCK_ROWS = 512

# Infrastructure-only hardware protection.
ENABLE_MEMORY_GUARD = True
MEMORY_GUARD_FRACTION = 0.70

# Common visualization convention for the paper.
VISUALIZATION_SEED = 0
SAVE_VISUALIZATIONS = True
VISUALIZATION_POINT_SIZE = 50
VISUALIZATION_ALPHA = 0.7

SUPPORTED_EXTENSIONS = (".mat", ".arff", ".csv", ".txt")

PROTOCOL_VERSION = "STSC-FK-v1-deterministic-k7"
HERE = Path(__file__).resolve().parent


# ============================================================================
# DATA I/O
# ============================================================================

def _feature_label_candidates_from_mat(
    data: dict,
) -> Tuple[np.ndarray, np.ndarray | None]:
    keys = [k for k in data if not k.startswith("__")]

    xkeys = ("Feature", "fea", "X", "data", "features")
    ykeys = (
        "ClassificationResult",
        "gnd",
        "Y",
        "y",
        "labels",
        "label",
        "target",
        "truth",
    )

    X = next((np.asarray(data[k]) for k in xkeys if k in data), None)
    y = next(
        (np.asarray(data[k]).ravel() for k in ykeys if k in data),
        None,
    )

    if X is None:
        candidates = [
            np.asarray(data[k])
            for k in keys
            if np.asarray(data[k]).ndim == 2
            and min(np.asarray(data[k]).shape) > 1
        ]
        if not candidates:
            raise ValueError("No valid 2-D feature matrix found in MAT file.")
        X = max(candidates, key=lambda a: a.size)

    if y is None:
        for k in keys:
            a = np.asarray(data[k]).ravel()
            if a.size not in X.shape:
                continue
            n_unique = len(np.unique(a))
            if 1 < n_unique < max(100, a.size // 2):
                y = a
                break

    return X, y


def load_mat_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = loadmat(path)
    X, y = _feature_label_candidates_from_mat(data)

    if y is None:
        raise ValueError("No valid label vector found in MAT file.")

    X = np.asarray(X)
    y = np.asarray(y).ravel()

    if X.shape[0] != y.size and X.shape[1] == y.size:
        X = X.T

    if X.shape[0] != y.size:
        raise ValueError(f"Feature-label mismatch: X={X.shape}, y={y.shape}")

    return np.asarray(X, dtype=np.float64), y


def load_arff_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Windows-safe ARFF reader using one dataset-independent decoding policy:
        utf-8-sig -> utf-8 -> latin-1.
    """
    raw = path.read_bytes()

    text = None
    used_encoding = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise UnicodeError(f"Unable to decode ARFF file: {path}")

    data, _ = loadarff(io.StringIO(text))
    df = pd.DataFrame(data)

    if df.shape[1] < 2:
        raise ValueError("ARFF dataset must contain features and one label column.")

    X = (
        df.iloc[:, :-1]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    y = df.iloc[:, -1].to_numpy()

    if y.dtype.kind in {"S", "O"}:
        y = np.asarray(
            [
                v.decode("utf-8", errors="replace")
                if isinstance(v, (bytes, bytearray))
                else str(v)
                for v in y
            ]
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            f"ARFF features contain NaN/Inf after decoding with {used_encoding}."
        )

    return X, y


def _read_csv_robust(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if df.shape[1] < 2:
        return pd.read_csv(path, header=None)

    feat = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    if feat.isna().all(axis=None):
        df = pd.read_csv(path, header=None)

    return df


def load_csv_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = _read_csv_robust(path)

    if df.shape[1] < 2:
        raise ValueError("CSV dataset must contain features and one label column.")

    X = (
        df.iloc[:, :-1]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    y = df.iloc[:, -1].to_numpy()

    if not np.all(np.isfinite(X)):
        raise ValueError("CSV features contain NaN/Inf.")

    return X, y


def load_txt_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    first = ""

    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                first = stripped
                break

    if not first:
        raise ValueError("Empty TXT dataset.")

    if "," in first:
        delimiter = ","
    elif ";" in first:
        delimiter = ";"
    elif "\t" in first:
        delimiter = "\t"
    else:
        delimiter = None

    a = np.loadtxt(path, delimiter=delimiter)

    if a.ndim == 1:
        a = a.reshape(1, -1)

    if a.shape[1] < 2:
        raise ValueError("TXT dataset must contain features and one label column.")

    X = np.asarray(a[:, :-1], dtype=np.float64)
    y = np.asarray(a[:, -1]).ravel()

    if not np.all(np.isfinite(X)):
        raise ValueError("TXT features contain NaN/Inf.")

    return X, y


def load_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    ext = path.suffix.lower()

    if ext == ".mat":
        return load_mat_dataset(path)
    if ext == ".arff":
        return load_arff_dataset(path)
    if ext == ".csv":
        return load_csv_dataset(path)
    if ext == ".txt":
        return load_txt_dataset(path)

    raise ValueError(f"Unsupported extension: {ext}")


def noise_mask(y: Sequence) -> np.ndarray:
    y = np.asarray(y).ravel()
    out = np.zeros(y.size, dtype=bool)

    for i, value in enumerate(y):
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8", errors="replace")

        if isinstance(value, str):
            out[i] = value.strip().lower() in {"noise", "outlier", "-1"}
        else:
            try:
                out[i] = float(value) == -1.0
            except Exception:
                pass

    return out


def canonical_labels(y: Sequence) -> np.ndarray:
    return LabelEncoder().fit_transform(np.asarray(y).ravel())


def clustering_accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    yt = canonical_labels(y_true)
    yp = canonical_labels(y_pred)

    contingency = np.zeros(
        (int(yp.max()) + 1, int(yt.max()) + 1),
        dtype=np.int64,
    )
    np.add.at(contingency, (yp, yt), 1)

    rows, cols = linear_sum_assignment(-contingency)
    return float(contingency[rows, cols].sum() / len(yt))


def evaluate_clustering(
    y_true: Sequence,
    y_pred: Sequence,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    valid = ~noise_mask(y_true)

    if valid.sum() == 0:
        raise ValueError("No non-noise samples remain for evaluation.")

    yt = canonical_labels(y_true[valid])
    yp = canonical_labels(y_pred[valid])

    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "ACC": float(clustering_accuracy(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "valid_samples": int(valid.sum()),
        "removed_noise": int((~valid).sum()),
    }


def common_preprocess(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("Feature matrix X must be 2-D.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix contains NaN/Inf.")

    return MinMaxScaler().fit_transform(X)


def discover_tasks(root: Path) -> List[Tuple[str, Path]]:
    tasks: List[Tuple[str, Path]] = []

    suites: List[Tuple[str, Path]] = []
    if RUN_SYNTHETIC:
        suites.append(("Synthetic1", root / "Synthetic1"))
    if RUN_REAL:
        suites.append(("Real", root / "Real"))

    for suite, folder in suites:
        if not folder.is_dir():
            continue

        for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                tasks.append((suite, path))

    return tasks


# ============================================================================
# MEMORY GUARD
# ============================================================================

class MemoryGuardError(MemoryError):
    pass


def available_memory_bytes() -> Optional[int]:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def estimated_peak_dense_bytes(n: int) -> int:
    """
    Conservative infrastructure-only estimate.

    Dense spectral clustering requires at least the n-by-n affinity and
    additional Laplacian/eigensolver work arrays. The estimate is intentionally
    conservative and does not alter the STSC-FK algorithm.
    """
    item = np.dtype(np.float64).itemsize
    return int(5.0 * n * n * item)


def enforce_memory_guard(n: int) -> Tuple[int, Optional[int]]:
    estimated = estimated_peak_dense_bytes(n)
    available = available_memory_bytes()

    if (
        ENABLE_MEMORY_GUARD
        and available is not None
        and estimated > MEMORY_GUARD_FRACTION * available
    ):
        raise MemoryGuardError(
            "STSC-FK: estimated dense spectral working set "
            f"{estimated / 1024**3:.2f} GiB exceeds "
            f"{MEMORY_GUARD_FRACTION:.0%} of available RAM "
            f"({available / 1024**3:.2f} GiB)."
        )

    return estimated, available


# ============================================================================
# STSC-FK CORE
# ============================================================================

def local_scales(
    X: np.ndarray,
    k_scale: int = LOCAL_SCALE_NEIGHBOR,
) -> np.ndarray:
    """
    sigma_i = Euclidean distance from x_i to its k_scale-th nearest neighbor.

    The original self-tuning spectral clustering experiments use k_scale=7.
    Exact brute-force Euclidean neighbors are used here for one consistent
    computation path.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]

    if n < 2:
        raise ValueError("STSC-FK requires at least two samples.")

    k = min(max(1, int(k_scale)), n - 1)

    # Query k+1 because each sample is its own nearest neighbor at distance 0.
    nn = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        algorithm="brute",
        n_jobs=1,
    )
    nn.fit(X)

    distances, _ = nn.kneighbors(X, return_distance=True)
    sigma = np.asarray(distances[:, k], dtype=np.float64)

    return sigma


def self_tuning_affinity(
    X: np.ndarray,
    sigma: np.ndarray,
    block_rows: int = AFFINITY_BLOCK_ROWS,
) -> np.ndarray:
    """
    Dense Zelnik-Manor--Perona self-tuning affinity:

        W_ij = exp(-||x_i-x_j||^2 / (sigma_i sigma_j)), i != j.

    The matrix is constructed in row blocks to avoid an extra persistent
    n-by-n distance matrix.

    Zero local scales can occur only under duplicated/coincident samples.
    Their limiting affinity is handled without an arbitrary epsilon:
        - zero distance -> affinity 1,
        - positive distance with zero denominator -> affinity 0.
    """
    X = np.asarray(X, dtype=np.float64, order="C")
    sigma = np.asarray(sigma, dtype=np.float64).ravel()

    n = X.shape[0]

    if sigma.size != n:
        raise ValueError("sigma must contain one local scale per sample.")

    W = np.empty((n, n), dtype=np.float64)
    sq_norm = np.einsum("ij,ij->i", X, X)

    block_rows = max(1, int(block_rows))

    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)

        D2 = (
            sq_norm[start:stop, None]
            + sq_norm[None, :]
            - 2.0 * (X[start:stop] @ X.T)
        )
        np.maximum(D2, 0.0, out=D2)

        denom = sigma[start:stop, None] * sigma[None, :]

        block = np.empty_like(D2)

        positive_denom = denom > 0.0
        block[positive_denom] = np.exp(
            -D2[positive_denom] / denom[positive_denom]
        )

        zero_denom = ~positive_denom
        if np.any(zero_denom):
            # Limiting definition for coincident samples / zero local scale.
            block[zero_denom] = (D2[zero_denom] == 0.0).astype(np.float64)

        W[start:stop, :] = block

    # Remove self-loops, matching the spectral affinity convention.
    np.fill_diagonal(W, 0.0)

    # Numerical symmetry restoration only.
    W = 0.5 * (W + W.T)

    return W


def fit_stsc_fk(
    X: np.ndarray,
    K: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Fixed-K adaptation of the original self-tuning affinity.

    The clustering number K is supplied by the benchmark protocol.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]

    if K < 1:
        raise ValueError("K must be positive.")
    if K > n:
        raise ValueError(f"K={K} exceeds n={n}.")

    enforce_memory_guard(n)

    t0 = time.perf_counter()
    sigma = local_scales(X, LOCAL_SCALE_NEIGHBOR)
    scale_runtime = time.perf_counter() - t0

    t0 = time.perf_counter()
    W = self_tuning_affinity(X, sigma, AFFINITY_BLOCK_ROWS)
    affinity_runtime = time.perf_counter() - t0

    t0 = time.perf_counter()

    model = SpectralClustering(
        n_clusters=int(K),
        affinity="precomputed",
        eigen_solver="arpack",
        assign_labels="cluster_qr",
        random_state=VISUALIZATION_SEED,
    )
    pred = model.fit_predict(W)

    spectral_runtime = time.perf_counter() - t0

    diag = {
        "local_scale_neighbor": int(
            min(max(1, LOCAL_SCALE_NEIGHBOR), max(1, n - 1))
        ),
        "sigma_min": float(np.min(sigma)),
        "sigma_median": float(np.median(sigma)),
        "sigma_max": float(np.max(sigma)),
        "zero_sigma_count": int(np.count_nonzero(sigma == 0.0)),
        "affinity_nnz": int(np.count_nonzero(W)),
        "time_local_scale_sec": float(scale_runtime),
        "time_affinity_sec": float(affinity_runtime),
        "time_spectral_sec": float(spectral_runtime),
        "time_total_internal_sec": float(
            scale_runtime + affinity_runtime + spectral_runtime
        ),
        "predicted_K": int(len(np.unique(pred))),
    }

    return np.asarray(pred, dtype=int), diag


# ============================================================================
# VISUALIZATION
# ============================================================================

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


def visualize_save(
    path,
    h,
    color,
    title="",
    point_size=50,
    alpha=0.7,
):
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    h = np.asarray(h, dtype=float)
    labels = np.asarray(color).astype(int)

    if h.ndim != 2 or h.shape[0] != labels.size:
        raise ValueError("h must be a 2-D array and labels must match its rows.")

    dim = h.shape[1]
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

    elif dim >= 3:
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

    else:
        return None

    safe_title = (
        str(title)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )

    pdf_path = output_dir / f"{safe_title}.pdf"
    png_path = output_dir / f"{safe_title}.png"

    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(
        png_path,
        bbox_inches="tight",
        dpi=600,
        transparent=True,
    )
    plt.close(fig)

    return pdf_path, png_path


# ============================================================================
# OUTPUT HELPERS
# ============================================================================

def safe_dataset_name(name: str) -> str:
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def replace_dataset_row(rows: List[dict], row: dict) -> List[dict]:
    suite = str(row.get("suite"))
    dataset = str(row.get("dataset"))

    filtered = [
        old
        for old in rows
        if not (
            str(old.get("suite")) == suite
            and str(old.get("dataset")) == dataset
        )
    ]
    filtered.append(row)
    return filtered


def write_outputs(
    rows: List[dict],
    result_file: Path,
    summary_file: Path,
    failure_file: Path,
) -> None:
    df = pd.DataFrame(rows)

    if df.empty:
        atomic_to_csv(df, result_file)
        return

    df = df.sort_values(["suite", "dataset"]).reset_index(drop=True)
    atomic_to_csv(df, result_file)

    failures = df[df["status"] != "ok"].copy()
    atomic_to_csv(failures, failure_file)

    ok = df[df["status"] == "ok"].copy()

    summary_rows = []

    for suite_name in ("Synthetic1", "Real", "ALL"):
        subset = ok if suite_name == "ALL" else ok[ok["suite"] == suite_name]

        if subset.empty:
            continue

        summary_rows.append(
            {
                "suite": suite_name,
                "datasets": int(len(subset)),
                "mean_ARI": float(subset["ARI"].mean()),
                "mean_ACC": float(subset["ACC"].mean()),
                "mean_NMI": float(subset["NMI"].mean()),
                "mean_fit_runtime_sec": float(
                    subset["fit_runtime_sec"].mean()
                ),
            }
        )

    atomic_to_csv(pd.DataFrame(summary_rows), summary_file)


# ============================================================================
# BENCHMARK
# ============================================================================

def run_benchmark(
    dataset_root: Path,
    result_dir: Path,
    *,
    resume: bool,
    rerun_errors: bool,
    save_visualizations: bool,
) -> None:
    dataset_root = Path(dataset_root)
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    result_file = result_dir / "stsc_fk_results.csv"
    summary_file = result_dir / "stsc_fk_summary.csv"
    failure_file = result_dir / "stsc_fk_failures.csv"
    manifest_file = result_dir / "run_manifest.txt"
    visualization_dir = result_dir / "visualizations_seed0"

    tasks = discover_tasks(dataset_root)

    if not tasks:
        raise RuntimeError(
            f"No supported datasets found under: {dataset_root}"
        )

    if resume and result_file.exists():
        old = pd.read_csv(result_file)
        rows: List[dict] = old.to_dict("records")
    else:
        old = pd.DataFrame()
        rows = []

    done = set()

    if not old.empty:
        for _, row in old.iterrows():
            suite = str(row.get("suite"))
            dataset = str(row.get("dataset"))
            status = str(row.get("status"))

            needs_visualization = False

            if save_visualizations and status == "ok":
                safe_name = safe_dataset_name(dataset)
                pdf = (
                    visualization_dir
                    / f"{safe_name}_STSC-FK_seed{VISUALIZATION_SEED}.pdf"
                )
                png = (
                    visualization_dir
                    / f"{safe_name}_STSC-FK_seed{VISUALIZATION_SEED}.png"
                )
                needs_visualization = not (pdf.exists() and png.exists())

            if status == "ok" and not needs_visualization:
                done.add((suite, dataset))
            elif status != "ok" and not rerun_errors:
                done.add((suite, dataset))

    manifest = [
        "STSC-FK standalone benchmark",
        f"Protocol version: {PROTOCOL_VERSION}",
        f"Timestamp: {pd.Timestamp.now().isoformat()}",
        f"Dataset root: {dataset_root}",
        f"Datasets discovered: {len(tasks)}",
        "Preprocessing: feature-wise MinMax",
        f"Local-scale neighbor: {LOCAL_SCALE_NEIGHBOR}",
        "Affinity: exp(-||xi-xj||^2/(sigma_i sigma_j))",
        "Partition: fixed-K spectral clustering with deterministic cluster_qr",
        "Original automatic model-order selection: disabled for fixed-K fairness",
        f"Visualization seed convention: {VISUALIZATION_SEED}",
        f"Save visualizations: {save_visualizations}",
        f"Affinity block rows: {AFFINITY_BLOCK_ROWS}",
        f"Memory guard: {ENABLE_MEMORY_GUARD}",
        f"Memory guard fraction: {MEMORY_GUARD_FRACTION}",
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
    ]

    manifest_file.write_text(
        "\n".join(manifest) + "\n",
        encoding="utf-8",
    )

    total = len(tasks)

    for idx, (suite, path) in enumerate(tasks, start=1):
        dataset = path.stem
        key = (suite, dataset)

        if key in done:
            print(f"[{idx}/{total}] skip {suite}/{path.name}")
            continue

        print(f"\n[{idx}/{total}] {suite}/{path.name}")

        row = {
            "method": "STSC-FK",
            "suite": suite,
            "dataset": dataset,
            "file": str(path),
            "protocol_version": PROTOCOL_VERSION,
            "preprocessing": "feature-wise MinMax",
            "local_scale_neighbor": LOCAL_SCALE_NEIGHBOR,
        }

        total_start = time.perf_counter()

        try:
            X_raw, y = load_dataset(path)

            if X_raw.shape[0] != len(y):
                raise ValueError(
                    f"X/y mismatch: {X_raw.shape[0]} vs {len(y)}"
                )

            valid = ~noise_mask(y)
            if not np.any(valid):
                raise ValueError("All labels are marked as noise.")

            K = int(len(np.unique(np.asarray(y).ravel()[valid])))

            X = common_preprocess(X_raw)

            row.update(
                {
                    "n_samples": int(X.shape[0]),
                    "n_features": int(X.shape[1]),
                    "K": K,
                }
            )

            estimated, available = enforce_memory_guard(X.shape[0])

            row["estimated_peak_GiB"] = estimated / 1024**3
            row["available_RAM_GiB_at_start"] = (
                np.nan if available is None else available / 1024**3
            )

            fit_start = time.perf_counter()
            pred, diagnostics = fit_stsc_fk(X, K)
            fit_runtime = time.perf_counter() - fit_start

            row.update(evaluate_clustering(y, pred))

            row["fit_runtime_sec"] = float(fit_runtime)
            row["total_runtime_sec"] = float(
                time.perf_counter() - total_start
            )
            row["predicted_K"] = int(len(np.unique(pred)))

            for name, value in diagnostics.items():
                row[f"diag_{name}"] = value

            row["status"] = "ok"
            row["error"] = ""

            if save_visualizations:
                try:
                    safe_name = safe_dataset_name(dataset)
                    paths = visualize_save(
                        visualization_dir,
                        X,
                        pred,
                        title=(
                            f"{safe_name}_STSC-FK_"
                            f"seed{VISUALIZATION_SEED}"
                        ),
                        point_size=VISUALIZATION_POINT_SIZE,
                        alpha=VISUALIZATION_ALPHA,
                    )

                    if paths is not None:
                        row["visualization_pdf"] = str(paths[0])
                        row["visualization_png"] = str(paths[1])

                except Exception as viz_exc:
                    row["visualization_error"] = (
                        f"{type(viz_exc).__name__}: {viz_exc}"
                    )

            print(
                f"  ARI={row['ARI']:.4f} "
                f"ACC={row['ACC']:.4f} "
                f"NMI={row['NMI']:.4f} "
                f"time={fit_runtime:.4f}s"
            )

        except MemoryGuardError as exc:
            row["status"] = "ME"
            row["error"] = str(exc)
            row["total_runtime_sec"] = float(
                time.perf_counter() - total_start
            )
            print(f"  ME: {exc}")

        except MemoryError as exc:
            row["status"] = "ME"
            row["error"] = f"MemoryError: {exc}"
            row["total_runtime_sec"] = float(
                time.perf_counter() - total_start
            )
            print(f"  ME: {exc}")

        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["traceback"] = traceback.format_exc(limit=5)
            row["total_runtime_sec"] = float(
                time.perf_counter() - total_start
            )
            print(f"  ERROR: {row['error']}")

        rows = replace_dataset_row(rows, row)

        write_outputs(
            rows,
            result_file,
            summary_file,
            failure_file,
        )

    print("\nFinished.")
    print(f"Results       : {result_file}")
    print(f"Summary       : {summary_file}")
    print(f"Failures      : {failure_file}")
    if save_visualizations:
        print(f"Visualizations: {visualization_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run STSC-FK on all Synthetic1 and Real datasets."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Root containing Synthetic1/ and Real/.",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help=(
            "Output directory. Default: STSC_FK_Results beside this script."
        ),
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing result CSV and rerun from scratch.",
    )
    parser.add_argument(
        "--keep-errors",
        action="store_true",
        help="When resuming, do not rerun previous error/ME entries.",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable PDF/PNG visualization export.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    result_dir = (
        args.result_dir
        if args.result_dir is not None
        else HERE / "STSC_FK_Results"
    )

    run_benchmark(
        dataset_root=args.data_root,
        result_dir=result_dir,
        resume=not args.fresh,
        rerun_errors=not args.keep_errors,
        save_visualizations=not args.no_viz,
    )


if __name__ == "__main__":
    main()
