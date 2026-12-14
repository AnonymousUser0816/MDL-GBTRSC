"""
FastSC (NeurIPS 2023): standalone benchmark runner
===================================================

Paper
-----
Peter Macgregor, "Fast and Simple Spectral Clustering in Theory and Practice",
NeurIPS 2023.

Official implementation
-----------------------
https://github.com/pmacg/fast-spectral-clustering

Experimental protocol used here
-------------------------------
- Common feature-wise Min-Max preprocessing.
- Fixed K is supplied by the benchmark labels.
- 10-NN unweighted symmetric graph.
- t_const = 15.
- Randomized quantitative evaluation:
      seeds = 0, 1, ..., 19
  Report mean ± population std (ddof=0) across the 20 runs.
- Visualization:
      reuse the exact seed=0 quantitative prediction.
- The deterministic 10-NN graph/operator is computed once per dataset and
  reused across seeds; the random FastSC stage is independently run for
  seeds 0,...,19. Full-run runtime records include graph construction.
- Checkpoints are written once per dataset using atomic file replacement.
- No dense-memory guard or code from other baselines is included.

Default dataset root
--------------------
datasets
with subfolders:
    Synthetic1
    Real

Default output
--------------
FastSC_Python_Results/
    fastsc_trials.csv
    fastsc_dataset_mean_std.csv
    fastsc_summary.csv
    fastsc_failures.csv
    visualizations_seed0/
    run_manifest.txt

Useful command-line examples
----------------------------
python FastSC_NeurIPS2023_all_datasets_v5_final.py

python FastSC_NeurIPS2023_all_datasets_v5_final.py \
    --data-root "datasets" \
    --result-dir "results/fastsc" \
    --fresh

Dependencies
------------
pip install numpy pandas scipy scikit-learn matplotlib
"""

from __future__ import annotations

import argparse
import io
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.io.arff import loadarff
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, diags, eye as sparse_eye

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[4] / "datasets"
DEFAULT_RESULT_DIR = None

RUN_SYNTHETIC = True
RUN_REAL = True

FASTSC_NEIGHBORS = 10
FASTSC_T_CONST = 15
FASTSC_SEEDS = tuple(range(20))  # 0, 1, ..., 19

VISUALIZATION_SEED = 0
SAVE_VISUALIZATIONS = True
VISUALIZATION_POINT_SIZE = 50
VISUALIZATION_ALPHA = 0.7

SUPPORTED_EXTENSIONS = (".mat", ".arff", ".csv", ".txt")

PROTOCOL_VERSION = "FastSC-v6-final-seed0-19"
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
        mats = [
            np.asarray(data[k])
            for k in keys
            if np.asarray(data[k]).ndim == 2
            and min(np.asarray(data[k]).shape) > 1
        ]
        if not mats:
            raise ValueError("No valid 2-D feature matrix found in MAT file.")
        X = max(mats, key=lambda a: a.size)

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
    Robust Windows-safe ARFF reader.

    Some benchmark ARFF files contain header bytes that fail under a Windows
    locale decoder such as GBK. The same dataset-independent decoding order is
    used for every ARFF file:
        UTF-8 with BOM -> UTF-8 -> Latin-1.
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

    raise ValueError(f"Unsupported dataset extension: {ext}")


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
# FASTSC CORE
# ============================================================================

def build_fastsc_graph(X: np.ndarray) -> csr_matrix:
    """
    Build the unweighted symmetric 10-NN graph used in the FastSC real-data
    experiments.
    """
    n = X.shape[0]

    if n < 2:
        raise ValueError("FastSC requires at least two samples.")

    n_neighbors = min(FASTSC_NEIGHBORS, n - 1)

    graph = kneighbors_graph(
        X,
        n_neighbors=n_neighbors,
        mode="connectivity",
        include_self=False,
    ).tocsr()

    graph = graph.maximum(graph.T).tocsr()

    if graph.nnz > 0:
        graph.data[:] = 1.0

    return graph


def normalized_signless_laplacian(A: csr_matrix) -> csr_matrix:
    """
    Q_norm = D^{-1/2} (D + A) D^{-1/2}
           = I + D^{-1/2} A D^{-1/2}.
    """
    A = A.tocsr().astype(np.float64)

    degree = np.asarray(A.sum(axis=1)).ravel()

    if np.any(degree <= 0):
        raise RuntimeError("FastSC graph contains isolated vertices.")

    inv_sqrt_degree = 1.0 / np.sqrt(degree)
    D_inv_sqrt = diags(inv_sqrt_degree, offsets=0, format="csr")

    return (
        sparse_eye(A.shape[0], format="csr")
        + D_inv_sqrt @ A @ D_inv_sqrt
    )


def prepare_fastsc_operator(
    X: np.ndarray,
) -> Tuple[csr_matrix, csr_matrix, float]:
    """
    Build FastSC's deterministic graph/operator once for one dataset.

    This stage is independent of the random seed:
        X -> symmetric unweighted 10-NN graph A
          -> normalized signless Laplacian M.

    Reusing M across seeds changes neither the algorithm nor any clustering
    result; it only avoids recomputing the identical deterministic graph 20
    times during repeated stochastic evaluation.
    """
    start = time.perf_counter()
    A = build_fastsc_graph(X)
    M = normalized_signless_laplacian(A)
    runtime = time.perf_counter() - start
    return A, M, runtime


def fit_fastsc_from_operator(
    M: csr_matrix,
    *,
    n: int,
    K: int,
    seed: int,
    graph_nnz: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Run only the seed-dependent FastSC stage from a precomputed operator.
    """
    if K < 1:
        raise ValueError("K must be positive.")
    if K > n:
        raise ValueError(f"K={K} exceeds n={n}.")

    if K > 1:
        embedding_dim = max(2, int(math.ceil(math.log2(K))))
    else:
        embedding_dim = 2

    ratio = max(float(n) / float(K), 1.0)
    power_iterations = FASTSC_T_CONST * int(
        math.ceil(math.log2(ratio))
    )

    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(n, embedding_dim))

    for _ in range(power_iterations):
        Y = M @ Y

    U, _, _ = np.linalg.svd(
        np.asarray(Y),
        full_matrices=False,
    )

    kmeans = KMeans(
        n_clusters=K,
        n_init="auto",
        random_state=seed,
    )
    labels = kmeans.fit_predict(U)

    diagnostics = {
        "neighbors": int(min(FASTSC_NEIGHBORS, max(1, n - 1))),
        "embedding_dim": int(embedding_dim),
        "power_iterations": int(power_iterations),
        "t_const": int(FASTSC_T_CONST),
        "seed": int(seed),
        "predicted_K": int(len(np.unique(labels))),
        "graph_nnz": int(graph_nnz),
    }

    return np.asarray(labels, dtype=int), diagnostics


def fit_fastsc_trial(
    X: np.ndarray,
    K: int,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Convenience wrapper for one complete FastSC run.

    The full benchmark uses prepare_fastsc_operator once per dataset and then
    fit_fastsc_from_operator for seeds 0,...,19. Calling this function directly
    remains equivalent to an ordinary independent FastSC run.
    """
    X = np.asarray(X, dtype=np.float64)
    A, M, _ = prepare_fastsc_operator(X)

    return fit_fastsc_from_operator(
        M,
        n=X.shape[0],
        K=K,
        seed=seed,
        graph_nnz=A.nnz,
    )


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
# CHECKPOINTING / SUMMARIES
# ============================================================================

def safe_dataset_name(name: str) -> str:
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def replace_run_row(rows: List[dict], row: dict) -> List[dict]:
    suite = str(row.get("suite"))
    dataset = str(row.get("dataset"))
    seed = int(row.get("seed", -1))

    filtered = [
        r
        for r in rows
        if not (
            str(r.get("suite")) == suite
            and str(r.get("dataset")) == dataset
            and int(r.get("seed", -1)) == seed
        )
    ]
    filtered.append(row)
    return filtered


def atomic_to_csv(
    df: pd.DataFrame,
    path: Path,
) -> None:
    """
    Atomically replace one CSV checkpoint.

    The complete CSV is first written to a temporary file in the same
    directory and then swapped into place with os.replace(). If execution is
    interrupted during writing, the previous valid checkpoint remains intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_outputs(
    rows: List[dict],
    result_file: Path,
    dataset_file: Path,
    summary_file: Path,
    failure_file: Path,
) -> None:
    df = pd.DataFrame(rows)

    if df.empty:
        atomic_to_csv(df, result_file)
        return

    sort_cols = [
        col
        for col in ("suite", "dataset", "seed")
        if col in df.columns
    ]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    atomic_to_csv(df, result_file)

    if "status" not in df.columns:
        return

    failures = df[df["status"] != "ok"].copy()
    atomic_to_csv(failures, failure_file)

    ok = df[df["status"] == "ok"].copy()

    if ok.empty:
        atomic_to_csv(pd.DataFrame(), dataset_file)
        atomic_to_csv(pd.DataFrame(), summary_file)
        return

    per_dataset = (
        ok.groupby(["suite", "dataset"], as_index=False)
        .agg(
            trials=("seed", "count"),
            mean_ARI=("ARI", "mean"),
            mean_ACC=("ACC", "mean"),
            mean_NMI=("NMI", "mean"),
            mean_runtime_sec=("fit_runtime_sec", "mean"),
        )
    )

    for metric, source_col in (
        ("ARI", "ARI"),
        ("ACC", "ACC"),
        ("NMI", "NMI"),
        ("runtime_sec", "fit_runtime_sec"),
    ):
        std_df = (
            ok.groupby(["suite", "dataset"])[source_col]
            .std(ddof=0)
            .reset_index(name=f"std_{metric}")
        )
        per_dataset = per_dataset.merge(
            std_df,
            on=["suite", "dataset"],
            how="left",
        )

    per_dataset["complete_20_runs"] = (
        per_dataset["trials"] == len(FASTSC_SEEDS)
    )

    atomic_to_csv(per_dataset, dataset_file)

    summary_rows = []

    for suite_name in ("Synthetic1", "Real", "ALL"):
        if suite_name == "ALL":
            subset = per_dataset
        else:
            subset = per_dataset[per_dataset["suite"] == suite_name]

        if subset.empty:
            continue

        summary_rows.append(
            {
                "suite": suite_name,
                "datasets": int(len(subset)),
                "datasets_complete_20_runs": int(
                    subset["complete_20_runs"].sum()
                ),
                "mean_ARI": float(subset["mean_ARI"].mean()),
                "mean_ACC": float(subset["mean_ACC"].mean()),
                "mean_NMI": float(subset["mean_NMI"].mean()),
                "mean_runtime_sec": float(
                    subset["mean_runtime_sec"].mean()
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

    result_file = result_dir / "fastsc_trials.csv"
    dataset_file = result_dir / "fastsc_dataset_mean_std.csv"
    summary_file = result_dir / "fastsc_summary.csv"
    failure_file = result_dir / "fastsc_failures.csv"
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
            seed_value = row.get("seed")
            seed = int(seed_value) if pd.notna(seed_value) else -1
            status = str(row.get("status"))

            if seed not in FASTSC_SEEDS:
                continue

            needs_visualization = False

            if (
                save_visualizations
                and seed == VISUALIZATION_SEED
                and status == "ok"
            ):
                safe_name = safe_dataset_name(dataset)
                pdf = (
                    visualization_dir
                    / f"{safe_name}_FastSC_seed{VISUALIZATION_SEED}.pdf"
                )
                png = (
                    visualization_dir
                    / f"{safe_name}_FastSC_seed{VISUALIZATION_SEED}.png"
                )
                needs_visualization = not (pdf.exists() and png.exists())

            if status == "ok" and not needs_visualization:
                done.add((suite, dataset, seed))
            elif status != "ok" and not rerun_errors:
                done.add((suite, dataset, seed))

    manifest = [
        "FastSC standalone pure-Python benchmark",
        f"Protocol version: {PROTOCOL_VERSION}",
        f"Timestamp: {pd.Timestamp.now().isoformat()}",
        f"Dataset root: {dataset_root}",
        f"Datasets discovered: {len(tasks)}",
        "Preprocessing: feature-wise MinMax",
        f"10-NN neighbors: {FASTSC_NEIGHBORS}",
        f"t_const: {FASTSC_T_CONST}",
        f"trials: {len(FASTSC_SEEDS)}",
        f"Evaluation seeds: {list(FASTSC_SEEDS)}",
        (
            f"Visualization seed: {VISUALIZATION_SEED} "
            "(reused from evaluation)"
        ),
        f"Save visualizations: {save_visualizations}",
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
    ]
    manifest_file.write_text("\n".join(manifest) + "\n", encoding="utf-8")

    total = len(tasks)

    for dataset_index, (suite, path) in enumerate(tasks, start=1):
        dataset = path.stem

        print(f"\n[{dataset_index}/{total}] {suite}/{path.name}")

        try:
            X_raw, y = load_dataset(path)

            if X_raw.shape[0] != len(y):
                raise ValueError(
                    f"X/y mismatch: {X_raw.shape[0]} vs {len(y)}"
                )

            valid = ~noise_mask(y)
            if not np.any(valid):
                raise ValueError("All labels are marked as noise.")

            K = int(
                len(np.unique(np.asarray(y).ravel()[valid]))
            )

            X = common_preprocess(X_raw)

            # The 10-NN graph and normalized signless Laplacian are
            # deterministic and seed-independent, so construct them once.
            A_fastsc, M_fastsc, graph_runtime_sec = (
                prepare_fastsc_operator(X)
            )

            base_row = {
                "method": "FastSC",
                "suite": suite,
                "dataset": dataset,
                "file": str(path),
                "n_samples": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "K": K,
                "preprocessing": "feature-wise MinMax",
                "protocol_version": PROTOCOL_VERSION,
            }

        except Exception as exc:
            print(f"  DATA ERROR: {type(exc).__name__}: {exc}")

            for seed in FASTSC_SEEDS:
                key = (suite, dataset, seed)

                if key in done:
                    continue

                error_row = {
                    "method": "FastSC",
                    "suite": suite,
                    "dataset": dataset,
                    "file": str(path),
                    "variant": f"trial={seed}",
                    "seed": seed,
                    "protocol_version": PROTOCOL_VERSION,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }

                rows = replace_run_row(rows, error_row)

            write_outputs(
                rows,
                result_file,
                dataset_file,
                summary_file,
                failure_file,
            )
            continue

        for seed in FASTSC_SEEDS:
            key = (suite, dataset, seed)

            if key in done:
                print(f"  skip trial={seed}")
                continue

            row = dict(base_row)
            row["variant"] = f"trial={seed}"
            row["seed"] = seed

            try:
                seed_start = time.perf_counter()

                pred, diagnostics = fit_fastsc_from_operator(
                    M_fastsc,
                    n=X.shape[0],
                    K=K,
                    seed=seed,
                    graph_nnz=A_fastsc.nnz,
                )

                seed_runtime = time.perf_counter() - seed_start

                row.update(evaluate_clustering(y, pred))
                row["graph_runtime_sec"] = graph_runtime_sec
                row["seed_runtime_sec"] = seed_runtime

                # A complete independent FastSC run consists of the
                # deterministic graph stage plus one seed-dependent stage.
                # We reuse the graph computationally across the 20 trials,
                # but report the full-run runtime estimate for every seed.
                row["fit_runtime_sec"] = (
                    graph_runtime_sec + seed_runtime
                )
                runtime = row["fit_runtime_sec"]
                row["predicted_K"] = int(len(np.unique(pred)))

                for key_name, value in diagnostics.items():
                    row[f"diag_{key_name}"] = value

                row["status"] = "ok"
                row["error"] = ""

                if (
                    save_visualizations
                    and seed == VISUALIZATION_SEED
                ):
                    try:
                        safe_name = safe_dataset_name(dataset)
                        paths = visualize_save(
                            visualization_dir,
                            X,
                            pred,
                            title=(
                                f"{safe_name}_FastSC_"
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
                    f"  seed={seed:02d} "
                    f"ARI={row['ARI']:.4f} "
                    f"ACC={row['ACC']:.4f} "
                    f"NMI={row['NMI']:.4f} "
                    f"time={runtime:.4f}s"
                )

            except Exception as exc:
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=5)

                print(f"  seed={seed:02d} ERROR: {row['error']}")

            rows = replace_run_row(rows, row)

        # Dataset-level checkpoint: write once after all 20 seeds. This avoids
        # rewriting a growing CSV 20 times per dataset while preserving
        # interruption-safe progress at dataset granularity.
        write_outputs(
            rows,
            result_file,
            dataset_file,
            summary_file,
            failure_file,
        )

    print("\nFinished.")
    print(f"Trials          : {result_file}")
    print(f"Dataset mean±std: {dataset_file}")
    print(f"Summary         : {summary_file}")
    print(f"Failures        : {failure_file}")

    if save_visualizations:
        print(f"Visualizations  : {visualization_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FastSC on all Real and Synthetic1 datasets."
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
            "Output directory. Default: FastSC_Python_Results "
            "beside this script."
        ),
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing fastsc_trials.csv and rerun from scratch.",
    )
    parser.add_argument(
        "--keep-errors",
        action="store_true",
        help="When resuming, do not rerun previously failed trials.",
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
        else HERE / "FastSC_Python_Results"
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
