# -*- coding: utf-8 -*-
"""Generate seed-0 clustering visualizations on the 20 synthetic datasets.

This script is designed for the MDL-GBTRSC reviewer-complete experiment tree.
It calls the supplied baseline implementations in

    code/src/main/baselines

and the deterministic MDL-GBTRSC implementation located in the parent project
folder. Only the Synthetic1 benchmark suite is processed.

Output
------
<project_root>/seed0_synthetic_visualizations/
    MDL-GBTRSC/<dataset>-Ours.pdf, <dataset>-Ours.png
    STSC-FK/<dataset>-STSC-FK.pdf, <dataset>-STSC-FK.png
    N-DSC/<dataset>-N-DSC.pdf, <dataset>-N-DSC.png
    FastSC/<dataset>-FastSC.pdf, <dataset>-FastSC.png
    SC-kNN/<dataset>-SC-kNN.pdf, <dataset>-SC-kNN.png
    SC-RBF/<dataset>-SC-RBF.pdf, <dataset>-SC-RBF.png
    GBCT/<dataset>-GBCT.pdf, <dataset>-GBCT.png
    MDMSC/<dataset>-MDMSC.pdf, <dataset>-MDMSC.png
    GBSC/<dataset>-GBSC.pdf, <dataset>-GBSC.png
    GMM-SC/<dataset>-GMM-SC.pdf, <dataset>-GMM-SC.png
    seed0_synthetic_visualization_log.csv

The plotting format follows the user-specified visualization function:
2-D data are drawn directly; data with >=3 features are drawn using the first
three coordinates; axes/ticks are hidden; PDF and transparent PNG files are
saved.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff, loadmat
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# =============================================================================
# USER CONFIGURATION
# =============================================================================

BASELINE_DIR = Path(__file__).resolve().parent / "baselines"

# This is the dataset root used by the reviewer-complete benchmark scripts.
# Change only if your Synthetic1 folder is stored elsewhere.
DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets"
SYNTHETIC_FOLDER = "Synthetic1"

# Usually leave as None. The script searches the project root automatically.
# Example override:

MDL_FILE_OVERRIDE: Optional[Path] = None

SEED = 0
POINT_SIZE = 50
POINT_ALPHA = 0.7
SKIP_EXISTING = False

# The images are stored directly by method, in manuscript dataset order.
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results" / "visualization"

# Keep False to reproduce the supplied visualization convention: predicted
# integer labels map directly to COLOR_LIST_50. Setting True changes only the
# display colors (not the partition) by matching predicted clusters to GT.
ALIGN_DISPLAY_COLORS_TO_GROUND_TRUTH = False


# ============================================================================
# BENCHMARK PROTOCOL
# =============================================================================

SYNTHETIC_ORDER = [
    "zelnik6",
    "zelnik1",
    "blobs",
    "zelnik2",
    "3-spiral",
    "db2",
    "jain",
    "zelnik4",
    "target",
    "aggregation",
    "chainlink",
    "fourty",
    "wingnut",
    "N",
    "A",
    "complex8",
    "diamond9",
    "cure-t2-4k",
    "banana",
    "cluto-t8-8k",
]

METHOD_ORDER = [
    "MDL-GBTRSC",
    "STSC-FK",
    "N-DSC",
    "FastSC",
    "SC-kNN",
    "SC-RBF",
    "GBCT",
    "MDMSC",
    "GBSC",
    "GMM-SC",
]

# Canonical manuscript filename suffixes.
# Examples:
#   zelnik6-Ours.pdf
#   zelnik6-STSC-FK.pdf
#   banana-GMM-SC.pdf
METHOD_FILENAME_SUFFIX = {
    "MDL-GBTRSC": "Ours",
    "STSC-FK": "STSC-FK",
    "N-DSC": "N-DSC",
    "FastSC": "FastSC",
    "SC-kNN": "SC-kNN",
    "SC-RBF": "SC-RBF",
    "GBCT": "GBCT",
    "MDMSC": "MDMSC",
    "GBSC": "GBSC",
    "GMM-SC": "GMM-SC",
}

# Reviewer-complete protocol settings.
NDSC_LAMBDA = 1.0
SC_KNN_NEIGHBORS = 10
SC_RBF_GAMMA = 1.0
MDMSC_K = 4
MDMSC_LAMBDA_RATIO = 1.5
MDMSC_BELTA = 16
GBSC_DETA = 0.1
GMM_M = 250
GMM_TAU = 0.8
GMM_S = 15


# =============================================================================
# VISUALIZATION STYLE
# =============================================================================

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


def canonicalize_labels(labels: Sequence) -> np.ndarray:
    """Map arbitrary cluster IDs to deterministic consecutive integers."""
    labels = np.asarray(labels).ravel()
    _, inv = np.unique(labels, return_inverse=True)
    return np.asarray(inv, dtype=int)


def align_labels_for_display(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Hungarian color alignment for visualization only.

    This function never changes the clustering partition; it only permutes
    predicted cluster IDs so corresponding clusters use comparable colors.
    """
    yt = canonicalize_labels(y_true)
    yp = canonicalize_labels(y_pred)

    kp = int(yp.max()) + 1 if yp.size else 0
    kt = int(yt.max()) + 1 if yt.size else 0
    if kp == 0 or kt == 0:
        return yp

    contingency = np.zeros((kp, kt), dtype=np.int64)
    np.add.at(contingency, (yp, yt), 1)
    rows, cols = linear_sum_assignment(-contingency)

    mapping: Dict[int, int] = {int(r): int(c) for r, c in zip(rows, cols)}
    next_label = kt
    for lab in range(kp):
        if lab not in mapping:
            mapping[lab] = next_label
            next_label += 1

    return np.asarray([mapping[int(v)] for v in yp], dtype=int)


def visualize_save(
    path: Path,
    h: np.ndarray,
    color: Sequence,
    title: str = "",
    point_size: int = POINT_SIZE,
    alpha: float = POINT_ALPHA,
) -> Tuple[Path, Path]:
    """Save one clustering visualization in the requested plotting format."""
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
        raise ValueError("Visualization requires at least two features.")

    safe_title = (
        str(title)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )

    pdf_path = output_dir / f"{safe_title}.pdf"
    png_path = output_dir / f"{safe_title}.png"

    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(png_path, bbox_inches="tight", dpi=600, transparent=True)
    plt.close(fig)

    return pdf_path, png_path


# =============================================================================
# DATA LOADING
# =============================================================================


def _decode(v):
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="ignore")
    return v


def load_arff_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data, _ = arff.loadarff(file_path)
    df = pd.DataFrame(data)
    if df.shape[1] < 3:
        raise ValueError("ARFF dataset must contain >=2 features and one label column.")

    X_df = df.iloc[:, :-1].copy()
    y = np.asarray([_decode(v) for v in df.iloc[:, -1].to_numpy()], dtype=object)

    for col in X_df.columns:
        decoded = X_df[col].map(_decode)
        try:
            X_df[col] = pd.to_numeric(decoded)
        except Exception:
            X_df[col] = pd.Categorical(decoded).codes.astype(float)

    X = X_df.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError("ARFF features contain NaN/Inf.")
    return X, y


def _pick_mat_array(mat: dict, names: Sequence[str]) -> Optional[np.ndarray]:
    lower = {str(k).lower(): k for k in mat.keys() if not str(k).startswith("__")}
    for name in names:
        key = lower.get(name.lower())
        if key is not None:
            return np.asarray(mat[key])
    return None


def load_mat_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    mat = loadmat(file_path)
    X = _pick_mat_array(mat, ["X", "fea", "data", "features"])
    y = _pick_mat_array(mat, ["Y", "y", "gt", "label", "labels", "truth"])
    if X is None or y is None:
        keys = [k for k in mat.keys() if not k.startswith("__")]
        raise ValueError(f"Cannot identify feature/label arrays in MAT file; keys={keys}")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("Invalid MAT feature/label shapes.")
    return X, y


def load_csv_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a synthetic CSV dataset.

    The last column is treated as the class label. Both headerless CSV files
    and CSV files with one textual header row are supported.

    This is required for datasets such as banana.csv, whose first row is

        x,y,class

    while the remaining rows are numerical observations.
    """
    df = pd.read_csv(file_path, header=None)

    if df.shape[1] < 3:
        raise ValueError(
            "CSV dataset must contain >=2 features and one label column."
        )

    # Convert only the feature block first. With a headered CSV, the textual
    # first row becomes NaN under numeric coercion, while the remaining rows
    # stay numeric.
    feature_df = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")

    if feature_df.iloc[0].isna().any():
        remaining = feature_df.iloc[1:]

        # Treat the first row as a header only when every later feature value
        # is numeric. This avoids silently discarding a genuinely malformed
        # first observation.
        if remaining.notna().all().all():
            df = df.iloc[1:].reset_index(drop=True)
            feature_df = remaining.reset_index(drop=True)
        else:
            raise ValueError(
                f"CSV feature columns contain non-numeric values: {file_path}"
            )
    elif feature_df.isna().any().any():
        raise ValueError(
            f"CSV feature columns contain NaN or non-numeric values: {file_path}"
        )

    X = feature_df.to_numpy(dtype=np.float64)
    y = np.asarray([_decode(v) for v in df.iloc[:, -1].to_numpy()], dtype=object)

    if X.shape[0] != y.size:
        raise ValueError(
            f"Feature/label length mismatch in {file_path}: "
            f"{X.shape[0]} vs {y.size}"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(f"CSV features contain NaN/Inf: {file_path}")

    return X, y


def load_txt_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    errors = []
    for delimiter in (None, ",", "\t", " "):
        try:
            arr = np.genfromtxt(file_path, delimiter=delimiter, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim == 2 and arr.shape[1] >= 3 and np.all(np.isfinite(arr)):
                return arr[:, :-1], arr[:, -1]
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError("Unable to parse TXT dataset: " + " | ".join(errors[-2:]))


def load_dataset(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    suffix = file_path.suffix.lower()
    if suffix == ".arff":
        return load_arff_dataset(file_path)
    if suffix == ".mat":
        return load_mat_dataset(file_path)
    if suffix == ".csv":
        return load_csv_dataset(file_path)
    if suffix == ".txt":
        return load_txt_dataset(file_path)
    raise ValueError(f"Unsupported dataset format: {suffix}")


def _noise_mask(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).ravel()
    mask = np.zeros(y.size, dtype=bool)
    for i, value in enumerate(y):
        value = _decode(value)
        if isinstance(value, str) and value.strip().lower() in {"noise", "outlier", "-1"}:
            mask[i] = True
            continue
        try:
            mask[i] = float(value) == -1.0
        except Exception:
            pass
    return mask


def encoded_ground_truth(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).ravel()
    noise = _noise_mask(y)
    valid = ~noise
    if not np.any(valid):
        raise ValueError("No valid ground-truth samples remain.")
    enc = LabelEncoder()
    y_encoded = np.full(y.size, -1, dtype=int)
    y_encoded[valid] = enc.fit_transform(np.asarray([_decode(v) for v in y[valid]], dtype=object))
    return y_encoded, valid


def discover_synthetic_tasks() -> List[Path]:
    synthetic_dir = DATASET_ROOT / SYNTHETIC_FOLDER
    if not synthetic_dir.is_dir():
        raise FileNotFoundError(
            f"Synthetic dataset folder not found: {synthetic_dir}\n"
            "Edit DATASET_ROOT at the top of this script if needed."
        )

    supported = {".arff", ".mat", ".csv", ".txt"}
    files = [p for p in synthetic_dir.iterdir() if p.is_file() and p.suffix.lower() in supported]
    by_stem = {p.stem.lower(): p for p in files}

    tasks: List[Path] = []
    missing: List[str] = []
    for name in SYNTHETIC_ORDER:
        p = by_stem.get(name.lower())
        if p is None:
            missing.append(name)
        else:
            tasks.append(p)

    if missing:
        print("[WARNING] Missing synthetic datasets: " + ", ".join(missing))
    if not tasks:
        raise RuntimeError(f"No manuscript synthetic datasets found in {synthetic_dir}")
    return tasks


# =============================================================================
# MODULE LOADING
# =============================================================================


def load_module(module_name: str, file_path: Path):
    file_path = Path(file_path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    # Important for dataclasses and modules that inspect sys.modules.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_mdl_file() -> Path:
    if MDL_FILE_OVERRIDE is not None:
        p = Path(MDL_FILE_OVERRIDE)
        if not p.is_file():
            raise FileNotFoundError(f"MDL_FILE_OVERRIDE does not exist: {p}")
        return p.resolve()

    project_root = BASELINE_DIR.parent
    preferred = [
        project_root / "mdl_gbtrsc.py",
        project_root / "mdl_gbtrsc(1).py",
        project_root / "MDL_GBTRSC_R5_deterministic.py",
    ]
    for p in preferred:
        if p.is_file():
            return p.resolve()

    matches = sorted(project_root.glob("*mdl*gbtrsc*deterministic*.py"))
    if not matches:
        matches = sorted(project_root.glob("*MDL*GBTRSC*deterministic*.py"))
    if not matches:
        raise FileNotFoundError(
            "Cannot locate the deterministic MDL-GBTRSC Python file under:\n"
            f"  {project_root}\n"
            "Set MDL_FILE_OVERRIDE at the top of this script."
        )
    return matches[0].resolve()


def require_baseline_file(name: str) -> Path:
    p = BASELINE_DIR / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing baseline file: {p}")
    return p


# =============================================================================
# METHOD WRAPPERS
# =============================================================================

Runner = Callable[[np.ndarray, int, int], np.ndarray]


def build_method_registry() -> Dict[str, Runner]:
    if not BASELINE_DIR.is_dir():
        raise FileNotFoundError(
            f"Baseline directory not found: {BASELINE_DIR}\n"
            "Edit BASELINE_DIR at the top of this script if needed."
        )

    # Make ordinary/relative imports in the supplied baseline sources work.
    for p in (BASELINE_DIR, BASELINE_DIR.parent):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    mdl_file = find_mdl_file()
    print(f"MDL-GBTRSC source: {mdl_file}")

    mdl = load_module("viz_mdl_gbtrsc", mdl_file)
    stsc = load_module(
        "viz_stsc_fk",
        require_baseline_file("stsc_fk.py"),
    )
    ndsc = load_module(
        "viz_ndsc",
        require_baseline_file("ndsc.py"),
    )
    fastsc = load_module(
        "viz_fastsc",
        require_baseline_file("fastsc.py"),
    )
    sc_knn = load_module(
        "viz_sc_knn",
        require_baseline_file("sc_knn.py"),
    )
    sc_rbf = load_module(
        "viz_sc_rbf",
        require_baseline_file("sc_rbf.py"),
    )
    gbct = load_module(
        "viz_gbct",
        require_baseline_file("gbct.py"),
    )
    mdmsc = load_module(
        "viz_mdmsc",
        require_baseline_file("mdmsc.py"),
    )
    gbsc = load_module(
        "viz_gbsc",
        require_baseline_file("gbsc.py"),
    )
    gmm_sc = load_module(
        "viz_gmm_sc",
        require_baseline_file("gmm_sc.py"),
    )

    def run_mdl(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        del seed
        # X is already Min-Max scaled by the common protocol below.
        model = mdl.MDLGranularBallTreeRegularizedSpectralClustering(
            n_clusters=int(K),
            scale_data=False,
        )
        return np.asarray(model.fit_predict(X), dtype=int)

    def run_stsc(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        del seed
        pred, _ = stsc.fit_stsc_fk(X, int(K))
        return np.asarray(pred, dtype=int)

    def run_ndsc(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        del seed
        pred, _ = ndsc.fit_ndsc(X, int(K), lam=float(NDSC_LAMBDA))
        return np.asarray(pred, dtype=int)

    def run_fastsc(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        pred, _ = fastsc.fit_fastsc_trial(X, int(K), int(seed))
        return np.asarray(pred, dtype=int)

    def run_sc_knn(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        pred, _ = sc_knn.run_sc_knn(
            X,
            int(K),
            n_neighbors=int(SC_KNN_NEIGHBORS),
            random_state=int(seed),
        )
        return np.asarray(pred, dtype=int)

    def run_sc_rbf(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        pred = sc_rbf.run_sc_rbf(
            X,
            int(K),
            gamma=float(SC_RBF_GAMMA),
            random_state=int(seed),
        )
        return np.asarray(pred, dtype=int)

    def run_gbct(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        pred, _ = gbct.run_gbct(
            X,
            int(K),
            random_state=int(seed),
            suppress_source_output=True,
        )
        return np.asarray(pred, dtype=int)

    def run_mdmsc(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        dist = squareform(pdist(np.asarray(X, dtype=np.float64)))
        pred = mdmsc.MDMSC(
            np.asarray(X, dtype=np.float64),
            None,
            int(K),
            int(MDMSC_K),
            dist,
            float(MDMSC_LAMBDA_RATIO),
            int(MDMSC_BELTA),
            random_state=int(seed),
        )
        return np.asarray(pred, dtype=int)

    def run_gbsc(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        pred, _ = gbsc.run_gbsc(
            X,
            int(K),
            deta=float(GBSC_DETA),
            random_state=int(seed),
        )
        return np.asarray(pred, dtype=int)

    def run_gmm_sc(X: np.ndarray, K: int, seed: int) -> np.ndarray:
        pred, _ = gmm_sc.run_gmm_sc(
            X,
            int(K),
            M=int(GMM_M),
            tau=float(GMM_TAU),
            s=int(GMM_S),
            random_state=int(seed),
        )
        return np.asarray(pred, dtype=int)

    registry: Dict[str, Runner] = {
        "MDL-GBTRSC": run_mdl,
        "STSC-FK": run_stsc,
        "N-DSC": run_ndsc,
        "FastSC": run_fastsc,
        "SC-kNN": run_sc_knn,
        "SC-RBF": run_sc_rbf,
        "GBCT": run_gbct,
        "MDMSC": run_mdmsc,
        "GBSC": run_gbsc,
        "GMM-SC": run_gmm_sc,
    }
    return {name: registry[name] for name in METHOD_ORDER}


def canonical_figure_stem(dataset: str, method_name: str) -> str:
    """Return the manuscript-facing figure stem for one dataset/method pair."""
    if method_name not in METHOD_FILENAME_SUFFIX:
        raise KeyError(f"Unknown method for filename generation: {method_name}")

    suffix = METHOD_FILENAME_SUFFIX[method_name]
    return f"{dataset}-{suffix}"


# =============================================================================
# METRICS / LOGGING
# =============================================================================


def evaluate_seed0(y_true_encoded: np.ndarray, valid_mask: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    pred = canonicalize_labels(pred)
    yt = y_true_encoded[valid_mask]
    yp = pred[valid_mask]
    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
    }


def save_log(rows: List[dict]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "seed0_synthetic_visualization_log.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    print("=" * 88)
    print("MDL-GBTRSC + baselines | Synthetic1 | seed=0 clustering visualization")
    print(f"Baseline directory : {BASELINE_DIR}")
    print(f"Dataset root       : {DATASET_ROOT}")
    print(f"Output directory   : {OUTPUT_DIR}")
    print("Filename convention: <dataset>-<method>.pdf/png; MDL-GBTRSC uses '-Ours'")
    print("=" * 88)

    methods = build_method_registry()
    tasks = discover_synthetic_tasks()

    print(f"Synthetic datasets found: {len(tasks)}/{len(SYNTHETIC_ORDER)}")
    print(f"Methods: {len(methods)}")

    rows: List[dict] = []

    for di, file_path in enumerate(tasks, start=1):
        dataset = file_path.stem
        print("\n" + "-" * 88)
        print(f"[{di:02d}/{len(tasks):02d}] {dataset} | {file_path.name}")

        try:
            X_raw, y_raw = load_dataset(file_path)
            X_raw = np.asarray(X_raw, dtype=np.float64)
            y_encoded, valid_mask = encoded_ground_truth(y_raw)
            K = int(np.unique(y_encoded[valid_mask]).size)

            # Common preprocessing used by the reviewer benchmark.
            X = MinMaxScaler(feature_range=(0.0, 1.0)).fit_transform(X_raw)

            print(f"n={X.shape[0]}, d={X.shape[1]}, K={K}")
        except Exception as exc:
            print(f"[DATASET FAIL] {type(exc).__name__}: {exc}")
            for method_name in METHOD_ORDER:
                rows.append({
                    "dataset": dataset,
                    "method": method_name,
                    "seed": SEED,
                    "status": "dataset_fail",
                    "n": np.nan,
                    "d": np.nan,
                    "K": np.nan,
                    "K_pred": np.nan,
                    "ARI": np.nan,
                    "NMI": np.nan,
                    "runtime_sec": np.nan,
                    "pdf": "",
                    "png": "",
                    "error": f"{type(exc).__name__}: {exc}",
                })
            save_log(rows)
            continue

        for method_name, runner in methods.items():
            method_dir = OUTPUT_DIR / method_name
            figure_stem = canonical_figure_stem(dataset, method_name)
            pdf_path = method_dir / f"{figure_stem}.pdf"
            png_path = method_dir / f"{figure_stem}.png"

            if SKIP_EXISTING and pdf_path.exists() and png_path.exists():
                print(f"  [SKIP] {method_name:<12s}")
                rows.append({
                    "dataset": dataset,
                    "method": method_name,
                    "seed": SEED,
                    "status": "skipped_existing",
                    "n": X.shape[0],
                    "d": X.shape[1],
                    "K": K,
                    "K_pred": np.nan,
                    "ARI": np.nan,
                    "NMI": np.nan,
                    "runtime_sec": np.nan,
                    "pdf": str(pdf_path),
                    "png": str(png_path),
                    "error": "",
                })
                continue

            t0 = time.perf_counter()
            try:
                pred = np.asarray(runner(X, K, SEED)).ravel()
                runtime = time.perf_counter() - t0

                if pred.size != X.shape[0]:
                    raise RuntimeError(
                        f"Prediction length mismatch: got {pred.size}, expected {X.shape[0]}"
                    )
                if not np.all(np.isfinite(pred.astype(float))):
                    raise RuntimeError("Prediction contains NaN/Inf.")

                pred = canonicalize_labels(pred)
                metrics = evaluate_seed0(y_encoded, valid_mask, pred)

                display_labels = pred
                if ALIGN_DISPLAY_COLORS_TO_GROUND_TRUTH:
                    display_labels = align_labels_for_display(
                        y_encoded[valid_mask], pred[valid_mask]
                    )
                    # Synthetic benchmarks normally contain no GT noise. If one
                    # ever does, keep non-evaluated samples under original IDs.
                    if not np.all(valid_mask):
                        temp = pred.copy()
                        temp[valid_mask] = display_labels
                        display_labels = temp

                actual_pdf, actual_png = visualize_save(
                    method_dir,
                    X,
                    display_labels,
                    title=figure_stem,
                    point_size=POINT_SIZE,
                    alpha=POINT_ALPHA,
                )

                print(
                    f"  [OK]   {method_name:<12s} "
                    f"K_pred={np.unique(pred).size:<3d} "
                    f"ARI={metrics['ARI']:.4f} "
                    f"NMI={metrics['NMI']:.4f} "
                    f"t={runtime:.3f}s"
                )

                rows.append({
                    "dataset": dataset,
                    "method": method_name,
                    "seed": SEED,
                    "status": "ok",
                    "n": X.shape[0],
                    "d": X.shape[1],
                    "K": K,
                    "K_pred": int(np.unique(pred).size),
                    "ARI": metrics["ARI"],
                    "NMI": metrics["NMI"],
                    "runtime_sec": float(runtime),
                    "pdf": str(actual_pdf),
                    "png": str(actual_png),
                    "error": "",
                })

            except Exception as exc:
                runtime = time.perf_counter() - t0
                print(f"  [FAIL] {method_name:<12s} {type(exc).__name__}: {exc}")
                rows.append({
                    "dataset": dataset,
                    "method": method_name,
                    "seed": SEED,
                    "status": "fail",
                    "n": X.shape[0],
                    "d": X.shape[1],
                    "K": K,
                    "K_pred": np.nan,
                    "ARI": np.nan,
                    "NMI": np.nan,
                    "runtime_sec": float(runtime),
                    "pdf": "",
                    "png": "",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                traceback.print_exc(limit=1)

            # Interruption-safe checkpoint after every method.
            save_log(rows)

    log_path = save_log(rows)
    df = pd.DataFrame(rows)

    print("\n" + "=" * 88)
    print("Finished.")
    if not df.empty:
        print("\nStatus summary:")
        print(df["status"].value_counts(dropna=False).to_string())
    print(f"\nLog: {log_path}")
    print(f"Figures: {OUTPUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()
