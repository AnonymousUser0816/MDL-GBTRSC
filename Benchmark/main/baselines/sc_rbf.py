# -*- coding: utf-8 -*-
"""
SC-RBF stochastic benchmark runner
==================================

Based on the uploaded "Spectral Clustering.py".

Protocol
--------
- Method: standard spectral clustering with RBF affinity.
- Common preprocessing: feature-wise Min-Max scaling.
- Fixed parameter across all datasets:
      gamma = 1.0
- Quantitative evaluation:
      20 independent runs with seeds 0,1,...,19.
      Report dataset-wise mean ± sample standard deviation (ddof=1).
- Visualization:
      reuse the exact quantitative prediction from seed=0;
      seed=0 is NOT rerun for visualization.
- Ground-truth labels are used only to determine K and compute metrics.
- Ground-truth noise labels ("noise", "outlier", -1) are excluded from K
  determination and metric calculation.
- The SC-RBF algorithm itself is unchanged:
      SpectralClustering(
          n_clusters=K,
          affinity="rbf",
          gamma=1.0,
          assign_labels="discretize",
          random_state=seed
      )

Default input structure
-----------------------
datasets/
    Synthetic1/*.arff
    Real/*.mat

Outputs
-------
SC_RBF_20seed_Results/
    sc_rbf_trials.csv
    sc_rbf_dataset_mean_std.csv
    sc_rbf_summary.csv
    sc_rbf_failures.csv
    run_manifest.txt
    visualizations_seed0/

Main-table usage
----------------
Use sc_rbf_dataset_mean_std.csv:
    ARI_mean ± ARI_std
    ACC_mean ± ACC_std
    NMI_mean ± NMI_std

Only complete_20=True rows should enter the formal comparison table.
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

from scipy.io import arff, loadmat
from scipy.optimize import linear_sum_assignment

from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")


# ============================================================================
# CONFIGURATION
# ============================================================================

PROTOCOL_VERSION = "SC-RBF-20seeds-0to19-seed0-viz-v1"

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[4] / "datasets"
DEFAULT_RESULT_DIR = None

SC_RBF_SEEDS = tuple(range(20))
VISUALIZATION_SEED = 0

RBF_GAMMA = 1.0

SAVE_VISUALIZATIONS = True
VISUALIZE_SYNTHETIC_ONLY = True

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


def clustering_accuracy(
    y_true: Sequence,
    y_pred: Sequence,
) -> float:
    yt = _canonicalize_labels(y_true)
    yp = _canonicalize_labels(y_pred)

    contingency = np.zeros(
        (int(yp.max()) + 1, int(yt.max()) + 1),
        dtype=np.int64,
    )
    np.add.at(contingency, (yp, yt), 1)

    row, col = linear_sum_assignment(-contingency)
    return float(
        contingency[row, col].sum()
        / max(len(yt), 1)
    )


def _is_noise_label(labels: Sequence) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    mask = np.zeros(labels.size, dtype=bool)

    for i, value in enumerate(labels):
        if isinstance(value, (bytes, bytearray)):
            value = value.decode(
                "utf-8",
                errors="replace",
            )

        if isinstance(value, str):
            mask[i] = value.strip().lower() in {
                "noise",
                "outlier",
                "-1",
            }
        else:
            try:
                mask[i] = float(value) == -1.0
            except Exception:
                pass

    return mask


def evaluate_clustering(
    y_true: Sequence,
    y_pred: Sequence,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_true.size != y_pred.size:
        raise ValueError(
            "y_true and y_pred must have the same length."
        )

    noise_mask = _is_noise_label(y_true)
    valid = ~noise_mask

    if not np.any(valid):
        raise ValueError(
            "No valid samples remain after removing noise labels."
        )

    yt = _canonicalize_labels(y_true[valid])
    yp = _canonicalize_labels(y_pred[valid])

    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "ACC": float(clustering_accuracy(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "valid_samples": int(valid.sum()),
        "removed_samples": int(noise_mask.sum()),
    }


# ============================================================================
# SC-RBF CORE
# ============================================================================

def run_sc_rbf(
    X: np.ndarray,
    n_clusters: int,
    *,
    gamma: float = RBF_GAMMA,
    random_state: int = 0,
) -> np.ndarray:
    """
    Standard RBF spectral clustering from the uploaded implementation.
    """
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")

    n = X.shape[0]
    K = int(n_clusters)

    if not (1 <= K <= n):
        raise ValueError(
            f"n_clusters={K} is invalid for n={n}."
        )

    if K == 1:
        return np.zeros(n, dtype=int)

    if K == n:
        return np.arange(n, dtype=int)

    model = SpectralClustering(
        n_clusters=K,
        affinity="rbf",
        gamma=float(gamma),
        assign_labels="discretize",
        random_state=int(random_state),
    )

    return np.asarray(
        model.fit_predict(X),
        dtype=int,
    )


# ============================================================================
# DATA I/O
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
    raw = Path(file_path).read_bytes()

    text = None

    for encoding in (
        "utf-8-sig",
        "utf-8",
        "latin-1",
    ):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise UnicodeError(
            f"Unable to decode ARFF file: {file_path}"
        )

    data, _ = arff.loadarff(
        io.StringIO(text)
    )
    df = pd.DataFrame(data)

    if df.shape[1] < 2:
        raise ValueError(
            "ARFF must contain features and a label column."
        )

    X = (
        df.iloc[:, :-1]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .to_numpy(dtype=np.float64)
    )
    y = df.iloc[:, -1].to_numpy()

    if y.dtype.kind in {"S", "O"}:
        y = np.asarray(
            [
                value.decode(
                    "utf-8",
                    errors="replace",
                )
                if isinstance(
                    value,
                    (bytes, bytearray),
                )
                else str(value)
                for value in y
            ]
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "ARFF features contain NaN/Inf."
        )

    return X, y


def load_mat_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    data = loadmat(file_path)
    keys = [
        key
        for key in data
        if not key.startswith("__")
    ]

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
        candidates = [
            np.asarray(data[key])
            for key in keys
            if (
                np.asarray(data[key]).ndim == 2
                and min(
                    np.asarray(data[key]).shape
                ) > 1
            )
        ]

        if not candidates:
            raise ValueError(
                "No valid feature matrix found."
            )

        X = _as_feature_matrix(
            max(
                candidates,
                key=lambda a: a.size,
            )
        )

    if y is None:
        for key in keys:
            arr = np.asarray(
                data[key]
            ).ravel()

            if arr.size not in X.shape:
                continue

            n_unique = len(
                np.unique(arr)
            )

            if (
                1 < n_unique
                < max(
                    100,
                    arr.size // 2,
                )
            ):
                y = arr
                break

    if y is None:
        raise ValueError(
            "No valid label vector found."
        )

    y = np.asarray(y).ravel()

    if (
        X.shape[0] != y.size
        and X.shape[1] == y.size
    ):
        X = X.T

    if X.shape[0] != y.size:
        raise ValueError(
            f"Feature-label mismatch: "
            f"X={X.shape}, y={y.shape}"
        )

    X = np.asarray(
        X,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "MAT features contain NaN/Inf."
        )

    return X, y


def discover_tasks(
    root_dir: Path,
    synthetic_folder: str,
    real_folder: str,
) -> List[Tuple[str, str, Path]]:
    root_dir = Path(root_dir)

    tasks: List[
        Tuple[str, str, Path]
    ] = []

    synthetic_dir = (
        root_dir / synthetic_folder
    )
    real_dir = (
        root_dir / real_folder
    )

    if synthetic_dir.is_dir():
        for path in synthetic_dir.glob(
            "*.arff"
        ):
            tasks.append(
                (
                    "Synthetic1",
                    "arff",
                    path,
                )
            )

    if real_dir.is_dir():
        for path in real_dir.glob(
            "*.mat"
        ):
            tasks.append(
                (
                    "Real",
                    "mat",
                    path,
                )
            )

    tasks.sort(
        key=lambda item: (
            item[0],
            item[2].name.lower(),
        )
    )

    return tasks


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_save(
    path: Path,
    X: np.ndarray,
    labels: Sequence,
    *,
    title: str,
    point_size: int = 50,
    alpha: float = 0.7,
) -> Optional[Tuple[Path, Path]]:
    output_dir = Path(path)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    X = np.asarray(
        X,
        dtype=float,
    )
    labels = _canonicalize_labels(
        labels
    )

    if (
        X.ndim != 2
        or X.shape[0] != labels.size
    ):
        raise ValueError(
            "X must be 2-D and labels must match rows."
        )

    dim = X.shape[1]

    if dim < 2:
        return None

    n_colors = len(
        COLOR_LIST_50
    )

    if dim == 2:
        fig = plt.figure(
            figsize=(10, 10)
        )

        for label in np.unique(labels):
            mask = labels == label

            plt.scatter(
                X[mask, 0],
                X[mask, 1],
                s=point_size,
                alpha=alpha,
                color=COLOR_LIST_50[
                    int(label) % n_colors
                ],
            )

        ax = plt.gca()
        ax.axes.xaxis.set_visible(False)
        ax.axes.yaxis.set_visible(False)
        plt.grid(False)

    else:
        fig = plt.figure(
            figsize=(12, 10)
        )
        ax = fig.add_subplot(
            111,
            projection="3d",
        )

        for label in np.unique(labels):
            mask = labels == label
            points = X[
                mask,
                :3,
            ]

            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=point_size,
                alpha=alpha,
                color=COLOR_LIST_50[
                    int(label) % n_colors
                ],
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

    pdf_path = (
        output_dir
        / f"{safe_title}.pdf"
    )
    png_path = (
        output_dir
        / f"{safe_title}.png"
    )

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

    return (
        pdf_path,
        png_path,
    )


# ============================================================================
# OUTPUT HELPERS
# ============================================================================

def atomic_to_csv(
    df: pd.DataFrame,
    path: Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = path.with_name(
        path.name + ".tmp"
    )

    df.to_csv(
        tmp,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(
        tmp,
        path,
    )


def replace_dataset_trials(
    rows: List[dict],
    new_rows: List[dict],
    suite: str,
    dataset: str,
) -> List[dict]:
    rows = [
        row
        for row in rows
        if not (
            str(row.get("suite"))
            == str(suite)
            and str(row.get("dataset"))
            == str(dataset)
        )
    ]

    rows.extend(new_rows)
    return rows


def build_dataset_summary(
    trials: pd.DataFrame,
) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()

    ok = trials[
        trials["status"] == "ok"
    ].copy()

    rows = []

    for (
        suite,
        dataset,
    ), group in ok.groupby(
        ["suite", "dataset"],
        sort=True,
    ):
        seeds = sorted(
            int(v)
            for v in group["seed"]
        )

        complete = (
            seeds == list(SC_RBF_SEEDS)
        )

        first = group.iloc[0]

        seed0_group = group[
            group["seed"].astype(int)
            == VISUALIZATION_SEED
        ]

        row = {
            "method": "SC-RBF",
            "suite": suite,
            "dataset": dataset,
            "n_samples": int(
                first["n_samples"]
            ),
            "n_features": int(
                first["n_features"]
            ),
            "K": int(
                first["K"]
            ),
            "gamma": float(
                first["gamma"]
            ),
            "trials_ok": int(
                len(group)
            ),
            "complete_20": bool(
                complete
            ),
            "ARI_mean": float(
                group["ARI"].mean()
            ),
            "ARI_std": float(
                group["ARI"].std(
                    ddof=1
                )
            )
            if len(group) > 1
            else 0.0,
            "ACC_mean": float(
                group["ACC"].mean()
            ),
            "ACC_std": float(
                group["ACC"].std(
                    ddof=1
                )
            )
            if len(group) > 1
            else 0.0,
            "NMI_mean": float(
                group["NMI"].mean()
            ),
            "NMI_std": float(
                group["NMI"].std(
                    ddof=1
                )
            )
            if len(group) > 1
            else 0.0,
            "runtime_mean_sec": float(
                group["runtime_sec"].mean()
            ),
            "runtime_std_sec": float(
                group["runtime_sec"].std(
                    ddof=1
                )
            )
            if len(group) > 1
            else 0.0,
            "protocol_version": (
                PROTOCOL_VERSION
            ),
        }

        if not seed0_group.empty:
            seed0 = seed0_group.iloc[0]
            row.update(
                {
                    "seed0_ARI": float(
                        seed0["ARI"]
                    ),
                    "seed0_ACC": float(
                        seed0["ACC"]
                    ),
                    "seed0_NMI": float(
                        seed0["NMI"]
                    ),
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
        dataset_summary["complete_20"]
        == True
    ].copy()

    rows = []

    for suite_name in (
        "Synthetic1",
        "Real",
        "ALL",
    ):
        subset = (
            complete
            if suite_name == "ALL"
            else complete[
                complete["suite"]
                == suite_name
            ]
        )

        if subset.empty:
            continue

        rows.append(
            {
                "suite": suite_name,
                "datasets_complete_20": int(
                    len(subset)
                ),
                "mean_of_dataset_ARI_means": float(
                    subset[
                        "ARI_mean"
                    ].mean()
                ),
                "mean_of_dataset_ACC_means": float(
                    subset[
                        "ACC_mean"
                    ].mean()
                ),
                "mean_of_dataset_NMI_means": float(
                    subset[
                        "NMI_mean"
                    ].mean()
                ),
                "mean_runtime_sec": float(
                    subset[
                        "runtime_mean_sec"
                    ].mean()
                ),
                "mean_within_dataset_ARI_std": float(
                    subset[
                        "ARI_std"
                    ].mean()
                ),
                "mean_within_dataset_ACC_std": float(
                    subset[
                        "ACC_std"
                    ].mean()
                ),
                "mean_within_dataset_NMI_std": float(
                    subset[
                        "NMI_std"
                    ].mean()
                ),
                "protocol_version": (
                    PROTOCOL_VERSION
                ),
            }
        )

    return pd.DataFrame(rows)


def write_outputs(
    trial_rows: List[dict],
    trials_file: Path,
    dataset_file: Path,
    summary_file: Path,
    failures_file: Path,
) -> None:
    trials = pd.DataFrame(
        trial_rows
    )

    if not trials.empty:
        trials = trials.sort_values(
            [
                "suite",
                "dataset",
                "seed",
            ]
        ).reset_index(
            drop=True
        )

    atomic_to_csv(
        trials,
        trials_file,
    )

    dataset_summary = (
        build_dataset_summary(
            trials
        )
    )
    atomic_to_csv(
        dataset_summary,
        dataset_file,
    )

    suite_summary = (
        build_suite_summary(
            dataset_summary
        )
    )
    atomic_to_csv(
        suite_summary,
        summary_file,
    )

    failures = (
        pd.DataFrame()
        if trials.empty
        else trials[
            trials["status"]
            != "ok"
        ].copy()
    )

    atomic_to_csv(
        failures,
        failures_file,
    )


# ============================================================================
# ONE DATASET: 20 SEEDS
# ============================================================================

def run_one_dataset_20_seeds(
    *,
    suite: str,
    dataset_type: str,
    file_path: Path,
    visualization_dir: Optional[Path],
    gamma: float,
) -> List[dict]:
    dataset = file_path.stem

    if dataset_type == "arff":
        X_raw, y = (
            load_arff_dataset(
                file_path
            )
        )
    elif dataset_type == "mat":
        X_raw, y = (
            load_mat_dataset(
                file_path
            )
        )
    else:
        raise ValueError(
            f"Unsupported dataset type: "
            f"{dataset_type}"
        )

    raw_y = np.asarray(y).ravel()
    noise_mask = _is_noise_label(
        raw_y
    )

    if np.all(noise_mask):
        raise ValueError(
            "All samples are ground-truth noise."
        )

    n_samples, n_features = (
        X_raw.shape
    )

    K = int(
        len(
            np.unique(
                raw_y[
                    ~noise_mask
                ]
            )
        )
    )

    X = MinMaxScaler(
        feature_range=(
            0.0,
            1.0,
        )
    ).fit_transform(
        X_raw
    )

    rows: List[dict] = []
    seed0_prediction = None

    for seed in SC_RBF_SEEDS:
        print(
            f"    seed={seed:02d}",
            end="",
        )

        row = {
            "method": "SC-RBF",
            "suite": suite,
            "dataset": dataset,
            "type": dataset_type,
            "path": str(
                file_path
            ),
            "n_samples": int(
                n_samples
            ),
            "n_features": int(
                n_features
            ),
            "K": int(K),
            "gamma": float(
                gamma
            ),
            "seed": int(seed),
            "protocol_version": (
                PROTOCOL_VERSION
            ),
        }

        try:
            t0 = time.perf_counter()

            y_pred = run_sc_rbf(
                X,
                K,
                gamma=gamma,
                random_state=seed,
            )

            runtime = (
                time.perf_counter()
                - t0
            )

            y_pred = (
                _canonicalize_labels(
                    y_pred
                )
            )

            metrics = (
                evaluate_clustering(
                    raw_y,
                    y_pred,
                )
            )

            row.update(
                {
                    "K_pred": int(
                        len(
                            np.unique(
                                y_pred
                            )
                        )
                    ),
                    "ARI": metrics[
                        "ARI"
                    ],
                    "ACC": metrics[
                        "ACC"
                    ],
                    "NMI": metrics[
                        "NMI"
                    ],
                    "valid_samples": metrics[
                        "valid_samples"
                    ],
                    "removed_samples": metrics[
                        "removed_samples"
                    ],
                    "runtime_sec": float(
                        runtime
                    ),
                    "status": "ok",
                    "error": "",
                }
            )

            if (
                seed
                == VISUALIZATION_SEED
            ):
                seed0_prediction = (
                    y_pred.copy()
                )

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
                    "ARI": np.nan,
                    "ACC": np.nan,
                    "NMI": np.nan,
                    "valid_samples": np.nan,
                    "removed_samples": np.nan,
                    "runtime_sec": np.nan,
                    "status": "error",
                    "error": (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                    "traceback": (
                        traceback.format_exc(
                            limit=5
                        )
                    ),
                }
            )

            print(
                f" | ERROR: "
                f"{row['error']}"
            )

        rows.append(row)

    # Reuse exact quantitative seed=0 result; no 21st clustering run.
    if (
        visualization_dir
        is not None
        and seed0_prediction
        is not None
    ):
        try:
            visualize_save(
                visualization_dir,
                X,
                seed0_prediction,
                title=(
                    f"{dataset}"
                    f"_SC-RBF_seed"
                    f"{VISUALIZATION_SEED}"
                ),
            )
        except Exception as exc:
            print(
                "    visualization skipped: "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

    return rows


# ============================================================================
# FULL BATCH
# ============================================================================

def run_batch_experiments(
    *,
    root_dir: Path,
    synthetic_folder: str,
    real_folder: str,
    result_dir: Path,
    gamma: float,
    save_visualizations: bool,
    fresh: bool,
    rerun_errors: bool,
) -> pd.DataFrame:
    root_dir = Path(
        root_dir
    )
    result_dir = Path(
        result_dir
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trials_file = (
        result_dir
        / "sc_rbf_trials.csv"
    )
    dataset_file = (
        result_dir
        / "sc_rbf_dataset_mean_std.csv"
    )
    summary_file = (
        result_dir
        / "sc_rbf_summary.csv"
    )
    failures_file = (
        result_dir
        / "sc_rbf_failures.csv"
    )
    manifest_file = (
        result_dir
        / "run_manifest.txt"
    )
    visualization_dir = (
        result_dir
        / "visualizations_seed0"
    )

    tasks = discover_tasks(
        root_dir,
        synthetic_folder,
        real_folder,
    )

    if not tasks:
        raise FileNotFoundError(
            f"No datasets found under "
            f"{root_dir}."
        )

    if (
        not fresh
        and trials_file.exists()
    ):
        old = pd.read_csv(
            trials_file
        )
        trial_rows = (
            old.to_dict(
                "records"
            )
        )
    else:
        old = pd.DataFrame()
        trial_rows: List[
            dict
        ] = []

    done = set()

    if not old.empty:
        for (
            suite,
            dataset,
        ), group in old.groupby(
            [
                "suite",
                "dataset",
            ]
        ):
            seeds_ok = sorted(
                int(v)
                for v in group.loc[
                    group["status"]
                    == "ok",
                    "seed",
                ]
            )

            complete = (
                seeds_ok
                == list(
                    SC_RBF_SEEDS
                )
            )

            if complete:
                done.add(
                    (
                        str(suite),
                        str(dataset),
                    )
                )
            elif not rerun_errors:
                done.add(
                    (
                        str(suite),
                        str(dataset),
                    )
                )

    manifest = [
        "SC-RBF stochastic full benchmark",
        f"Protocol version: "
        f"{PROTOCOL_VERSION}",
        f"Timestamp: "
        f"{pd.Timestamp.now().isoformat()}",
        f"Dataset root: "
        f"{root_dir}",
        f"Datasets discovered: "
        f"{len(tasks)}",
        (
            "Preprocessing: "
            "feature-wise MinMax"
        ),
        "Affinity: RBF",
        f"gamma: {gamma}",
        (
            "assign_labels: "
            "discretize"
        ),
        f"Evaluation seeds: "
        f"{list(SC_RBF_SEEDS)}",
        f"Independent trials: "
        f"{len(SC_RBF_SEEDS)}",
        (
            "Visualization: exact "
            f"quantitative seed="
            f"{VISUALIZATION_SEED} "
            "prediction; no rerun"
        ),
        (
            "Main table: dataset-wise "
            "mean ± sample std over "
            "seeds 0-19"
        ),
        f"Python: {sys.version}",
        f"Platform: "
        f"{platform.platform()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
    ]

    manifest_file.write_text(
        "\n".join(
            manifest
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"Datasets: "
        f"{len(tasks)}"
    )
    print(
        f"Seeds   : "
        f"{list(SC_RBF_SEEDS)}"
    )
    print("-" * 80)

    for index, (
        suite,
        dataset_type,
        file_path,
    ) in enumerate(
        tasks,
        start=1,
    ):
        dataset = (
            file_path.stem
        )
        key = (
            suite,
            dataset,
        )

        if key in done:
            print(
                f"[{index:03d}/"
                f"{len(tasks):03d}] "
                f"skip {suite}/"
                f"{file_path.name}"
            )
            continue

        print(
            f"\n[{index:03d}/"
            f"{len(tasks):03d}] "
            f"{suite}/"
            f"{file_path.name}"
        )

        try:
            use_viz = (
                save_visualizations
                and (
                    not VISUALIZE_SYNTHETIC_ONLY
                    or suite
                    == "Synthetic1"
                )
            )

            dataset_rows = (
                run_one_dataset_20_seeds(
                    suite=suite,
                    dataset_type=(
                        dataset_type
                    ),
                    file_path=file_path,
                    visualization_dir=(
                        visualization_dir
                        if use_viz
                        else None
                    ),
                    gamma=gamma,
                )
            )

        except Exception as exc:
            dataset_rows = [
                {
                    "method": "SC-RBF",
                    "suite": suite,
                    "dataset": dataset,
                    "type": dataset_type,
                    "path": str(
                        file_path
                    ),
                    "gamma": float(
                        gamma
                    ),
                    "seed": int(
                        seed
                    ),
                    "protocol_version": (
                        PROTOCOL_VERSION
                    ),
                    "status": "error",
                    "error": (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                    "traceback": (
                        traceback.format_exc(
                            limit=5
                        )
                    ),
                }
                for seed
                in SC_RBF_SEEDS
            ]

            print(
                "  DATASET ERROR: "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

        trial_rows = (
            replace_dataset_trials(
                trial_rows,
                dataset_rows,
                suite,
                dataset,
            )
        )

        # Checkpoint once per dataset.
        write_outputs(
            trial_rows,
            trials_file,
            dataset_file,
            summary_file,
            failures_file,
        )

    write_outputs(
        trial_rows,
        trials_file,
        dataset_file,
        summary_file,
        failures_file,
    )

    print("\nFinished.")
    print(
        f"Trials          : "
        f"{trials_file}"
    )
    print(
        f"Dataset mean±std: "
        f"{dataset_file}"
    )
    print(
        f"Suite summary   : "
        f"{summary_file}"
    )
    print(
        f"Failures        : "
        f"{failures_file}"
    )

    return pd.DataFrame(
        trial_rows
    )


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run SC-RBF with seeds "
            "0-19, report mean±std, "
            "and reuse seed=0 for "
            "visualization."
        )
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=RBF_GAMMA,
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
    )
    parser.add_argument(
        "--keep-errors",
        action="store_true",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
    )

    return parser


def main() -> None:
    args = (
        build_parser()
        .parse_args()
    )

    result_dir = (
        args.result_dir
        if args.result_dir
        is not None
        else HERE
        / "SC_RBF_20seed_Results"
    )

    run_batch_experiments(
        root_dir=args.data_root,
        synthetic_folder=(
            "Synthetic1"
        ),
        real_folder="Real",
        result_dir=result_dir,
        gamma=float(
            args.gamma
        ),
        save_visualizations=(
            not args.no_viz
        ),
        fresh=bool(
            args.fresh
        ),
        rerun_errors=(
            not args.keep_errors
        ),
    )


if __name__ == "__main__":
    main()
