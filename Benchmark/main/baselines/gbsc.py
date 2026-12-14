# -*- coding: utf-8 -*-
"""
GBSC stochastic benchmark runner
================================

This file is a self-contained benchmark version of the uploaded GBSC code.

Stochastic protocol
-------------------
- 20 independent runs per dataset with seeds 0,1,...,19.
- Report dataset-wise mean ± sample standard deviation (ddof=1).
- Visualization always uses the exact prediction from seed=0.
- seed=0 is one of the 20 quantitative runs and is NOT rerun for plotting.
- Each trial controls all stochastic sources in the active GBSC path:
    1) PCA(random_state=seed) when sklearn selects a randomized PCA solver;
    2) SpectralClustering(random_state=seed);
    3) NumPy/Python global RNGs for compatibility with the original code.

Important preservation choices
------------------------------
The active algorithmic path is kept consistent with the uploaded implementation:
- common external feature-wise Min-Max preprocessing;
- granular-ball generation applies Min-Max again and PCA to two dimensions;
- density-improvement granular-ball division;
- radius normalization;
- granular-ball center = arithmetic mean;
- granular-ball radius = maximum Euclidean distance to the center;
- ball-level affinity from the uploaded GBSC implementation;
- SpectralClustering with affinity='precomputed' and assign_labels='discretize';
- deta = 0.1 fixed for every dataset;
- target K is the number of non-noise ground-truth classes;
- ground-truth noise labels are excluded only from metric computation and K.

No algorithmic "fix" from GranularBallUCISC_fixed.py is introduced here.
This runner follows the active path in GBSC.py + GranularBallUCI.py rather than
replacing it with a modified GBSC variant.

Default input structure
-----------------------
datasets/
    Synthetic1/*.arff
    Real/*.mat

Outputs
-------
GBSC_20seed_Results/
    gbsc_trials.csv
    gbsc_dataset_mean_std.csv
    gbsc_summary.csv
    gbsc_failures.csv
    run_manifest.txt
    visualizations_seed0/

Main-table usage
----------------
Use gbsc_dataset_mean_std.csv:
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
import random
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from math import exp
from scipy.io import arff, loadmat
from scipy.optimize import linear_sum_assignment

from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")


# ============================================================================
# CONFIGURATION
# ============================================================================

PROTOCOL_VERSION = "GBSC-20seeds-0to19-seed0-viz-v2-115formats"

DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[4] / "datasets"
DEFAULT_RESULT_DIR = None

GBSC_SEEDS = tuple(range(20))
VISUALIZATION_SEED = 0

DETA = 0.1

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


def clustering_accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    yt = _canonicalize_labels(y_true)
    yp = _canonicalize_labels(y_pred)

    w = np.zeros(
        (int(yp.max()) + 1, int(yt.max()) + 1),
        dtype=np.int64,
    )
    np.add.at(w, (yp, yt), 1)

    row, col = linear_sum_assignment(-w)
    return float(w[row, col].sum() / max(len(yt), 1))


def _is_noise_label(labels: Sequence) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    mask = np.zeros(labels.shape[0], dtype=bool)

    for i, value in enumerate(labels):
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8", errors="replace")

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

    noise = _is_noise_label(y_true)
    valid = ~noise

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
        "removed_samples": int(noise.sum()),
    }


# ============================================================================
# ACTIVE GRANULAR-BALL PATH FROM GranularBallUCI.py
# ============================================================================

def get_density_volume(gb: np.ndarray) -> float:
    gb = np.asarray(gb, dtype=float)
    num = len(gb)

    if num == 0:
        return 0.0

    center = gb.mean(axis=0)
    distances = np.sqrt(
        ((gb - center) ** 2).sum(axis=1)
    )

    if len(distances) == 0:
        return 0.0

    sum_radius = float(distances.sum())

    if sum_radius <= 0.0:
        return float(num)

    return float(num / sum_radius)


def get_radius(gb: np.ndarray) -> float:
    gb = np.asarray(gb, dtype=float)

    if len(gb) == 0:
        return 0.0

    center = gb.mean(axis=0)
    distances = np.sqrt(
        ((gb - center) ** 2).sum(axis=1)
    )
    return float(np.max(distances))


def split_ball_by_farthest_pair(
    data: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Active spilt_ball_2 path from the uploaded GranularBallUCI.py.
    """
    data = np.asarray(data, dtype=float)

    if len(data) < 2:
        return (
            data.copy(),
            np.empty((0, data.shape[1]), dtype=float),
        )

    if not np.isfinite(data).all():
        raise ValueError(
            "Granular-ball split received NaN or Inf."
        )

    n = len(data)

    G = data @ data.T
    H = np.tile(np.diag(G), (n, 1))

    D_sq = H + H.T - 2.0 * G
    D_sq = np.maximum(D_sq, 0.0)

    D = np.sqrt(D_sq)
    np.fill_diagonal(D, 0.0)

    r1, c1 = np.unravel_index(
        np.argmax(D),
        D.shape,
    )

    ball1: List[np.ndarray] = []
    ball2: List[np.ndarray] = []

    for j in range(n):
        if D[j, r1] < D[j, c1]:
            ball1.append(data[j, :])
        else:
            ball2.append(data[j, :])

    b1 = np.asarray(ball1, dtype=float)
    b2 = np.asarray(ball2, dtype=float)

    if b1.size == 0:
        b1 = np.empty((0, data.shape[1]), dtype=float)
    if b2.size == 0:
        b2 = np.empty((0, data.shape[1]), dtype=float)

    return b1, b2


def division_2_2(
    gb_list: List[np.ndarray],
    n_unused: int,
) -> List[np.ndarray]:
    """
    Active density-improvement division from GranularBallUCI.py.
    n_unused is retained only for signature compatibility.
    """
    del n_unused

    new_list: List[np.ndarray] = []

    for gb in gb_list:
        gb = np.asarray(gb, dtype=float)

        if len(gb) >= 8:
            ball_1, ball_2 = split_ball_by_farthest_pair(gb)

            if len(ball_1) == 0 or len(ball_2) == 0:
                new_list.append(gb)
                continue

            density_parent = get_density_volume(gb)
            density_child_1 = get_density_volume(ball_1)
            density_child_2 = get_density_volume(ball_2)

            w = len(ball_1) + len(ball_2)
            w1 = len(ball_1) / w
            w2 = len(ball_2) / w
            w_child = (
                w1 * density_child_1
                + w2 * density_child_2
            )

            t2 = w_child > density_parent
            t3 = (
                len(ball_1) > 4
                and len(ball_2) > 4
            )

            if t2 and t3:
                new_list.extend([ball_1, ball_2])
            else:
                new_list.append(gb)
        else:
            new_list.append(gb)

    return new_list


def normalized_ball(
    gb_list: List[np.ndarray],
    radius_detect: float,
) -> List[np.ndarray]:
    new_list: List[np.ndarray] = []

    for gb in gb_list:
        gb = np.asarray(gb, dtype=float)

        if len(gb) < 2:
            new_list.append(gb)
            continue

        ball_1, ball_2 = split_ball_by_farthest_pair(gb)

        if get_radius(gb) <= 2.0 * radius_detect:
            new_list.append(gb)
        else:
            new_list.extend([ball_1, ball_2])

    return new_list


def get_granular_ball(
    data: np.ndarray,
    *,
    random_state: int,
) -> Tuple[np.ndarray, List[np.ndarray], int]:
    """
    Active getGranularBall path.

    The uploaded code uses PCA(n_components=2) with the default solver.
    We keep svd_solver='auto' and explicitly pass the per-trial seed so that
    any randomized PCA path is reproducible and belongs to the trial seed.
    """
    data = np.asarray(data, dtype=float)
    data_num = data.shape[0]

    if data.ndim != 2:
        raise ValueError("Input data must be 2-D.")

    if data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError(
            "The active uploaded GBSC path requires at least "
            "2 samples and 2 features because it uses PCA(n_components=2)."
        )

    scaler = MinMaxScaler(
        feature_range=(0.0, 1.0)
    )
    data = scaler.fit_transform(data)

    pca = PCA(
        n_components=2,
        svd_solver="auto",
        random_state=int(random_state),
    )
    data = pca.fit_transform(data)

    gb_list_temp: List[np.ndarray] = [data]

    row = np.shape(gb_list_temp)[0]
    col = np.shape(gb_list_temp)[1]
    n = row * col

    while True:
        old_num = len(gb_list_temp)
        gb_list_temp = division_2_2(
            gb_list_temp,
            n,
        )
        new_num = len(gb_list_temp)

        if new_num == old_num:
            break

    radius = [
        get_radius(gb)
        for gb in gb_list_temp
        if len(gb) >= 2
    ]

    if radius:
        radius_median = float(np.median(radius))
        radius_mean = float(np.mean(radius))
        radius_detect = max(
            radius_median,
            radius_mean,
        )

        while True:
            old_num = len(gb_list_temp)
            gb_list_temp = normalized_ball(
                gb_list_temp,
                radius_detect,
            )
            new_num = len(gb_list_temp)

            if new_num == old_num:
                break

    return data, gb_list_temp, data_num


# ============================================================================
# GBSC CORE
# ============================================================================

class GB:
    def __init__(
        self,
        data: np.ndarray,
        label: int,
    ):
        self.data = np.asarray(data, dtype=float)
        self.center = self.data.mean(axis=0)
        self.label = int(label)
        self.radius = get_radius(self.data)


def add_center(
    gb_list: List[np.ndarray],
) -> Dict[int, GB]:
    return {
        i: GB(gb_list[i], i)
        for i in range(len(gb_list))
    }


def get_affinitys(
    data: np.ndarray,
    center: np.ndarray,
    radius1: float,
    radius2: float,
) -> float:
    return float(
        np.linalg.norm(data - center)
        - radius2
        - radius1
    )


def run_gbsc(
    X: np.ndarray,
    n_clusters: int,
    *,
    deta: float = DETA,
    random_state: int = 0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Run one stochastic GBSC trial.

    The whole trial is regenerated under random_state so that PCA and the
    spectral partition, when stochastic, are both part of the independent run.
    """
    random_state = int(random_state)

    np.random.seed(random_state)
    random.seed(random_state)

    data, gb_list, data_num = get_granular_ball(
        X,
        random_state=random_state,
    )

    n_balls = len(gb_list)

    if n_balls == 0:
        raise ValueError(
            "No granular balls were generated."
        )

    gb_dist = add_center(gb_list)

    centers = np.asarray(
        [
            gb_dist[i].center
            for i in range(n_balls)
        ],
        dtype=float,
    )
    radii = np.asarray(
        [
            gb_dist[i].radius
            for i in range(n_balls)
        ],
        dtype=float,
    )

    if n_balls == 1:
        gb_dist[0].label = 0

    else:
        affinity = []

        for i in range(n_balls):
            temp = []

            for j in range(n_balls):
                if i == j:
                    temp.append(0.0)
                    continue

                value = -1.0 * get_affinitys(
                    centers[i],
                    centers[j],
                    radii[i],
                    radii[j],
                )

                temp.append(
                    exp(
                        value
                        / (
                            2.0
                            * np.square(deta)
                        )
                    )
                )

            affinity.append(temp)

        affinity = np.asarray(
            affinity,
            dtype=float,
        )

        n_ball_clusters = min(
            int(n_clusters),
            int(n_balls),
        )

        clustering = SpectralClustering(
            n_clusters=n_ball_clusters,
            affinity="precomputed",
            assign_labels="discretize",
            random_state=random_state,
        ).fit(affinity)

        for i in range(n_balls):
            gb_dist[i].label = int(
                clustering.labels_[i]
            )

    # Preserve the sample-label restoration of the uploaded GBSC.py.
    y_pred = np.full(
        data_num,
        -1,
        dtype=int,
    )

    point_to_indices: Dict[
        Tuple[float, ...],
        List[int],
    ] = {}

    for idx, point in enumerate(data):
        key = tuple(np.round(point, 12))
        point_to_indices.setdefault(
            key,
            [],
        ).append(idx)

    for i in range(n_balls):
        ball_label = gb_dist[i].label

        for point in gb_dist[i].data:
            key = tuple(np.round(point, 12))

            if (
                key in point_to_indices
                and len(point_to_indices[key]) > 0
            ):
                sample_idx = point_to_indices[key].pop(0)
                y_pred[sample_idx] = ball_label

    unassigned = np.where(y_pred == -1)[0]

    if len(unassigned) > 0:
        for idx in unassigned:
            distances = np.linalg.norm(
                centers - data[idx],
                axis=1,
            )
            nearest_ball = int(
                np.argmin(distances)
            )
            y_pred[idx] = gb_dist[
                nearest_ball
            ].label

    info = {
        "n_balls": int(n_balls),
        "n_ball_clusters": int(
            len(np.unique(y_pred))
        ),
        "deta": float(deta),
    }

    return y_pred, info


# ============================================================================
# DATA I/O
# ============================================================================

def _as_feature_matrix(
    arr: np.ndarray,
) -> np.ndarray:
    arr = np.asarray(arr)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    return arr


def _as_label_vector(
    arr: np.ndarray,
) -> np.ndarray:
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
        .to_numpy(dtype=float)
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
        for key in data.keys()
        if not key.startswith("__")
    ]

    feature_keys = [
        "Feature",
        "fea",
        "X",
        "data",
        "features",
    ]
    label_keys = [
        "ClassificationResult",
        "gnd",
        "Y",
        "y",
        "labels",
        "label",
        "target",
        "truth",
    ]

    X = None
    y = None

    for key in feature_keys:
        if key in data:
            X = _as_feature_matrix(
                data[key]
            )
            break

    for key in label_keys:
        if key in data:
            y = _as_label_vector(
                data[key]
            )
            break

    if X is None:
        candidates = []

        for key in keys:
            arr = np.asarray(data[key])

            if (
                arr.ndim == 2
                and min(arr.shape) > 1
            ):
                candidates.append(
                    (key, arr)
                )

        if not candidates:
            raise ValueError(
                "No valid feature matrix found."
            )

        candidates.sort(
            key=lambda item: item[1].size,
            reverse=True,
        )
        X = _as_feature_matrix(
            candidates[0][1]
        )

    if y is None:
        for key in keys:
            arr = np.asarray(
                data[key]
            ).ravel()

            if arr.size in X.shape:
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
            f"Feature-label size mismatch: "
            f"X={X.shape}, y={y.shape}"
        )

    X = np.asarray(X, dtype=float)

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "MAT features contain NaN/Inf."
        )

    return X, y



def load_csv_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CSV input convention aligned with the MDL-GBTRSC benchmark loader:
    the last column is the ground-truth label.
    """
    df = pd.read_csv(file_path)

    if df.shape[1] < 2:
        raise ValueError(
            "CSV must contain at least one feature and one label column."
        )

    values = df.values
    X = values[:, :-1].astype(float)
    y = values[:, -1]

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "CSV features contain NaN/Inf."
        )

    return X, y


def load_txt_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numeric TXT loader with delimiter detection, aligned with the
    MDL-GBTRSC full-validation input protocol.
    """
    first = ""

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        errors="replace",
    ) as fh:
        for line in fh:
            stripped = line.strip()

            if (
                stripped
                and not stripped.startswith("#")
            ):
                first = stripped
                break

    if not first:
        raise ValueError(
            f"Empty TXT dataset: {file_path}"
        )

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
    data = np.asarray(
        data,
        dtype=float,
    )

    if data.ndim == 1:
        data = data.reshape(
            1,
            -1,
        )

    if (
        data.ndim != 2
        or data.shape[1] < 2
    ):
        raise ValueError(
            "TXT dataset must contain at least "
            "one feature and one label column."
        )

    X = data[:, :-1]
    y = data[:, -1]

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "TXT features contain NaN/Inf."
        )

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

    raise ValueError(
        f"Unsupported dataset type: {suffix}"
    )


def discover_tasks(
    root_dir: Path,
    synthetic_folder: str,
    real_folder: str,
) -> List[Tuple[str, str, Path]]:
    """
    Discover the exact benchmark formats used by MDL-GBTRSC:
        .arff, .mat, .csv, .txt

    The file-format distinction affects loading only, not the GBSC algorithm.
    """
    root_dir = Path(root_dir)

    synthetic_dir = (
        root_dir / synthetic_folder
    )
    real_dir = root_dir / real_folder

    supported = {
        ".arff",
        ".mat",
        ".csv",
        ".txt",
    }

    tasks: List[
        Tuple[str, str, Path]
    ] = []

    if synthetic_dir.is_dir():
        for path in synthetic_dir.iterdir():
            if (
                path.is_file()
                and path.suffix.lower()
                in supported
            ):
                tasks.append(
                    (
                        "Synthetic1",
                        path.suffix.lower(),
                        path,
                    )
                )

    if real_dir.is_dir():
        for path in real_dir.iterdir():
            if (
                path.is_file()
                and path.suffix.lower()
                in supported
            ):
                tasks.append(
                    (
                        "Real",
                        path.suffix.lower(),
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
    h: np.ndarray,
    color: Sequence,
    title: str = "",
    point_size: int = 50,
    alpha: float = 0.7,
) -> Optional[Tuple[Path, Path]]:
    output_dir = Path(path)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    h = np.asarray(h, dtype=float)
    labels = _canonicalize_labels(color)

    if (
        h.ndim != 2
        or h.shape[0] != labels.size
    ):
        raise ValueError(
            "h must be 2-D and labels must match rows."
        )

    dim = h.shape[1]

    if dim < 2:
        return None

    n_colors = len(COLOR_LIST_50)

    if dim == 2:
        fig = plt.figure(
            figsize=(10, 10)
        )

        for label in np.unique(labels):
            mask = labels == label

            plt.scatter(
                h[mask, 0],
                h[mask, 1],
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
            points = h[mask, :3]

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

    return pdf_path, png_path


# ============================================================================
# CHECKPOINT / SUMMARY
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
    os.replace(tmp, path)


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
            seeds == list(GBSC_SEEDS)
        )

        first = group.iloc[0]
        seed0 = group[
            group["seed"].astype(int)
            == VISUALIZATION_SEED
        ]

        row = {
            "method": "GBSC",
            "suite": suite,
            "dataset": dataset,
            "n_samples": int(
                first["n_samples"]
            ),
            "n_features": int(
                first["n_features"]
            ),
            "K": int(first["K"]),
            "deta": float(
                first["deta"]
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
                group["ARI"].std(ddof=1)
            )
            if len(group) > 1
            else 0.0,
            "ACC_mean": float(
                group["ACC"].mean()
            ),
            "ACC_std": float(
                group["ACC"].std(ddof=1)
            )
            if len(group) > 1
            else 0.0,
            "NMI_mean": float(
                group["NMI"].mean()
            ),
            "NMI_std": float(
                group["NMI"].std(ddof=1)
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
            "n_balls_mean": float(
                group["n_balls"].mean()
            ),
            "n_balls_std": float(
                group["n_balls"].std(
                    ddof=1
                )
            )
            if len(group) > 1
            else 0.0,
            "protocol_version": (
                PROTOCOL_VERSION
            ),
        }

        if not seed0.empty:
            s0 = seed0.iloc[0]
            row.update(
                {
                    "seed0_ARI": float(
                        s0["ARI"]
                    ),
                    "seed0_ACC": float(
                        s0["ACC"]
                    ),
                    "seed0_NMI": float(
                        s0["NMI"]
                    ),
                    "seed0_n_balls": int(
                        s0["n_balls"]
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
                    subset["ARI_mean"].mean()
                ),
                "mean_of_dataset_ACC_means": float(
                    subset["ACC_mean"].mean()
                ),
                "mean_of_dataset_NMI_means": float(
                    subset["NMI_mean"].mean()
                ),
                "mean_runtime_sec": float(
                    subset[
                        "runtime_mean_sec"
                    ].mean()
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
    trials = pd.DataFrame(trial_rows)

    if not trials.empty:
        trials = trials.sort_values(
            ["suite", "dataset", "seed"]
        ).reset_index(drop=True)

    atomic_to_csv(
        trials,
        trials_file,
    )

    dataset_summary = (
        build_dataset_summary(trials)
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
            trials["status"] != "ok"
        ].copy()
    )
    atomic_to_csv(
        failures,
        failures_file,
    )


# ============================================================================
# 20-SEED DATASET RUN
# ============================================================================

def run_one_dataset_20_seeds(
    *,
    suite: str,
    dataset_type: str,
    file_path: Path,
    visualization_dir: Optional[Path],
    deta: float,
) -> List[dict]:
    dataset_name = file_path.stem

    X_raw, y = load_dataset(
        file_path
    )

    raw_y = np.asarray(y).ravel()
    noise_mask = _is_noise_label(
        raw_y
    )

    if np.all(noise_mask):
        raise ValueError(
            "All samples are ground-truth noise."
        )

    n_samples, n_features = X_raw.shape
    K = int(
        len(
            np.unique(
                raw_y[~noise_mask]
            )
        )
    )

    # Preserve the common benchmark preprocessing in GBSC.py.
    X = MinMaxScaler(
        feature_range=(0.0, 1.0)
    ).fit_transform(X_raw)

    rows: List[dict] = []
    seed0_prediction = None

    for seed in GBSC_SEEDS:
        print(
            f"    seed={seed:02d}",
            end="",
        )

        row = {
            "method": "GBSC",
            "suite": suite,
            "dataset": dataset_name,
            "type": dataset_type,
            "path": str(file_path),
            "n_samples": int(
                n_samples
            ),
            "n_features": int(
                n_features
            ),
            "K": K,
            "deta": float(deta),
            "seed": int(seed),
            "protocol_version": (
                PROTOCOL_VERSION
            ),
        }

        try:
            t0 = time.perf_counter()

            y_pred, info = run_gbsc(
                X,
                n_clusters=K,
                deta=deta,
                random_state=seed,
            )

            runtime = (
                time.perf_counter() - t0
            )

            y_pred = (
                _canonicalize_labels(
                    y_pred
                )
            )

            metrics = evaluate_clustering(
                raw_y,
                y_pred,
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
                    "n_balls": int(
                        info["n_balls"]
                    ),
                    "n_ball_clusters": int(
                        info[
                            "n_ball_clusters"
                        ]
                    ),
                    "ARI": metrics["ARI"],
                    "ACC": metrics["ACC"],
                    "NMI": metrics["NMI"],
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
                f" | balls={row['n_balls']}"
                f" ARI={row['ARI']:.4f}"
                f" ACC={row['ACC']:.4f}"
                f" NMI={row['NMI']:.4f}"
                f" time={runtime:.3f}s"
            )

        except Exception as exc:
            row.update(
                {
                    "K_pred": np.nan,
                    "n_balls": np.nan,
                    "n_ball_clusters": np.nan,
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
                f" | ERROR: {row['error']}"
            )

        rows.append(row)

    # Exact seed=0 quantitative prediction reused; no 21st run.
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
                    f"{dataset_name}"
                    f"_GBSC_seed"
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
    deta: float,
    save_visualizations: bool,
    fresh: bool,
    rerun_errors: bool,
) -> pd.DataFrame:
    root_dir = Path(root_dir)
    result_dir = Path(result_dir)

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trials_file = (
        result_dir
        / "gbsc_trials.csv"
    )
    dataset_file = (
        result_dir
        / "gbsc_dataset_mean_std.csv"
    )
    summary_file = (
        result_dir
        / "gbsc_summary.csv"
    )
    failures_file = (
        result_dir
        / "gbsc_failures.csv"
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
            old.to_dict("records")
        )
    else:
        old = pd.DataFrame()
        trial_rows: List[dict] = []

    done = set()

    if not old.empty:
        for (
            suite,
            dataset,
        ), group in old.groupby(
            ["suite", "dataset"]
        ):
            seeds_ok = sorted(
                int(v)
                for v in group.loc[
                    group["status"] == "ok",
                    "seed",
                ]
            )

            complete = (
                seeds_ok
                == list(GBSC_SEEDS)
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
        "GBSC stochastic full benchmark",
        f"Protocol version: "
        f"{PROTOCOL_VERSION}",
        f"Timestamp: "
        f"{pd.Timestamp.now().isoformat()}",
        f"Dataset root: {root_dir}",
        f"Datasets discovered: "
        f"{len(tasks)}",
        "Common preprocessing: feature-wise MinMax",
        (
            "Granular-ball internal representation: "
            "MinMax + PCA(n_components=2, svd_solver='auto')"
        ),
        f"deta: {deta}",
        f"Evaluation seeds: "
        f"{list(GBSC_SEEDS)}",
        f"Independent trials: "
        f"{len(GBSC_SEEDS)}",
        (
            "Per-trial stochastic control: "
            "PCA random_state, SpectralClustering random_state, "
            "NumPy RNG, Python RNG"
        ),
        (
            "Visualization: exact quantitative "
            f"seed={VISUALIZATION_SEED} prediction; no rerun"
        ),
        (
            "Spectral clustering: affinity='precomputed', "
            "assign_labels='discretize'"
        ),
        (
            "Main table: dataset-wise mean ± sample std "
            "over seeds 0-19"
        ),
        (
            "Algorithm source path preserved from uploaded "
            "GBSC.py + GranularBallUCI.py; input formats "
            "extended to .arff/.mat/.csv/.txt only for benchmark coverage"
        ),
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
    ]

    manifest_file.write_text(
        "\n".join(manifest) + "\n",
        encoding="utf-8",
    )

    print(
        f"Datasets: {len(tasks)}"
    )
    print(
        f"Seeds   : {list(GBSC_SEEDS)}"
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
        dataset = file_path.stem
        key = (suite, dataset)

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

            dataset_rows = (
                run_one_dataset_20_seeds(
                    suite=suite,
                    dataset_type=dataset_type,
                    file_path=file_path,
                    visualization_dir=(
                        visualization_dir
                        if use_viz
                        else None
                    ),
                    deta=deta,
                )
            )

        except Exception as exc:
            dataset_rows = [
                {
                    "method": "GBSC",
                    "suite": suite,
                    "dataset": dataset,
                    "type": dataset_type,
                    "path": str(file_path),
                    "deta": float(deta),
                    "seed": int(seed),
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
                for seed in GBSC_SEEDS
            ]

            print(
                "  DATASET ERROR: "
                f"{type(exc).__name__}: {exc}"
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

    return pd.DataFrame(trial_rows)


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run GBSC with seeds 0-19, "
            "report mean±std, and reuse "
            "seed=0 for visualization."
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
        "--deta",
        type=float,
        default=DETA,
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
    args = build_parser().parse_args()

    result_dir = (
        args.result_dir
        if args.result_dir is not None
        else HERE / "GBSC_20seed_Results"
    )

    run_batch_experiments(
        root_dir=args.data_root,
        synthetic_folder="Synthetic1",
        real_folder="Real",
        result_dir=result_dir,
        deta=float(args.deta),
        save_visualizations=(
            not args.no_viz
        ),
        fresh=bool(args.fresh),
        rerun_errors=(
            not args.keep_errors
        ),
    )


if __name__ == "__main__":
    main()
