"""
N-DSC (IEEE TKDE 2025) - standalone pure-Python full-dataset runner.

Paper:
    Direct Spectral Clustering with New Graph Learning for Better Fitting

Released implementation:
    https://github.com/happyduck-313/R-CDC-and-N-DSC

The released experiment uses:
    t = 100
    numIter = 30
    lambda = logspace(-6, 6, 13)

The authors do not provide a single default lambda. Therefore this standalone
runner follows the official parameter protocol and evaluates all 13 lambda
values separately. It NEVER chooses the best lambda using ARI/ACC/NMI.

The implementation follows the released algorithmic path:
    constructW_PKN
      -> bundled legacy FINCH / n2hi initialization
      -> cal_B
      -> optimize_S_fast
      -> solve_F

All datasets receive the same feature-wise Min-Max preprocessing used by the
MDL-GBTRSC comparison protocol.

Default input:
    datasets\\Synthetic1
    datasets\\Real

Output:
    NDSC_Python_Results/
        ndsc_results.csv
        ndsc_summary_by_lambda.csv
        ndsc_failures.csv
        run_manifest.txt

Dependencies:
    numpy pandas scipy scikit-learn psutil
"""

from __future__ import annotations

import math
import io
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.io.arff import loadarff
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, eye as sparse_eye
from scipy.sparse.csgraph import connected_components

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# ============================================================================
# CONFIG
# ============================================================================
DATASET_ROOT = Path(__file__).resolve().parents[4] / "datasets"
RESULT_DIR = None

RUN_REAL = True
RUN_SYNTHETIC = True
RESUME = True
RERUN_ERRORS = True
COMMON_MINMAX = True

# Official released experiment settings.
NDSC_PKN_NEIGHBORS = 100
NDSC_MAX_ITER = 30
# Main-table setting: fixed globally, never selected using labels.
NDSC_MAIN_LAMBDA = 1.0

# Sensitivity-analysis grid from the released experiment script.
NDSC_SENSITIVITY_LAMBDAS = np.logspace(-6.0, 6.0, 13)

# Default True so the sensitivity data are retained in the same experiment.
# Only lambda=1 is used in the main comparison table.
RUN_LAMBDA_SENSITIVITY = True

# Released helper-function stopping settings.
NDSC_S_OPT_MAX_ITER = 100
NDSC_S_OPT_TOL = 1.0e-4
NDSC_F_OPT_MAX_ITER = 50
NDSC_F_OPT_TOL = 1.0e-6
NDSC_OUTER_TOL = 1.0e-6

# Hardware protection only; never changes the algorithm.
ENABLE_MEMORY_GUARD = True
MEMORY_GUARD_FRACTION = 0.70

SUPPORTED_EXTENSIONS = (".mat", ".arff", ".csv", ".txt")
HERE = Path(__file__).resolve().parent
PROTOCOL_VERSION = "NDSC-v3-clean-lambda1-sensitivity"

# ============================================================================
# DATA I/O
# ============================================================================

def _feature_label_candidates_from_mat(data: dict):
    keys = [k for k in data if not k.startswith("__")]

    xkeys = ["Feature", "fea", "X", "data", "features"]
    ykeys = [
        "ClassificationResult", "gnd", "Y", "y",
        "labels", "label", "target", "truth"
    ]

    X = next((np.asarray(data[k]) for k in xkeys if k in data), None)
    y = next((np.asarray(data[k]).ravel() for k in ykeys if k in data), None)

    if X is None:
        mats = [
            np.asarray(data[k]) for k in keys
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
            u = len(np.unique(a))
            if 1 < u < max(100, a.size // 2):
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
    Windows-safe ARFF loader using one dataset-independent decoding policy:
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

    X = (
        df.iloc[:, :-1]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )
    y = df.iloc[:, -1].to_numpy()

    if y.dtype.kind in {"S", "O"}:
        y = np.asarray([
            v.decode("utf-8", errors="replace")
            if isinstance(v, (bytes, bytearray))
            else str(v)
            for v in y
        ])

    if not np.all(np.isfinite(X)):
        raise ValueError(
            f"ARFF feature matrix contains NaN/Inf after {used_encoding} decoding."
        )

    return X, y

def _read_csv_robust(path: Path) -> pd.DataFrame:
    # First try a normal header. If columns become nonnumeric in the feature
    # region, retry as a headerless numeric file.
    df = pd.read_csv(path)

    if df.shape[1] < 2:
        df = pd.read_csv(path, header=None)
        return df

    feat = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    if feat.isna().all(axis=None):
        df = pd.read_csv(path, header=None)

    return df


def load_csv_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = _read_csv_robust(path)
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy()
    return X, y


def load_txt_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    first = ""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                first = s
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
        raise ValueError("TXT must contain features and a label column.")

    return np.asarray(a[:, :-1], dtype=float), np.asarray(a[:, -1]).ravel()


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

    for i, v in enumerate(y):
        if isinstance(v, (bytes, bytearray)):
            v = v.decode("utf-8")

        if isinstance(v, str):
            out[i] = v.strip().lower() in {"noise", "outlier", "-1"}
        else:
            try:
                out[i] = float(v) == -1.0
            except Exception:
                pass

    return out


def canonical_labels(y: Sequence) -> np.ndarray:
    return LabelEncoder().fit_transform(np.asarray(y).ravel())


def clustering_accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    yt = canonical_labels(y_true)
    yp = canonical_labels(y_pred)

    w = np.zeros((yp.max() + 1, yt.max() + 1), dtype=np.int64)
    np.add.at(w, (yp, yt), 1)

    r, c = linear_sum_assignment(-w)
    return float(w[r, c].sum() / len(yt))


def evaluate_clustering(y_true: Sequence, y_pred: Sequence) -> Dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    valid = ~noise_mask(y_true)

    yt = canonical_labels(y_true[valid])
    yp = canonical_labels(y_pred[valid])

    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "ACC": float(clustering_accuracy(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "valid_samples": int(valid.sum()),
        "removed_noise": int((~valid).sum()),
    }


def resolve_root() -> Path:
    candidates = [
        DATASET_ROOT,
        HERE / "Datasets",
        HERE,
    ]

    for p in candidates:
        if (p / "Real").is_dir() or (p / "Synthetic1").is_dir():
            return p

    raise FileNotFoundError(
        "Dataset root not found. Edit DATASET_ROOT at the top of the script."
    )


def discover_tasks(root: Path) -> List[Tuple[str, Path]]:
    tasks: List[Tuple[str, Path]] = []

    suites = []
    if RUN_SYNTHETIC:
        suites.append(("Synthetic1", root / "Synthetic1"))
    if RUN_REAL:
        suites.append(("Real", root / "Real"))

    for suite, folder in suites:
        if not folder.is_dir():
            continue

        for p in sorted(folder.iterdir(), key=lambda q: q.name.lower()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                tasks.append((suite, p))

    return tasks


# ============================================================================
# COMMON PREPROCESSING
# ============================================================================

def common_preprocess(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)

    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix contains NaN or Inf.")

    if COMMON_MINMAX:
        return MinMaxScaler().fit_transform(X)

    return X


# ============================================================================
# HARDWARE MEMORY GUARD
# ============================================================================

class MemoryGuardError(MemoryError):
    pass


def available_memory_bytes() -> Optional[int]:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def estimated_peak_dense_bytes(method: str, n: int) -> int:
    item = np.dtype(np.float64).itemsize

    if method == "N-DSC":
        # D2/A/B/S + optimization work arrays.
        return int(7.0 * n * n * item)

    if method == "SDSGC":
        # distX/W/dual/Z/distF + eigensolver work.
        return int(6.5 * n * n * item)

    # FastSC operates on a sparse 10-NN graph.
    return 0


def enforce_memory_guard(method: str, n: int) -> Tuple[int, Optional[int]]:
    estimated = estimated_peak_dense_bytes(method, n)
    available = available_memory_bytes()

    if (
        ENABLE_MEMORY_GUARD
        and available is not None
        and estimated > MEMORY_GUARD_FRACTION * available
    ):
        raise MemoryGuardError(
            f"{method}: estimated dense working set "
            f"{estimated / 1024**3:.2f} GiB exceeds "
            f"{MEMORY_GUARD_FRACTION:.0%} of available RAM "
            f"({available / 1024**3:.2f} GiB)."
        )

    return estimated, available


# ============================================================================
# COMMON NUMERICAL HELPERS
# ============================================================================

def pairwise_squared_distances(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64, order="C")

    sq = np.einsum("ij,ij->i", X, X)
    D2 = -2.0 * (X @ X.T)
    D2 += sq[:, None]
    D2 += sq[None, :]
    np.maximum(D2, 0.0, out=D2)
    np.fill_diagonal(D2, 0.0)

    return D2


def project_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """
    Exact Euclidean projection:
        min 1/2 ||x-v||^2
        s.t. x >= 0, 1^T x = z

    Mathematically equivalent to EProjSimplex_new.m.
    """
    v = np.asarray(v, dtype=np.float64)

    if v.size == 0:
        return v.copy()

    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, v.size + 1, dtype=np.float64)

    cond = u - cssv / ind > 0

    if not np.any(cond):
        out = np.zeros_like(v)
        out[int(np.argmax(v))] = z
        return out

    rho = np.nonzero(cond)[0][-1]
    theta = cssv[rho] / float(rho + 1)

    return np.maximum(v - theta, 0.0)



# ============================================================================
# N-DSC
# ============================================================================

def ndsc_construct_pkn(X: np.ndarray, k: int) -> np.ndarray:
    """
    Python port of constructW_PKN.m.

    Released code:
        t = 100
        A0 = constructW_PKN(X', t)
        A = (A0 + A0') / 2
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]

    if n < 3:
        raise ValueError("N-DSC PKN construction requires at least 3 samples.")

    # The released t=100 needs t+1 non-self neighbors.
    # For a dataset smaller than 102 points, use the largest feasible t.
    # This is only a feasibility adaptation of the official setting.
    k = min(max(1, int(k)), n - 2)

    D2 = pairwise_squared_distances(X)
    idx = np.argsort(D2, axis=1, kind="mergesort")

    W = np.zeros((n, n), dtype=np.float64)
    eps = np.finfo(float).eps

    for i in range(n):
        ids = idx[i, 1 : k + 2]
        di = D2[i, ids]

        ref = di[k]
        denom = k * ref - float(np.sum(di[:k]))

        W[i, ids] = (ref - di) / (denom + eps)

    return 0.5 * (W + W.T)


def _weak_components(A) -> np.ndarray:
    G = csr_matrix(np.asarray(A) != 0)
    _, labels = connected_components(
        G,
        directed=True,
        connection="weak",
        return_labels=True,
    )
    return np.asarray(labels, dtype=int)


def _finch_clust_rank(
    orig_sim: np.ndarray,
    initial_rank: Optional[np.ndarray] = None,
) -> Tuple[csr_matrix, Optional[np.ndarray], float]:
    """
    Port of FINCH clustRank.m, treating its input as a similarity matrix.
    """
    S = np.asarray(orig_sim, dtype=np.float64)
    n = S.shape[0]

    if initial_rank is None:
        work = S.copy()
        np.fill_diagonal(work, 0.0)

        initial_rank = np.argmax(work, axis=1)
        d = work[np.arange(n), initial_rank]
        min_sim = float(np.min(d))
        orig_out = work
    else:
        initial_rank = np.asarray(initial_rank, dtype=int)
        min_sim = math.inf
        orig_out = None

    rows = np.arange(n)

    # A = sparse(i, first_neighbor, 1) + I
    P = csr_matrix(
        (
            np.ones(n, dtype=float),
            (rows, initial_rank),
        ),
        shape=(n, n),
    )
    P = P + sparse_eye(n, format="csr")

    # A = A*A'; diagonal=0; spones(A)
    A = (P @ P.T).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = 1.0

    return A, orig_out, min_sim


def _finch_get_clust(
    A: csr_matrix,
    orig_dist: Optional[np.ndarray],
    min_sim: float,
) -> np.ndarray:
    G = A.copy().tocsr()

    if math.isfinite(min_sim) and orig_dist is not None and G.nnz:
        coo = G.tocoo()
        keep = orig_dist[coo.row, coo.col] <= min_sim
        G = csr_matrix(
            (
                np.ones(int(np.sum(keep)), dtype=float),
                (coo.row[keep], coo.col[keep]),
            ),
            shape=G.shape,
        )

    _, labels = connected_components(
        G,
        directed=True,
        connection="weak",
        return_labels=True,
    )

    return np.asarray(labels, dtype=int)


def _onehot(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int).ravel()
    k = int(labels.max()) + 1
    H = np.zeros((k, labels.size), dtype=np.float64)
    H[labels, np.arange(labels.size)] = 1.0
    return H


def _finch_get_merge(
    sample_labels: Optional[np.ndarray],
    u: np.ndarray,
    data: np.ndarray,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Port of get_merge.m.

    data is a similarity matrix between the current aggregate units.
    """
    u = np.asarray(u, dtype=int).ravel()

    # Canonicalize current cluster labels.
    _, u = np.unique(u, return_inverse=True)

    H = _onehot(u)
    num_clust = H.shape[0]

    if sample_labels is None:
        new_sample_labels = u.copy()
    else:
        sample_labels = np.asarray(sample_labels, dtype=int).ravel()
        new_sample_labels = u[sample_labels]

    counts = np.sum(H, axis=1)
    denom = counts[:, None] * counts[None, :]

    merged = H @ np.asarray(data, dtype=np.float64) @ H.T
    merged = np.divide(
        merged,
        denom,
        out=np.zeros_like(merged),
        where=denom > 0,
    )

    return new_sample_labels, num_clust, merged


def _finch_top_affinity(
    affinity: csr_matrix,
    orig_sim: np.ndarray,
) -> csr_matrix:
    A = affinity.copy().tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()

    if A.nnz == 0:
        return A

    coo = A.tocoo()
    scores = orig_sim[coo.row, coo.col]
    best = int(np.argmax(scores))

    i = int(coo.row[best])
    j = int(coo.col[best])

    rows = np.asarray([i, j], dtype=int)
    cols = np.asarray([j, i], dtype=int)
    vals = np.ones(2, dtype=float)

    return csr_matrix((vals, (rows, cols)), shape=A.shape)


def _finch_req_numclust(
    labels: np.ndarray,
    data: np.ndarray,
    req_clust: int,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=int).ravel()
    current_k = len(np.unique(labels))

    if current_k < req_clust:
        raise RuntimeError("FINCH partition already has fewer clusters than requested.")

    iterations = current_k - req_clust

    current_labels, _, mat = _finch_get_merge(None, labels, data)

    for _ in range(iterations):
        affinity, orig_sim, _ = _finch_clust_rank(mat, None)

        if orig_sim is None:
            raise RuntimeError("FINCH internal similarity is unavailable.")

        affinity = _finch_top_affinity(affinity, orig_sim)
        u = _finch_get_clust(affinity, None, math.inf)

        current_labels, _, mat = _finch_get_merge(
            current_labels,
            u,
            mat,
        )

    return np.asarray(current_labels, dtype=int)


def ndsc_finch_partitions(
    similarity: np.ndarray,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Exact control-flow port of the FINCH.m bundled in the N-DSC repository.

    Important legacy detail:
    ------------------------
    The bundled MATLAB FINCH initializes:
        min_sim = inf
    and discards the third output of clustRank inside the hierarchy loop.
    Therefore min_sim remains Inf throughout that loop. We preserve this
    behavior rather than substituting the behavior of newer FINCH releases.

    The loop is also controlled by the decrease in cluster count between two
    successive hierarchy levels (exit_clust).
    """
    A, _, _ = _finch_clust_rank(similarity, None)
    first = _finch_get_clust(A, None, math.inf)

    sample_labels, k, mat = _finch_get_merge(
        None,
        first,
        similarity,
    )

    partitions = [sample_labels.copy()]
    counts = [int(k)]

    c_current = sample_labels
    exit_clust = math.inf

    while exit_clust > 1:
        A2, orig2, _ = _finch_clust_rank(mat, None)

        # Legacy FINCH bundled with N-DSC keeps min_sim = Inf.
        u = _finch_get_clust(
            A2,
            orig2,
            math.inf,
        )

        candidate_labels, k2, mat2 = _finch_get_merge(
            c_current,
            u,
            mat,
        )

        k2 = int(k2)

        partitions.append(candidate_labels.copy())
        counts.append(k2)

        exit_clust = counts[-2] - k2

        # Exact legacy behavior: remove the just-added last level only if it
        # reaches one cluster or fails to reduce the number of clusters.
        if k2 == 1 or exit_clust < 1:
            partitions = partitions[:-1]
            counts = counts[:-1]
            break

        c_current = candidate_labels
        mat = mat2

    return partitions, counts

def ndsc_n2hi(
    similarity: np.ndarray,
    c: int,
) -> np.ndarray:
    """
    Port of n2hi.m:
    FINCH hierarchy -> exact-c partition if available -> otherwise refine the
    closest larger FINCH partition to the required c.
    """
    partitions, counts = ndsc_finch_partitions(similarity)

    for part, k in zip(partitions, counts):
        if k == c:
            labels = part
            break
    else:
        larger = [i for i, k in enumerate(counts) if k > c]

        if not larger:
            raise RuntimeError(
                f"FINCH failed to produce a partition with at least {c} clusters."
            )

        idx = larger[-1]
        labels = _finch_req_numclust(
            partitions[idx],
            similarity,
            c,
        )

    labels = np.asarray(labels, dtype=int).ravel()
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def labels_to_indicator(labels: np.ndarray, c: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=int).ravel()
    F = np.zeros((labels.size, c), dtype=np.float64)
    F[np.arange(labels.size), labels] = 1.0
    return F


def ndsc_cal_B(
    F: np.ndarray,
    A: np.ndarray,
    lam: float,
) -> np.ndarray:
    """
    Port of cal_B.m.

    For one-hot F, F'F is diagonal with cluster sizes, so:
        G = F / sqrtm(F'F)
    is exactly column-wise division by sqrt(cluster size).
    """
    counts = np.sum(F, axis=0)
    if np.any(counts <= 0):
        raise RuntimeError("N-DSC encountered an empty cluster.")

    G = F / np.sqrt(counts)[None, :]

    gn = np.sum(G * G, axis=1)
    M2 = gn[:, None] - 2.0 * (G @ G.T) + gn[None, :]
    np.maximum(M2, 0.0, out=M2)

    M = np.sqrt(M2)

    return np.asarray(A, dtype=np.float64) - 0.5 * float(lam) * M


def ndsc_optimize_S_fast(B: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Port of optimize_S_fast.m.
    """
    B = np.asarray(B, dtype=np.float64).copy()
    B_original = B.copy()

    prev = None

    for it in range(NDSC_S_OPT_MAX_ITER):
        S = np.empty_like(B)

        for j in range(B.shape[0]):
            S[j, :] = project_simplex(B[j, :], 1.0)

        B = 0.5 * (S + S.T)

        val = float(np.sum((B - B_original) ** 2))

        if prev is not None and abs(val - prev) < NDSC_S_OPT_TOL:
            return B, it + 1

        prev = val

    return B, NDSC_S_OPT_MAX_ITER


def ndsc_solve_F(
    Kmat: np.ndarray,
    F: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """
    Port of solve_F.m coordinate-descent cluster assignment.
    """
    Kmat = np.asarray(Kmat, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64).copy()

    fKf = np.sum(F * (Kmat @ F), axis=0)
    ff = np.sum(F, axis=0)

    labels = np.argmax(F, axis=1).astype(int)

    obj_prev = float(np.sum(fKf / ff))

    for iteration in range(2, NDSC_F_OPT_MAX_ITER + 1):
        for i in range(F.shape[0]):
            m = int(labels[i])

            if ff[m] == 1:
                continue

            Y_A = F.T @ Kmat[:, i]
            kii = float(Kmat[i, i])

            fKf_s = fKf + 2.0 * Y_A + kii
            fKf_s[m] = fKf[m]

            ff_k = ff + 1.0
            ff_k[m] = ff[m]

            fKf_0 = fKf.copy()
            fKf_0[m] = fKf[m] - 2.0 * Y_A[m] + kii

            ff_0 = ff.copy()
            ff_0[m] = ff[m] - 1.0

            delta = fKf_s / ff_k - fKf_0 / ff_0
            p = int(np.argmax(delta))

            if p != m:
                fKf[m] = fKf_0[m]
                fKf[p] = fKf_s[p]

                ff[m] = ff_0[m]
                ff[p] = ff_k[p]

                F[i, p] = 1.0
                F[i, m] = 0.0

                labels[i] = p

        obj = float(np.sum(fKf / ff))

        if iteration > 2:
            if abs(obj_prev) > np.finfo(float).tiny:
                rel = (obj - obj_prev) / obj_prev
            else:
                rel = obj - obj_prev

            if rel < NDSC_F_OPT_TOL:
                return F, iteration

        obj_prev = obj

    return F, NDSC_F_OPT_MAX_ITER


def ndsc_normalized_laplacian(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    degree = np.sum(W, axis=1)
    degree_safe = degree.copy()
    degree_safe[degree_safe == 0.0] = 1.0

    dinv = 1.0 / np.sqrt(degree_safe)

    normalized_adj = dinv[:, None] * W * dinv[None, :]

    return np.eye(W.shape[0], dtype=float) - normalized_adj


def fit_ndsc(
    X: np.ndarray,
    K: int,
    lam: float,
) -> Tuple[np.ndarray, Dict]:
    n = X.shape[0]

    enforce_memory_guard("N-DSC", n)

    t = min(NDSC_PKN_NEIGHBORS, max(1, n - 2))

    A = ndsc_construct_pkn(X, t)

    init_labels = ndsc_n2hi(A, K)
    F = labels_to_indicator(init_labels, K)

    y_prev = None
    final_S = None
    total_s_iters = 0
    total_f_iters = 0

    for outer in range(NDSC_MAX_ITER):
        B = ndsc_cal_B(F, A, lam)

        S, s_iters = ndsc_optimize_S_fast(B)
        F, f_iters = ndsc_solve_F(S, F)

        total_s_iters += s_iters
        total_f_iters += f_iters

        L = ndsc_normalized_laplacian(S)
        Q = L @ F
        trace_value = float(np.sum(Q * Q))

        objective_monitor = float(np.sum((S - A) ** 2) + trace_value)

        if (
            y_prev is not None
            and abs(objective_monitor - y_prev) < NDSC_OUTER_TOL
        ):
            final_S = S
            outer_iters = outer + 1
            break

        y_prev = objective_monitor
        final_S = S
    else:
        outer_iters = NDSC_MAX_ITER

    pred = np.argmax(F, axis=1).astype(int)

    diag = {
        "lambda": float(lam),
        "pkn_neighbors": int(t),
        "outer_iterations": int(outer_iters),
        "total_S_iterations": int(total_s_iters),
        "total_F_iterations": int(total_f_iters),
        "predicted_K": int(len(np.unique(pred))),
        "graph_nnz": int(np.count_nonzero(final_S)) if final_S is not None else 0,
    }

    return pred, diag





# ============================================================================
# STANDALONE BENCHMARK
# ============================================================================

def _replace_row(
    rows: List[dict],
    row: dict,
    key_cols: Tuple[str, ...],
) -> List[dict]:
    def same_key(old: dict) -> bool:
        return all(str(old.get(c)) == str(row.get(c)) for c in key_cols)

    rows = [old for old in rows if not same_key(old)]
    rows.append(row)
    return rows


def _write_main_outputs(
    rows: List[dict],
    result_file: Path,
    summary_file: Path,
) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        df.to_csv(result_file, index=False)
        pd.DataFrame().to_csv(summary_file, index=False)
        return

    df = df.sort_values(["suite", "dataset"]).reset_index(drop=True)
    df.to_csv(result_file, index=False)

    ok = df[df["status"] == "ok"].copy()
    summary_rows = []

    for suite_name in ("Synthetic1", "Real", "ALL"):
        d = ok if suite_name == "ALL" else ok[ok["suite"] == suite_name]
        if d.empty:
            continue

        summary_rows.append({
            "suite": suite_name,
            "datasets": int(len(d)),
            "lambda": float(NDSC_MAIN_LAMBDA),
            "mean_ARI": float(d["ARI"].mean()),
            "mean_ACC": float(d["ACC"].mean()),
            "mean_NMI": float(d["NMI"].mean()),
            "mean_runtime_sec": float(d["fit_runtime_sec"].mean()),
        })

    pd.DataFrame(summary_rows).to_csv(summary_file, index=False)


def _write_sensitivity_outputs(
    rows: List[dict],
    result_file: Path,
    summary_file: Path,
) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        df.to_csv(result_file, index=False)
        pd.DataFrame().to_csv(summary_file, index=False)
        return

    df = df.sort_values(
        ["suite", "dataset", "lambda"]
    ).reset_index(drop=True)
    df.to_csv(result_file, index=False)

    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        pd.DataFrame().to_csv(summary_file, index=False)
        return

    # These std values describe variation ACROSS DATASETS at a fixed lambda.
    # They are not random-run standard deviations.
    suite_summary = (
        ok.groupby(["lambda", "suite"], as_index=False)
        .agg(
            datasets=("dataset", "count"),
            mean_ARI=("ARI", "mean"),
            std_ARI_across_datasets=("ARI", "std"),
            mean_ACC=("ACC", "mean"),
            std_ACC_across_datasets=("ACC", "std"),
            mean_NMI=("NMI", "mean"),
            std_NMI_across_datasets=("NMI", "std"),
            mean_runtime_sec=("fit_runtime_sec", "mean"),
        )
    )

    all_summary = (
        ok.groupby(["lambda"], as_index=False)
        .agg(
            datasets=("dataset", "count"),
            mean_ARI=("ARI", "mean"),
            std_ARI_across_datasets=("ARI", "std"),
            mean_ACC=("ACC", "mean"),
            std_ACC_across_datasets=("ACC", "std"),
            mean_NMI=("NMI", "mean"),
            std_NMI_across_datasets=("NMI", "std"),
            mean_runtime_sec=("fit_runtime_sec", "mean"),
        )
    )
    all_summary["suite"] = "ALL"

    pd.concat(
        [suite_summary, all_summary],
        ignore_index=True,
    ).to_csv(summary_file, index=False)


def main() -> None:
    root = resolve_root()

    result_dir = (
        Path(RESULT_DIR)
        if RESULT_DIR
        else HERE / "NDSC_Python_Results"
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    # Main-table files: ONLY lambda=1.
    main_result_file = result_dir / "ndsc_main_lambda1_results.csv"
    main_summary_file = result_dir / "ndsc_main_lambda1_summary.csv"

    # Sensitivity files: all 13 lambda values.
    sensitivity_result_file = (
        result_dir / "ndsc_lambda_sensitivity_results.csv"
    )
    sensitivity_summary_file = (
        result_dir / "ndsc_lambda_sensitivity_summary.csv"
    )

    failure_file = result_dir / "ndsc_failures.csv"
    manifest_file = result_dir / "run_manifest.txt"

    tasks = discover_tasks(root)
    if not tasks:
        raise RuntimeError("No datasets discovered.")

    # Sensitivity results are the master checkpoint because lambda=1 is one
    # member of the official grid. The main-table CSV is derived from exactly
    # the same lambda=1 execution; lambda=1 is never run twice.
    if RESUME and sensitivity_result_file.exists():
        old_sensitivity = pd.read_csv(sensitivity_result_file)
        sensitivity_rows = old_sensitivity.to_dict("records")
    else:
        old_sensitivity = pd.DataFrame()
        sensitivity_rows = []

    done = set()
    if not old_sensitivity.empty:
        for _, r in old_sensitivity.iterrows():
            lam = float(r.get("lambda"))
            key = (
                str(r.get("suite")),
                str(r.get("dataset")),
                lam,
            )
            status = str(r.get("status"))
            if status == "ok" or (
                not RERUN_ERRORS and status in {"error", "ME"}
            ):
                done.add(key)

    manifest = [
        "N-DSC standalone pure-Python benchmark",
        f"Protocol version: {PROTOCOL_VERSION}",
        f"Timestamp: {pd.Timestamp.now().isoformat()}",
        f"Dataset root: {root}",
        f"Datasets discovered: {len(tasks)}",
        "Preprocessing: feature-wise MinMax",
        f"PKN neighbors t: {NDSC_PKN_NEIGHBORS}",
        f"Outer iterations: {NDSC_MAX_ITER}",
        f"Main-table lambda: {NDSC_MAIN_LAMBDA}",
        (
            "Sensitivity grid: "
            f"{[float(v) for v in NDSC_SENSITIVITY_LAMBDAS]}"
        ),
        f"Run sensitivity: {RUN_LAMBDA_SENSITIVITY}",
        (
            "Main-table lambda is fixed globally and is never selected "
            "using ground-truth labels."
        ),
        (
            "Sensitivity std columns, when present, measure variation "
            "across datasets at fixed lambda; N-DSC is not treated as "
            "a stochastic 20-run method."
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

    # Default behavior retains the full official lambda grid.
    if RUN_LAMBDA_SENSITIVITY:
        lambdas_to_run = [
            float(v)
            for v in NDSC_SENSITIVITY_LAMBDAS
        ]
    else:
        lambdas_to_run = [float(NDSC_MAIN_LAMBDA)]

    # Sanity check: main lambda must be represented exactly in the sensitivity grid.
    if RUN_LAMBDA_SENSITIVITY and not any(
        np.isclose(lam, NDSC_MAIN_LAMBDA, rtol=0.0, atol=1e-15)
        for lam in lambdas_to_run
    ):
        raise RuntimeError(
            "NDSC_MAIN_LAMBDA must belong to NDSC_SENSITIVITY_LAMBDAS."
        )

    for di, (suite, path) in enumerate(tasks, 1):
        dataset = path.stem
        print(f"\n[{di}/{len(tasks)}] {suite}/{path.name}")

        try:
            Xraw, y = load_dataset(path)
            if Xraw.shape[0] != len(y):
                raise ValueError(
                    f"X/y mismatch: {Xraw.shape[0]} vs {len(y)}"
                )

            valid = ~noise_mask(y)
            if not np.any(valid):
                raise ValueError("All labels are marked as noise.")

            K = int(
                len(np.unique(np.asarray(y).ravel()[valid]))
            )
            X = common_preprocess(Xraw)

            base = {
                "method": "N-DSC",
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
            print(
                f"  DATA ERROR: {type(exc).__name__}: {exc}"
            )

            for lam in lambdas_to_run:
                key = (suite, dataset, float(lam))
                if key in done:
                    continue

                row = {
                    "method": "N-DSC",
                    "suite": suite,
                    "dataset": dataset,
                    "file": str(path),
                    "lambda": float(lam),
                    "is_main_lambda": bool(
                        np.isclose(
                            lam,
                            NDSC_MAIN_LAMBDA,
                            rtol=0.0,
                            atol=1e-15,
                        )
                    ),
                    "protocol_version": PROTOCOL_VERSION,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }

                sensitivity_rows = _replace_row(
                    sensitivity_rows,
                    row,
                    ("suite", "dataset", "lambda"),
                )

            _write_sensitivity_outputs(
                sensitivity_rows,
                sensitivity_result_file,
                sensitivity_summary_file,
            )
            continue

        try:
            est, avail = enforce_memory_guard(
                "N-DSC",
                X.shape[0],
            )
        except MemoryGuardError as exc:
            print(f"  ME: {exc}")

            for lam in lambdas_to_run:
                key = (suite, dataset, float(lam))
                if key in done:
                    continue

                row = {
                    **base,
                    "lambda": float(lam),
                    "is_main_lambda": bool(
                        np.isclose(
                            lam,
                            NDSC_MAIN_LAMBDA,
                            rtol=0.0,
                            atol=1e-15,
                        )
                    ),
                    "status": "ME",
                    "error": str(exc),
                }

                sensitivity_rows = _replace_row(
                    sensitivity_rows,
                    row,
                    ("suite", "dataset", "lambda"),
                )

            _write_sensitivity_outputs(
                sensitivity_rows,
                sensitivity_result_file,
                sensitivity_summary_file,
            )
            continue

        for lam in lambdas_to_run:
            lam = float(lam)
            key = (suite, dataset, lam)

            if key in done:
                print(f"  skip lambda={lam:.0e}")
                continue

            row = dict(base)
            row.update({
                "lambda": lam,
                "is_main_lambda": bool(
                    np.isclose(
                        lam,
                        NDSC_MAIN_LAMBDA,
                        rtol=0.0,
                        atol=1e-15,
                    )
                ),
                "estimated_peak_GiB": est / 1024**3,
                "available_RAM_GiB_at_start": (
                    np.nan
                    if avail is None
                    else avail / 1024**3
                ),
            })

            print(f"  lambda={lam:.0e}")

            try:
                t0 = time.perf_counter()
                pred, diag = fit_ndsc(X, K, lam)
                fit_sec = time.perf_counter() - t0

                row.update(
                    evaluate_clustering(y, pred)
                )
                row["fit_runtime_sec"] = fit_sec
                row["predicted_K"] = int(
                    len(np.unique(pred))
                )

                for k, v in diag.items():
                    row[f"diag_{k}"] = v

                row["status"] = "ok"
                row["error"] = ""

                print(
                    f"    ARI={row['ARI']:.4f} "
                    f"ACC={row['ACC']:.4f} "
                    f"NMI={row['NMI']:.4f} "
                    f"time={fit_sec:.3f}s"
                )

            except MemoryError as exc:
                row["status"] = "ME"
                row["error"] = f"MemoryError: {exc}"
                print(f"    ME: {exc}")

            except Exception as exc:
                row["status"] = "error"
                row["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                row["traceback"] = traceback.format_exc(
                    limit=5
                )
                print(f"    ERROR: {row['error']}")

            sensitivity_rows = _replace_row(
                sensitivity_rows,
                row,
                ("suite", "dataset", "lambda"),
            )

        # Checkpoint once per dataset.
        _write_sensitivity_outputs(
            sensitivity_rows,
            sensitivity_result_file,
            sensitivity_summary_file,
        )

        # Main-table output is always derived strictly from lambda=1.
        sensitivity_df = pd.DataFrame(sensitivity_rows)
        if not sensitivity_df.empty:
            main_df = sensitivity_df[
                np.isclose(
                    sensitivity_df["lambda"].astype(float),
                    float(NDSC_MAIN_LAMBDA),
                    rtol=0.0,
                    atol=1e-15,
                )
            ].copy()

            main_rows = main_df.to_dict("records")
            _write_main_outputs(
                main_rows,
                main_result_file,
                main_summary_file,
            )

            sensitivity_df[
                sensitivity_df["status"] != "ok"
            ].to_csv(
                failure_file,
                index=False,
            )

    # Final regeneration to guarantee consistency.
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    if not sensitivity_df.empty:
        main_df = sensitivity_df[
            np.isclose(
                sensitivity_df["lambda"].astype(float),
                float(NDSC_MAIN_LAMBDA),
                rtol=0.0,
                atol=1e-15,
            )
        ].copy()

        _write_main_outputs(
            main_df.to_dict("records"),
            main_result_file,
            main_summary_file,
        )

        sensitivity_df[
            sensitivity_df["status"] != "ok"
        ].to_csv(
            failure_file,
            index=False,
        )

    print(f"\nMain results       : {main_result_file}")
    print(f"Main summary       : {main_summary_file}")
    print(f"Sensitivity results: {sensitivity_result_file}")
    print(f"Sensitivity summary: {sensitivity_summary_file}")
    print(f"Failures           : {failure_file}")


if __name__ == "__main__":
    main()
