# -*- coding: utf-8 -*-
"""
MDL-GBTRSC R5.10.2 formal-38 / reviewer-complete / single-figure experiment runner
=============================================================

Direct execution (no required command-line arguments):
    python benchmark.py

Default dataset root:
    datasets

Default suites:
    benchmark, ablation, split, k, audit, scaling, runtime, ndsc-sensitivity, visualization, stats

Protocol summary
----------------
1) Benchmark the fixed paper protocol of 18 Real + 20 Synthetic datasets (38 total).
2) MDL-GBTRSC is seed-free and deterministic; clustering quality is evaluated once per dataset.
3) SC-kNN, SC-RBF, GBCT, MDMSC, GBSC, GMM-SC and FastSC use seeds 0..19 with mean +/- sample std.
4) STSC-FK and N-DSC use their supplied deterministic protocols. GBCT uses the supplied source with only its fixed KMeans RNG states externalized.
5) Six-way ablation, screened-vs-exhaustive split search and K-1/K/K+1 diagnostics are retained.
6) Invariant audit covers every discovered dataset.
7) Sample scaling reaches n=200,000 at fixed d=10; dimension scaling reaches d=20,000 at fixed n=2,000; joint scaling grows n and d together up to 100,000 x 1,000.
8) Every Synthetic1 dataset is visualized in its native geometry: 2D as 2D and 3D as 3D; no PCA projection is used for synthetic visualization.
9) N-DSC 13-point lambda sensitivity runs on the same fixed 38 benchmark datasets.
10) Friedman/Nemenyi, Wilcoxon-Holm and six Orange-style CD diagrams are generated from complete cases.
11) Expensive suites use checkpoint files so interrupted runs can continue without recomputing completed work.

The deterministic R5.9 MDL-GBTRSC algorithmic core is unchanged; this version restores the paper benchmark to the fixed 38-dataset protocol while retaining all-Synthetic1 visualization and ultra-scale tests.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import re
import sys
import threading
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralClustering
from sklearn.datasets import make_blobs
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_plot_style as pps

pps.apply_paper_style()
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets"
DEFAULT_OUTPUT_ROOT = HERE / "R5_10_2_Formal38_Reviewer_Results"

FORMAL_REAL = (
    "BTissue", "Iris", "Wine", "Seeds", "Glass", "Thyroid", "Libras",
    "WDBC", "Banknote", "Segment", "Rice", "PageBlocks", "Digits",
    "Landsat", "Isolet", "PenDigits", "Bean", "HTRU2",
)
FORMAL_SYNTHETIC = (
    "zelnik6", "zelnik1", "blobs", "zelnik2", "3-spiral", "db2", "jain",
    "zelnik4", "target", "aggregation", "chainlink", "fourty", "wingnut",
    "N", "A", "complex8", "diamond9", "cure-t2-4k", "banana", "cluto-t8-8k",
)

# Known filename aliases. Matching is normalized and case-insensitive.
REAL_ALIASES = {
    "BTissue": ("btissue", "breasttissue", "breast_tissue"),
    "Iris": ("iris",),
    "Wine": ("wine",),
    "Seeds": ("seeds", "seed"),
    "Glass": ("glass", "Glass Identification"),
    "Thyroid": ("thyroid", "newthyroid", "new_thyroid"),
    "Libras": ("libras", "librasmovement"),
    "WDBC": ("wdbc", "breastcancerwisconsin", "wisconsin"),
    "Banknote": ("banknote", "banknoteauthentication"),
    "Segment": ("segment", "segmentation", "imagesegmentation"),
    "Rice": ("rice",),
    "PageBlocks": ("pageblocks", "page_blocks", "pageblock"),
    "Digits": ("digits", "optdigits", "Optical Recognition of Handwritten Digits"),
    "Landsat": ("landsat", "satimage"),
    "Isolet": ("isolet",),
    "PenDigits": ("pendigits", "pen_digits", "Pen-Based Recognition of Handwritten Digits"),
    "Bean": ("bean", "drybean", "dry_bean"),
    "HTRU2": ("htru2", "htru_2"),
}

SYNTHETIC_ALIASES = {
    "N": ("n", "n_y", "ny"),
    "A": ("a",),
}

SUPPORTED_EXTENSIONS = {".arff", ".mat", ".csv", ".txt"}
STOCHASTIC_METHODS = {"SC-kNN", "SC-RBF", "GBCT", "GBSC", "GMM-SC", "FastSC", "MDMSC"}
DETERMINISTIC_METHODS = {"MDL-GBTRSC", "STSC-FK", "N-DSC"}
BUILTIN_METHODS = (
    "MDL-GBTRSC", "SC-kNN", "SC-RBF", "GBCT", "MDMSC", "GBSC", "GMM-SC",
    "STSC-FK", "N-DSC", "FastSC",
)
FINAL_METHOD_ORDER = (
    "MDL-GBTRSC", "STSC-FK", "N-DSC", "FastSC", "SC-kNN", "SC-RBF",
    "GBCT", "MDMSC", "GBSC", "GMM-SC",
)
SEEDS = tuple(range(20))

# Controlled complexity experiments. These are generated in code and use the
# exact same seed-free deterministic MDL-GBTRSC implementation.
N_SCALING = (
    1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000,
    100_000, 128_000, 160_000, 200_000,
)
D_SCALING = (
    2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000,
    5_000, 10_000, 16_384, 20_000,
)
JOINT_SCALING = (
    (1_000, 10),
    (2_000, 20),
    (4_000, 50),
    (8_000, 100),
    (16_000, 200),
    (32_000, 300),
    (64_000, 500),
    (100_000, 750),
    (100_000, 1_000),
)
SCALING_K = 5
SCALING_D_FIXED = 10
SCALING_N_FIXED = 2_000
SCALING_RANDOM_STATE = 20260904
SCALING_CLUSTER_STD = 1.0
SCALING_CENTER_SEPARATION = 7.5
DEFAULT_RUNTIME_REPEATS = 5

# Every dataset under Synthetic1 is visualized in its native geometry.
# Two-dimensional datasets are shown as 2D scatter plots and three-dimensional
# datasets as native 3D scatter plots. Visualization never changes clustering.
VISUALIZATION_MAX_POINTS = 50000

FIGURE_DPI = 600


def _load_module(name: str, relpath: str):
    path = HERE / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load_module("mdl_gbtrsc", "mdl_gbtrsc.py")
stsc = _load_module("stsc_fk_baseline", "baselines/stsc_fk.py")
fastsc = _load_module("fastsc_baseline", "baselines/fastsc.py")
ndsc = _load_module("ndsc_baseline", "baselines/ndsc.py")
gbsc = _load_module("gbsc_baseline", "baselines/gbsc.py")
gmmsc = _load_module("gmmsc_baseline", "baselines/gmm_sc.py")
scrbf = _load_module("scrbf_baseline", "baselines/sc_rbf.py")
mdmsc = _load_module("mdmsc_baseline", "baselines/mdmsc.py")
gbct = _load_module("gbct_baseline", "baselines/gbct.py")


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def is_noise_label(y: np.ndarray) -> np.ndarray:
    return core._is_noise_label(np.asarray(y).ravel())


def canonical_K(y: np.ndarray) -> int:
    y = np.asarray(y).ravel()
    mask = ~is_noise_label(y)
    if not np.any(mask):
        raise ValueError("All labels are noise labels; K cannot be determined.")
    return int(len(np.unique(y[mask])))


def evaluate(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    return core.evaluate_clustering_performance(np.asarray(y).ravel(), np.asarray(pred).ravel())


def common_preprocess(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return MinMaxScaler(feature_range=(0.0, 1.0)).fit_transform(X)


def load_dataset_compatible(path: Path, suite: str | None = None, dataset: str | None = None):
    """Load benchmark data while preserving the legacy N_y.csv convention.

    The original N_y.csv synthetic file is headerless with labels in column 0
    and features in columns 1:. Dataset A and all other datasets use the frozen
    general loader.
    """
    path = Path(path)
    key = norm_name(dataset if dataset is not None else path.stem)
    stem = norm_name(path.stem)
    legacy_n = key in {"n", "ny"} or stem in {"n", "ny"}
    if (suite in (None, "Synthetic")) and legacy_n and path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, header=None)
        if raw.shape[1] < 2:
            raise ValueError(f"Legacy N CSV must contain label + feature columns: {path}")
        y = raw.iloc[:, 0].to_numpy()
        X = raw.iloc[:, 1:].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        return X, y
    return core.load_dataset(path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _discover_suite_files(root: Path, folder_name: str) -> List[Path]:
    folder = root / folder_name
    if not folder.is_dir():
        return []
    return sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=lambda z: str(z.relative_to(folder)).lower(),
    )


def discover_all(root: Path) -> List[Tuple[str, Path]]:
    """Discover every supported dataset file recursively under Synthetic1/ and Real/."""
    out: List[Tuple[str, Path]] = []
    for suite, folder_name in (("Synthetic", "Synthetic1"), ("Real", "Real")):
        for p in _discover_suite_files(root, folder_name):
            out.append((suite, p))
    return out


def discover_benchmark_datasets(root: Path) -> List[Tuple[str, str, Path]]:
    """Return every discovered dataset with a stable collision-safe dataset id."""
    tasks: List[Tuple[str, str, Path]] = []
    for suite, folder_name in (("Real", "Real"), ("Synthetic", "Synthetic1")):
        folder = root / folder_name
        files = _discover_suite_files(root, folder_name)
        stem_counts: Dict[str, int] = {}
        for p in files:
            key = norm_name(p.stem)
            stem_counts[key] = stem_counts.get(key, 0) + 1
        for p in files:
            if stem_counts.get(norm_name(p.stem), 0) == 1:
                dataset_id = p.stem
            else:
                rel = p.relative_to(folder)
                dataset_id = "__".join(rel.parts)
            tasks.append((suite, dataset_id, p))
    return tasks


def write_discovered_dataset_manifest(root: Path, out: Path) -> pd.DataFrame:
    rows = []
    for suite, dataset, path in discover_benchmark_datasets(root):
        row = {"suite": suite, "dataset": dataset, "path": str(path), "file": path.name, "status": "unread"}
        try:
            X, y = load_dataset_compatible(path, suite=suite, dataset=dataset)
            row.update({"n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "K": canonical_K(y), "status": "readable", "error": ""})
        except Exception as exc:
            row.update({"n_samples": np.nan, "n_features": np.nan, "K": np.nan, "status": "load_error", "error": f"{type(exc).__name__}: {exc}"})
        rows.append(row)
    df = pd.DataFrame(rows)
    atomic_csv(df, out / "discovered_dataset_manifest.csv")
    return df


def _formal_aliases(suite: str, name: str) -> Tuple[str, ...]:
    if suite == "Real":
        aliases = REAL_ALIASES.get(name, (name,))
    else:
        aliases = SYNTHETIC_ALIASES.get(name, (name,))
    return tuple(norm_name(x) for x in aliases)


def resolve_formal_datasets(root: Path, strict: bool = True) -> List[Tuple[str, str, Path]]:
    """Resolve the fixed paper benchmark: 18 Real + 20 Synthetic datasets (38 total)."""
    all_files = discover_all(root)
    by_suite = {"Real": [], "Synthetic": []}
    for suite, p in all_files:
        by_suite[suite].append(p)

    tasks: List[Tuple[str, str, Path]] = []
    missing = []
    for suite, names in (("Real", FORMAL_REAL), ("Synthetic", FORMAL_SYNTHETIC)):
        files = by_suite[suite]
        for formal_name in names:
            aliases = set(_formal_aliases(suite, formal_name))
            exact = [p for p in files if norm_name(p.stem) in aliases]
            if not exact:
                fuzzy = [p for p in files if any(a in norm_name(p.stem) or norm_name(p.stem) in a for a in aliases)]
                exact = fuzzy if len(fuzzy) == 1 else []
            if len(exact) == 1:
                tasks.append((suite, formal_name, exact[0]))
            elif len(exact) > 1:
                raise RuntimeError(f"Ambiguous dataset mapping for {suite}/{formal_name}: {exact}")
            else:
                missing.append(f"{suite}/{formal_name}")
    if strict and missing:
        raise FileNotFoundError(
            "Historical reviewer-diagnostic datasets missing from the dataset root:\n  - "
            + "\n  - ".join(missing)
            + f"\nDataset root: {root}"
        )
    return tasks


@dataclass
class RssMonitor:
    interval: float = 0.02
    baseline_bytes: Optional[int] = None
    peak_bytes: Optional[int] = None
    _stop: Optional[threading.Event] = None
    _thread: Optional[threading.Thread] = None

    def start(self):
        try:
            import psutil
        except Exception:
            return self
        proc = psutil.Process(os.getpid())
        self.baseline_bytes = int(proc.memory_info().rss)
        self.peak_bytes = self.baseline_bytes
        self._stop = threading.Event()

        def sample():
            while not self._stop.is_set():
                try:
                    rss = int(proc.memory_info().rss)
                    if self.peak_bytes is None or rss > self.peak_bytes:
                        self.peak_bytes = rss
                except Exception:
                    pass
                self._stop.wait(self.interval)
            try:
                rss = int(proc.memory_info().rss)
                if self.peak_bytes is None or rss > self.peak_bytes:
                    self.peak_bytes = rss
            except Exception:
                pass

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return self

    @property
    def peak_mb(self) -> float:
        return np.nan if self.peak_bytes is None else float(self.peak_bytes / 2**20)

    @property
    def delta_mb(self) -> float:
        if self.peak_bytes is None or self.baseline_bytes is None:
            return np.nan
        return float(max(0, self.peak_bytes - self.baseline_bytes) / 2**20)


def timed_call(fn: Callable[[], Tuple[np.ndarray, Dict]], with_memory: bool = False):
    mon = RssMonitor().start() if with_memory else None
    t0 = time.perf_counter()
    try:
        pred, diag = fn()
        runtime = time.perf_counter() - t0
        return pred, diag, runtime, mon
    finally:
        if mon is not None:
            mon.stop()


def method_trial(method: str, X_raw: np.ndarray, K: int, seed: int = 0) -> Tuple[np.ndarray, Dict]:
    method = str(method)
    if method == "MDL-GBTRSC":
        model = core.MDLGranularBallTreeRegularizedSpectralClustering(
            n_clusters=K,
            scale_data=True,
            use_subspace_ball=True,
            compute_partition_code=False,
            split_search="screened",
        )
        pred = model.fit_predict(X_raw)
        diag = dict(model.diagnostics_)
        diag["algorithmic_random_seed"] = None
        diag["seed_free"] = True
        return pred, diag

    if method == "GBCT":
        # Preserve the supplied GBCT algorithm. Only its fixed KMeans RNG states
        # are externalized so reviewer-requested repeated trials are meaningful.
        # seed=0 exactly reproduces the original 0/1/5 random-state pattern.
        pred, diag = gbct.run_gbct(X_raw, K, random_state=int(seed))
        return np.asarray(pred), dict(diag)

    X = common_preprocess(X_raw)

    if method == "SC-kNN":
        # User-supplied SC-NN is the SC-kNN baseline.  The original helper
        # exposed n_neighbors=10 but hard-coded 15 inside SpectralClustering.
        # For the formal benchmark we preserve the manuscript protocol k=10
        # and pass the trial seed into the stochastic discretization step.
        n_neighbors = min(10, max(1, X.shape[0] - 1))
        model = SpectralClustering(
            n_clusters=K,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            assign_labels="discretize",
            random_state=int(seed),
        )
        pred = model.fit_predict(X)
        return pred, {"n_neighbors": int(n_neighbors), "random_state": int(seed)}

    if method == "SC-RBF":
        pred = scrbf.run_sc_rbf(X, K, gamma=1.0, random_state=int(seed))
        # Old variants may return only labels; newer may return (labels, diag).
        if isinstance(pred, tuple):
            return np.asarray(pred[0]), dict(pred[1])
        return np.asarray(pred), {"gamma": 1.0, "random_state": int(seed)}

    if method == "GBSC":
        pred, diag = gbsc.run_gbsc(X, K, deta=0.1, random_state=int(seed))
        return pred, diag

    if method == "GMM-SC":
        pred, diag = gmmsc.run_gmm_sc(X, K, tau=0.8, M=250, s=15, random_state=int(seed))
        return pred, diag

    if method == "MDMSC":
        # Preserve the supplied MDMSC algorithm and vary only the KMeans RNG
        # across independent trials. Pairwise-distance construction is part of
        # the timed method call because the supplied implementation requires it.
        dist = mdmsc.squareform(mdmsc.pdist(X, metric="euclidean"))
        pred = mdmsc.MDMSC(
            X, None, K, 4, dist, 1.5, 16, random_state=int(seed)
        )
        return np.asarray(pred), {
            "k": 4,
            "lambda_ratio": 1.5,
            "belta": 16,
            "random_state": int(seed),
            "randomized_component": "KMeans",
        }

    if method == "STSC-FK":
        return stsc.fit_stsc_fk(X, K)

    if method == "N-DSC":
        return ndsc.fit_ndsc(X, K, float(ndsc.NDSC_MAIN_LAMBDA))

    if method == "FastSC":
        return fastsc.fit_fastsc_trial(X, K, int(seed))

    raise KeyError(f"Unknown built-in method: {method}")


def _replace_rows(old: pd.DataFrame, new_rows: List[dict], keys: Sequence[str]) -> pd.DataFrame:
    new = pd.DataFrame(new_rows)
    if old.empty:
        return new
    if new.empty:
        return old
    keyset = {tuple(str(row[k]) for k in keys) for row in new_rows}
    keep = []
    for _, row in old.iterrows():
        key = tuple(str(row.get(k, "")) for k in keys)
        keep.append(key not in keyset)
    return pd.concat([old.loc[keep], new], ignore_index=True)


def run_benchmark(root: Path, out: Path, fresh: bool = False) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    trial_file = out / "benchmark_trials_builtin.csv"
    load_error_file = out / "benchmark_dataset_load_errors.csv"
    old = pd.DataFrame()
    if trial_file.exists() and not fresh:
        with contextlib.suppress(Exception):
            old = pd.read_csv(trial_file)

    tasks = resolve_formal_datasets(root, strict=True)
    methods = list(BUILTIN_METHODS)
    n_real = sum(1 for x in tasks if x[0] == "Real")
    n_syn = sum(1 for x in tasks if x[0] == "Synthetic")
    print(f"Formal benchmark: {len(tasks)} datasets ({n_real} Real + {n_syn} Synthetic) x {len(methods)} methods")

    done = set()
    if not old.empty and {"suite", "dataset", "method", "seed", "status"}.issubset(old.columns):
        ok = old[old["status"] == "ok"]
        done = {(str(r.suite), str(r.dataset), str(r.method), int(r.seed)) for r in ok.itertuples()}

    df = old.copy()
    load_errors = []
    for di, (suite, dataset, path) in enumerate(tasks, 1):
        print(f"\n[{di:03d}/{len(tasks):03d}] {suite}/{dataset} <- {path.name}")
        try:
            X, y = load_dataset_compatible(path, suite=suite, dataset=dataset)
            K = canonical_K(y)
        except Exception as exc:
            err = {"suite": suite, "dataset": dataset, "path": str(path), "status": "load_error",
                   "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)}
            load_errors.append(err)
            atomic_csv(pd.DataFrame(load_errors), load_error_file)
            print(f"  DATASET LOAD ERROR: {err['error']}")
            continue

        for method in methods:
            seeds = SEEDS if method in STOCHASTIC_METHODS else (0,)
            fast_prepared = None
            fast_graph_runtime = None
            X_fast = None
            if method == "FastSC":
                try:
                    X_fast = common_preprocess(X)
                    tprep = time.perf_counter()
                    A_fast, M_fast, reported_graph_runtime = fastsc.prepare_fastsc_operator(X_fast)
                    measured = time.perf_counter() - tprep
                    fast_graph_runtime = float(reported_graph_runtime if np.isfinite(reported_graph_runtime) else measured)
                    fast_prepared = (A_fast, M_fast)
                except Exception as exc:
                    fast_prepared = None
                    print(f"  FastSC graph preparation ERROR: {type(exc).__name__}: {exc}")

            dataset_rows = []
            for seed in seeds:
                key = (suite, dataset, method, int(seed))
                if key in done:
                    print(f"  {method:11s} seed={seed:02d} skip")
                    continue
                row = {
                    "suite": suite, "dataset": dataset, "path": str(path),
                    "method": method, "seed": int(seed), "n_samples": int(X.shape[0]),
                    "n_features": int(X.shape[1]), "K": int(K), "status": "error",
                }
                try:
                    if method == "FastSC":
                        if fast_prepared is None or X_fast is None:
                            raise RuntimeError("FastSC operator preparation failed")
                        A_fast, M_fast = fast_prepared
                        t0 = time.perf_counter()
                        pred, diag = fastsc.fit_fastsc_from_operator(
                            M_fast, n=X_fast.shape[0], K=K, seed=int(seed), graph_nnz=A_fast.nnz
                        )
                        seed_runtime = time.perf_counter() - t0
                        runtime = float(fast_graph_runtime + seed_runtime)
                        diag = dict(diag)
                        diag["graph_runtime_sec"] = float(fast_graph_runtime)
                        diag["seed_runtime_sec"] = float(seed_runtime)
                    else:
                        t0 = time.perf_counter()
                        pred, diag = method_trial(method, X, K, int(seed))
                        runtime = time.perf_counter() - t0
                    met = evaluate(y, pred)
                    row.update({
                        "ARI": met["ARI"], "ACC": met["ACC"], "NMI": met["NMI"],
                        "runtime_sec": float(runtime), "predicted_K": int(len(np.unique(pred))),
                        "status": "ok", "error": "", "diagnostics_json": json.dumps(diag, default=str),
                    })
                    print(f"  {method:11s} seed={seed:02d} ARI={row['ARI']:.4f} NMI={row['NMI']:.4f} t={runtime:.3f}s")
                except Exception as exc:
                    row.update({
                        "ARI": np.nan, "ACC": np.nan, "NMI": np.nan, "runtime_sec": np.nan,
                        "predicted_K": np.nan, "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(limit=6),
                    })
                    print(f"  {method:11s} seed={seed:02d} ERROR {row['error']}")
                dataset_rows.append(row)

            if dataset_rows:
                df = _replace_rows(df, dataset_rows, keys=("suite", "dataset", "method", "seed"))
                atomic_csv(df.sort_values(["suite", "dataset", "method", "seed"]), trial_file)
        del X, y
        gc.collect()

    write_benchmark_summaries(df, out)
    return df


def write_benchmark_summaries(trials: pd.DataFrame, out: Path) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()
    ok = trials[trials["status"] == "ok"].copy()
    rows = []
    for (suite, dataset, method), g in ok.groupby(["suite", "dataset", "method"], sort=False):
        expected = 20 if method in STOCHASTIC_METHODS else 1
        seeds = sorted(set(int(x) for x in g["seed"].tolist()))
        complete = seeds == list(range(20)) if expected == 20 else len(seeds) >= 1
        row = {
            "suite": suite, "dataset": dataset, "method": method,
            "runs": int(len(g)), "expected_runs": expected, "complete": bool(complete),
            "n_samples": int(g["n_samples"].iloc[0]), "n_features": int(g["n_features"].iloc[0]),
            "K": int(g["K"].iloc[0]),
        }
        for metric in ("ARI", "ACC", "NMI", "runtime_sec"):
            vals = g[metric].astype(float)
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_median"] = float(vals.median())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["suite", "dataset", "method"]).reset_index(drop=True)
    atomic_csv(summary, out / "benchmark_dataset_mean_std_builtin.csv")
    return summary


def _save_figure(path_no_ext: Path) -> None:
    """Save the current Matplotlib figure in vector PDF and high-resolution PNG."""
    fig = plt.gcf()
    with contextlib.suppress(Exception):
        fig.tight_layout()
    pps.save_figure(fig, path_no_ext, dpi=FIGURE_DPI)
def plot_ablation(df: pd.DataFrame, out: Path) -> None:
    if df.empty or not {"dataset", "variant", "ARI", "NMI"}.issubset(df.columns):
        return
    # Paper-facing ablation labels must use the method name, not an internal version tag.
    # The replacement also keeps old R5 diagnostic CSVs backward-compatible.
    df = df.copy()
    df["variant"] = df["variant"].astype(str).replace({"R5": "MDL-GBTRSC"})
    fig_dir = out / "figures" / "ablation"
    fig_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        "MDL-GBTRSC", "w/o graph continuity", "w/o leaf scale", "always completed graph",
        "unified global spectral", "always completed + global",
    ]
    present = [v for v in variants if v in set(df["variant"].astype(str))]
    summary_rows = []

    for metric in ("ARI", "NMI"):
        stats = df.groupby("variant")[metric].agg(["mean", "std", "count"]).reindex(present)
        for variant, row in stats.iterrows():
            summary_rows.append({
                "metric": metric, "variant": variant, "mean": float(row["mean"]),
                "std": float(row["std"]) if np.isfinite(row["std"]) else 0.0,
                "datasets": int(row["count"]),
            })

        # Horizontal point-range plot: compact and readable with long ablation names.
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        y = np.arange(len(stats))[::-1]
        for yi, (variant, row) in zip(y, stats.iterrows()):
            is_full = str(variant) == "MDL-GBTRSC"
            color = pps.COLORS["primary"] if is_full else pps.COLORS["gray"]
            ax.errorbar(
                float(row["mean"]), yi,
                xerr=0.0 if not np.isfinite(row["std"]) else float(row["std"]),
                fmt="o", ms=6.2 if is_full else 5.1, color=color, ecolor=pps.lighten(color, 0.35),
                elinewidth=1.5, capsize=3.0, zorder=3,
            )
        ax.set_yticks(y, labels=present)
        ax.set_xlabel(f"Mean {metric} ± SD")
        lo = float(np.nanmin(stats["mean"] - stats["std"].fillna(0)))
        hi = float(np.nanmax(stats["mean"] + stats["std"].fillna(0)))
        pad = max(0.02, 0.06 * max(hi - lo, 0.05))
        ax.set_xlim(max(-0.02, lo - pad), min(1.02, hi + pad))
        pps.polish_axes(ax, grid_axis="x")
        pps.save_figure(fig, fig_dir / f"ablation_mean_{metric.lower()}", dpi=FIGURE_DPI)

        # Dataset-matched degradation relative to the full model: lollipop design.
        piv = df.pivot_table(index="dataset", columns="variant", values=metric, aggfunc="first")
        if "MDL-GBTRSC" in piv.columns:
            deltas = {}
            for v in present:
                if v == "MDL-GBTRSC" or v not in piv.columns:
                    continue
                z = (piv[v] - piv["MDL-GBTRSC"]).dropna()
                if len(z):
                    deltas[v] = (float(z.mean()), float(z.std(ddof=1)) if len(z) > 1 else 0.0, len(z))
            if deltas:
                names = list(deltas)
                vals = np.asarray([deltas[v][0] for v in names], dtype=float)
                errs = np.asarray([deltas[v][1] for v in names], dtype=float)
                yy = np.arange(len(names))[::-1]
                fig, ax = plt.subplots(figsize=(7.2, 3.8))
                ax.axvline(0.0, color=pps.COLORS["dark"], linewidth=0.8, zorder=1)
                for yi, value, err in zip(yy, vals, errs):
                    color = pps.COLORS["vermillion"] if value < 0 else pps.COLORS["teal"]
                    ax.hlines(yi, min(0.0, value), max(0.0, value), color=pps.lighten(color, 0.35), linewidth=2.5, zorder=2)
                    ax.errorbar(value, yi, xerr=err, fmt="o", ms=5.3, color=color,
                                ecolor=pps.lighten(color, 0.25), capsize=3, elinewidth=1.2, zorder=3)
                ax.set_yticks(yy, labels=names)
                ax.set_xlabel(f"Δ{metric} relative to full MDL-GBTRSC")
                pps.polish_axes(ax, grid_axis="x")
                pps.save_figure(fig, fig_dir / f"ablation_delta_{metric.lower()}", dpi=FIGURE_DPI)

    atomic_csv(pd.DataFrame(summary_rows), fig_dir / "ablation_aggregate_summary.csv")
def plot_split_search(df: pd.DataFrame, out: Path) -> None:
    """Reviewer-facing split-search evidence: full table + one single speedup figure."""
    required = {"dataset", "variant", "runtime_sec", "full_split_evals"}
    if df.empty or not required.issubset(df.columns):
        return
    fig_dir = out / "figures" / "split_search"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, g in df.groupby("dataset"):
        a = g[g["variant"].astype(str) == "screened"]
        b = g[g["variant"].astype(str) == "exhaustive"]
        if a.empty or b.empty:
            continue
        ts = float(a["runtime_sec"].iloc[0]); te = float(b["runtime_sec"].iloc[0])
        es = float(a["full_split_evals"].iloc[0]); ee = float(b["full_split_evals"].iloc[0])
        agreement = np.nan
        if "screened_exhaustive_partition_ARI" in g.columns:
            vals = pd.to_numeric(g["screened_exhaustive_partition_ARI"], errors="coerce").dropna()
            if len(vals): agreement = float(vals.iloc[0])
        rows.append({
            "dataset": dataset,
            "screened_runtime_sec": ts, "exhaustive_runtime_sec": te,
            "speedup_exhaustive_over_screened": te / ts if ts > 0 else np.nan,
            "screened_full_split_evals": es, "exhaustive_full_split_evals": ee,
            "evaluation_reduction": 1.0 - es / ee if ee > 0 else np.nan,
            "partition_ARI": agreement,
        })
    z = pd.DataFrame(rows)
    if z.empty:
        return
    atomic_csv(z, fig_dir / "split_search_paired_summary.csv")

    zz = z.sort_values("speedup_exhaustive_over_screened", ascending=True).reset_index(drop=True)
    yy = np.arange(len(zz))
    fig, ax = plt.subplots(figsize=(6.9, max(3.25, 0.42 * len(zz) + 1.25)))
    ax.axvline(1.0, color=pps.COLORS["dark"], linewidth=0.8, linestyle="--", alpha=0.75)
    for yi, value in zip(yy, zz.speedup_exhaustive_over_screened.to_numpy(float)):
        ax.hlines(yi, 1.0, value, color=pps.lighten(pps.COLORS["teal"], 0.40), linewidth=2.0)
        ax.scatter(value, yi, color=pps.COLORS["teal"], s=38, edgecolors="white", linewidths=0.45, zorder=3)
    ax.set_yticks(yy, labels=zz.dataset.astype(str))
    ax.set_xlabel("Runtime speedup")
    pps.polish_axes(ax, grid_axis="x")
    pps.save_figure(fig, fig_dir / "split_search_speedup", dpi=FIGURE_DPI)

def plot_k_sensitivity(df: pd.DataFrame, out: Path) -> None:
    if df.empty or not {"dataset", "delta_K", "ARI", "NMI"}.issubset(df.columns):
        return
    fig_dir = out / "figures" / "k_sensitivity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for metric in ("ARI", "NMI"):
        agg = df.groupby("delta_K")[metric].agg(["mean", "std", "count"]).sort_index()
        for dk, row in agg.iterrows():
            summary_rows.append({"metric": metric, "delta_K": int(dk), "mean": float(row["mean"]),
                                 "std": float(row["std"]) if np.isfinite(row["std"]) else 0.0,
                                 "datasets": int(row["count"])})
    atomic_csv(pd.DataFrame(summary_rows), fig_dir / "k_sensitivity_aggregate_summary.csv")

    metric = "ARI"
    fig, ax = plt.subplots(figsize=(6.25, 3.95))
    for _, g in df.groupby("dataset"):
        g = g.sort_values("delta_K")
        ax.plot(g["delta_K"], g[metric], marker="o", markersize=2.6, linewidth=0.75,
                color=pps.COLORS["mid"], alpha=0.45, zorder=1)
    agg = df.groupby("delta_K")[metric].agg(["mean", "std", "count"]).sort_index()
    x = agg.index.to_numpy(float); mean = agg["mean"].to_numpy(float); std = agg["std"].fillna(0).to_numpy(float)
    ax.fill_between(x, np.clip(mean-std,0,1), np.clip(mean+std,0,1),
                    color=pps.lighten(pps.COLORS["primary"],0.72), alpha=0.72, linewidth=0)
    ax.plot(x, mean, marker="D", markersize=5.5, linewidth=2.2, color=pps.COLORS["primary"], zorder=3)
    ax.axvline(0, color=pps.COLORS["dark"], linewidth=0.75, linestyle="--", alpha=0.7)
    ax.set_xticks([-1,0,1], ["K−1","K","K+1"])
    ax.set_ylabel("ARI")
    ax.set_xlabel("Number of clusters used for repartitioning")
    ax.set_ylim(-0.02,1.02)
    pps.polish_axes(ax, grid_axis="y")
    pps.save_figure(fig, fig_dir / "k_sensitivity_ari", dpi=FIGURE_DPI)

def run_ablation_split_k(root: Path, out: Path, suites: Sequence[str]) -> None:
    diag_out = out / "revision_diagnostics"
    diag_out.mkdir(parents=True, exist_ok=True)
    if "ablation" in suites:
        print("\nRunning reviewer-complete full-38 six-way ablation...")
        import ablation as ablation_full38
        ablation_full38.run_ablation_standalone(root, out / "ablation", fresh=False, scope="all", allow_missing=False)
    if "split" in suites:
        print("\nRunning screened-vs-exhaustive split diagnostic...")
        f = diag_out / "revision_split.csv"
        df = core.run_revision_split(root, f)
        plot_split_search(df, out)
    if "k" in suites:
        print("\nRunning reviewer-complete formal-38 K sensitivity diagnostic...")
        import diagnostics as reviewer_diag
        reviewer_diag.run_k_sensitivity_full38(root, out, fresh=False)


def graph_invariants(A) -> Dict[str, object]:
    if A is None:
        return {"present": False}
    if not issparse(A):
        A = np.asarray(A)
        diag = np.diag(A)
        symmetry_error = float(np.max(np.abs(A - A.T))) if A.size else 0.0
        values = A.ravel()
    else:
        A = A.tocsr()
        diag = A.diagonal()
        diff = (A - A.T).tocsr()
        symmetry_error = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
        values = A.data
    return {
        "present": True,
        "symmetry_error": symmetry_error,
        "zero_diagonal": bool(np.allclose(diag, 0.0, atol=1e-12, rtol=0.0)),
        "finite": bool(np.all(np.isfinite(values))),
        "nonnegative": bool(np.all(values >= -1e-14)),
    }


def audit_model(model, X_raw: np.ndarray) -> Dict[str, object]:
    Xw = np.asarray(model.X_)
    n = Xw.shape[0]
    leaves = list(model.leaf_nodes_)
    coverage = np.concatenate([np.asarray(b.indices, dtype=int) for b in leaves]) if leaves else np.array([], dtype=int)
    exact_coverage = bool(len(coverage) == n and np.array_equal(np.sort(coverage), np.arange(n)))
    unique_coverage = bool(len(np.unique(coverage)) == n)
    assignment_ok = bool(model.sample_to_ball_ is not None and len(model.sample_to_ball_) == n)
    if assignment_ok:
        for bi, b in enumerate(leaves):
            if not np.all(np.asarray(model.sample_to_ball_)[b.indices] == bi):
                assignment_ok = False
                break

    center_err = 0.0
    radius_err = 0.0
    for b in leaves:
        Xi = Xw[np.asarray(b.indices, dtype=int)]
        c = Xi.mean(axis=0)
        center_err = max(center_err, float(np.max(np.abs(np.asarray(b.center) - c))))
        # Match the core definition sqrt(max(max squared distance, EPS)).
        sq = np.einsum("ij,ij->i", Xi - c, Xi - c)
        r = float(math.sqrt(max(float(np.max(sq)), core.EPS))) if len(Xi) else 0.0
        radius_err = max(radius_err, abs(float(b.radius) - r))

    g = graph_invariants(model.graph_)
    bg = graph_invariants(model.base_graph_)
    rg = graph_invariants(model.reciprocal_graph_)
    cg = graph_invariants(model.completed_graph_)
    sample_graph = model.diagnostics_.get("sample_graph", {})
    mode = str(sample_graph.get("mode", ""))
    partition_mode = str(model.diagnostics_.get("partition_mode", ""))

    knn_nonself = True
    if model._knn_ind_ is not None:
        inds = np.asarray(model._knn_ind_)
        if inds.ndim == 2 and inds.shape[0] == n:
            knn_nonself = bool(all(i not in set(map(int, inds[i].tolist())) for i in range(n)))

    selected_graph_matches_mode = False
    if mode.startswith("reciprocal") and model.reciprocal_graph_ is not None:
        diff = (model.graph_ - model.reciprocal_graph_).tocsr()
        selected_graph_matches_mode = bool(diff.nnz == 0 or np.max(np.abs(diff.data)) <= 1e-12)
    elif mode.startswith("completed") and model.completed_graph_ is not None:
        diff = (model.graph_ - model.completed_graph_).tocsr()
        selected_graph_matches_mode = bool(diff.nnz == 0 or np.max(np.abs(diff.data)) <= 1e-12)
    graph_mode_consistent = bool(mode != "" and partition_mode != "" and selected_graph_matches_mode)

    checks = {
        "exact_leaf_coverage": exact_coverage,
        "unique_leaf_coverage": unique_coverage,
        "sample_to_ball_consistent": assignment_ok,
        "center_max_abs_error": center_err,
        "center_is_arithmetic_mean": bool(center_err <= 1e-10),
        "radius_max_abs_error": radius_err,
        "radius_is_max_distance": bool(radius_err <= 1e-10),
        "graph_symmetry_error": g.get("symmetry_error", np.nan),
        "graph_symmetric": bool(g.get("symmetry_error", np.inf) <= 1e-10),
        "graph_zero_diagonal": bool(g.get("zero_diagonal", False)),
        "graph_finite": bool(g.get("finite", False)),
        "graph_nonnegative": bool(g.get("nonnegative", False)),
        "base_graph_symmetric": bool(bg.get("symmetry_error", np.inf) <= 1e-10),
        "reciprocal_graph_symmetric": bool(rg.get("symmetry_error", np.inf) <= 1e-10),
        "completed_graph_symmetric": bool(cg.get("symmetry_error", np.inf) <= 1e-10),
        "knn_neighbors_exclude_self": knn_nonself,
        "selected_graph_matches_recorded_mode": selected_graph_matches_mode,
        "selected_graph_mode": mode,
        "partition_mode": partition_mode,
        "graph_partition_mode_recorded": graph_mode_consistent,
    }
    bool_checks = [v for k, v in checks.items() if isinstance(v, (bool, np.bool_))]
    checks["all_boolean_invariants_pass"] = bool(all(bool_checks))
    return checks


def run_audit(root: Path, out: Path, fresh: bool = False) -> pd.DataFrame:
    audit_dir = out / "invariant_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    file = audit_dir / "mdl_gbtrsc_all_dataset_invariant_audit.csv"
    old = pd.DataFrame()
    if file.exists() and not fresh:
        with contextlib.suppress(Exception): old = pd.read_csv(file)
    done = set(old.loc[old.get("status", pd.Series(dtype=str)) == "ok", "path"].astype(str)) if not old.empty and "path" in old else set()
    df = old.copy()
    tasks = discover_all(root)
    print(f"\nInvariant audit on {len(tasks)} discoverable datasets")
    for i, (suite, path) in enumerate(tasks, 1):
        if str(path) in done:
            continue
        row = {"suite": suite, "dataset": path.stem, "path": str(path), "status": "error"}
        try:
            X, y = load_dataset_compatible(path, suite=suite, dataset=dataset)
            K = canonical_K(y)
            model = core.MDLGranularBallTreeRegularizedSpectralClustering(K)
            t0 = time.perf_counter(); model.fit(X); runtime = time.perf_counter() - t0
            row.update({"n_samples": X.shape[0], "n_features": X.shape[1], "K": K, "runtime_sec": runtime})
            row.update(audit_model(model, X))
            row.update({"status": "ok", "error": ""})
            print(f"  [{i:03d}/{len(tasks):03d}] {path.name}: pass={row['all_boolean_invariants_pass']}")
        except Exception as exc:
            row.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)})
            print(f"  [{i:03d}/{len(tasks):03d}] {path.name}: ERROR {row['error']}")
        df = _replace_rows(df, [row], keys=("path",))
        atomic_csv(df.sort_values(["suite", "dataset"]), file)
    return df


def deterministic_scaling_centers(K: int, d: int, separation: float = SCALING_CENTER_SEPARATION) -> np.ndarray:
    """Construct deterministic K Gaussian centers whose geometry remains comparable as d grows.

    The regular-polygon cosine/sine coordinates are repeated across dimensions. Hence
    between-cluster separation and the norm of isotropic within-cluster noise both grow
    on the order of sqrt(d). Increasing d therefore changes computational dimensionality
    without merely appending uninformative noise coordinates that progressively destroy
    cluster separability.
    """
    K = int(K); d = int(d)
    if K < 2 or d < 1:
        raise ValueError("K must be >=2 and d must be >=1")
    angles = 2.0 * np.pi * np.arange(K, dtype=np.float64) / float(K)
    c = float(separation) * np.cos(angles)
    ss = float(separation) * np.sin(angles)
    centers = np.empty((K, d), dtype=np.float64)
    for j in range(d):
        centers[:, j] = c if j % 2 == 0 else ss
    centers -= centers.mean(axis=0, keepdims=True)
    return centers


def synthetic_scale_data(n: int, d: int, K: int = SCALING_K) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate one reproducible controlled Gaussian-cluster scaling dataset."""
    t0 = time.perf_counter()
    centers = deterministic_scaling_centers(K, d)
    X, y = make_blobs(
        n_samples=int(n), centers=centers,
        cluster_std=float(SCALING_CLUSTER_STD),
        random_state=int(SCALING_RANDOM_STATE), shuffle=True,
    )
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), float(time.perf_counter() - t0)


def _canonical_partition_hash(labels: np.ndarray) -> str:
    labels = np.asarray(labels).ravel()
    mapping = {}
    next_id = 0
    canon = np.empty(labels.size, dtype=np.int64)
    for i, lab in enumerate(labels.tolist()):
        key = int(lab) if isinstance(lab, (int, np.integer)) else str(lab)
        if key not in mapping:
            mapping[key] = next_id; next_id += 1
        canon[i] = mapping[key]
    return hashlib.sha256(canon.tobytes()).hexdigest()


def one_mdl_profile(X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    K = int(len(np.unique(y)))
    mon = RssMonitor().start()
    t0 = time.perf_counter()
    model = core.MDLGranularBallTreeRegularizedSpectralClustering(K)
    pred = model.fit_predict(X)
    runtime = time.perf_counter() - t0
    mon.stop()
    met = evaluate(y, pred)
    n = int(X.shape[0])
    n_leaf = float(model.diagnostics_.get("n_leaf_balls", np.nan))
    graph_nnz = int(model.graph_.nnz) if model.graph_ is not None else 0
    return {
        "runtime_sec": float(runtime),
        "peak_rss_mb": mon.peak_mb,
        "peak_rss_delta_mb": mon.delta_mb,
        "ARI": met["ARI"], "ACC": met["ACC"], "NMI": met["NMI"],
        "n_leaf_balls": n_leaf,
        "ball_compression_ratio": float(n_leaf / n) if np.isfinite(n_leaf) and n > 0 else np.nan,
        "graph_order": model.diagnostics_.get("sample_graph", {}).get("graph_order", np.nan),
        "graph_nnz": graph_nnz,
        "graph_nnz_per_sample": float(graph_nnz / n) if n > 0 else np.nan,
        "graph_density": float(graph_nnz / (n * n)) if n > 0 else np.nan,
        "partition_hash": _canonical_partition_hash(pred),
    }


def _iter_scaling_experiments(max_n: Optional[int], max_d: Optional[int], max_joint_cells: Optional[int]):
    for n in N_SCALING:
        if max_n is None or n <= max_n:
            yield "n", int(n), int(SCALING_D_FIXED)
    for d in D_SCALING:
        if max_d is None or d <= max_d:
            yield "d", int(SCALING_N_FIXED), int(d)
    for n, d in JOINT_SCALING:
        if max_n is not None and n > max_n: continue
        if max_d is not None and d > max_d: continue
        if max_joint_cells is not None and n * d > max_joint_cells: continue
        yield "joint", int(n), int(d)


def _scaling_sample_std(series: pd.Series) -> float:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    return float(np.std(x, ddof=1)) if x.size >= 2 else 0.0


def _loglog_slope(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[mask]; y = y[mask]
    if x.size < 3: return np.nan, np.nan
    lx = np.log(x); ly = np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2)); ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    return float(slope), (np.nan if ss_tot <= 0 else float(1.0 - ss_res / ss_tot))


def _write_scaling_exponents(summary: pd.DataFrame, scale_dir: Path) -> pd.DataFrame:
    rows = []
    for axis in ("n", "d", "joint"):
        z = summary[summary.axis == axis].copy()
        if z.empty: continue
        if axis == "n": xname, x = "n", z.n.to_numpy(float)
        elif axis == "d": xname, x = "d", z.d.to_numpy(float)
        else: xname, x = "n*d", z.input_elements.to_numpy(float)
        for metric in ("runtime_mean", "peak_rss_delta_mb_mean", "n_leaf_balls_mean", "graph_nnz_mean"):
            slope, r2 = _loglog_slope(x, z[metric].to_numpy(float))
            rows.append({"axis": axis, "x_variable": xname, "response": metric,
                         "empirical_loglog_slope": slope, "R2_loglog": r2,
                         "n_scale_points": int(len(z))})
    df = pd.DataFrame(rows)
    atomic_csv(df, scale_dir / "empirical_scaling_exponents.csv")
    return df


def run_scaling(out: Path, repeats: int = 3, max_n: Optional[int] = None,
                max_d: Optional[int] = None, max_joint_cells: Optional[int] = None,
                fresh: bool = False) -> pd.DataFrame:
    """Run n-, d-, and joint-scaling with point-level checkpointing."""
    scale_dir = out / "scaling"; scale_dir.mkdir(parents=True, exist_ok=True)
    trial_file = scale_dir / "scaling_trials.csv"
    old = pd.DataFrame()
    if trial_file.exists() and not fresh:
        with contextlib.suppress(Exception): old = pd.read_csv(trial_file)
    done = set()
    if not old.empty and {"axis", "n", "d", "repeat", "status"}.issubset(old.columns):
        ok0 = old[old.status == "ok"]
        done = {(str(r.axis), int(r.n), int(r.d), int(r.repeat)) for r in ok0.itertuples()}
    df = old.copy()
    experiments = list(_iter_scaling_experiments(max_n, max_d, max_joint_cells))
    print(f"\nControlled scalability: {len(experiments)} scale points x {repeats} repeats")
    for pi, (axis, n, d) in enumerate(experiments, 1):
        missing = [r for r in range(repeats) if (axis, n, d, r) not in done]
        if not missing:
            print(f"  [{pi:02d}/{len(experiments):02d}] {axis}: n={n:,}, d={d:,} already complete")
            continue
        input_mb = n * d * np.dtype(np.float64).itemsize / 2**20
        print(f"\n  [{pi:02d}/{len(experiments):02d}] {axis}: n={n:,}, d={d:,}, raw-X≈{input_mb:,.1f} MiB")
        try:
            X, y, generation_sec = synthetic_scale_data(n, d)
        except Exception as exc:
            for r in missing:
                row = {"axis": axis, "n": n, "d": d, "K": SCALING_K, "repeat": r,
                       "status": "error", "stage": "data_generation", "input_elements": int(n*d),
                       "input_float64_mb": float(input_mb), "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc(limit=8)}
                df = _replace_rows(df, [row], keys=("axis","n","d","repeat"))
                atomic_csv(df, trial_file)
            gc.collect(); continue
        for r in missing:
            row = {"axis": axis, "n": n, "d": d, "K": SCALING_K, "repeat": r,
                   "status": "error", "stage": "algorithm", "input_elements": int(n*d),
                   "input_float64_mb": float(X.nbytes/2**20), "data_generation_sec": float(generation_sec)}
            try:
                row.update(one_mdl_profile(X, y)); row.update({"status":"ok", "stage":"complete", "error":""})
            except Exception as exc:
                row.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=8)})
            df = _replace_rows(df, [row], keys=("axis","n","d","repeat"))
            atomic_csv(df.sort_values(["axis","n","d","repeat"]), trial_file)
            print(f"    rep={r}: {row['status']} | t={row.get('runtime_sec',np.nan):.3f}s | "
                  f"ΔRSS={row.get('peak_rss_delta_mb',np.nan):.1f}MB | ARI={row.get('ARI',np.nan):.4f} | "
                  f"m*/n={row.get('ball_compression_ratio',np.nan):.4g}")
        del X, y; gc.collect()
    if df.empty: return df
    ok = df[df.status == "ok"].copy()
    if ok.empty: return df
    summary = ok.groupby(["axis","n","d","K"], as_index=False).agg(
        repeats_completed=("repeat","count"),
        runtime_mean=("runtime_sec","mean"), runtime_std=("runtime_sec",_scaling_sample_std),
        runtime_median=("runtime_sec","median"),
        peak_rss_mb_mean=("peak_rss_mb","mean"),
        peak_rss_delta_mb_mean=("peak_rss_delta_mb","mean"),
        peak_rss_delta_mb_std=("peak_rss_delta_mb",_scaling_sample_std),
        ARI_mean=("ARI","mean"), ARI_std=("ARI",_scaling_sample_std),
        ACC_mean=("ACC","mean"), ACC_std=("ACC",_scaling_sample_std),
        NMI_mean=("NMI","mean"), NMI_std=("NMI",_scaling_sample_std),
        n_leaf_balls_mean=("n_leaf_balls","mean"),
        ball_compression_ratio_mean=("ball_compression_ratio","mean"),
        graph_nnz_mean=("graph_nnz","mean"),
        graph_nnz_per_sample_mean=("graph_nnz_per_sample","mean"),
        graph_density_mean=("graph_density","mean"),
        unique_partition_hashes=("partition_hash","nunique"),
        input_float64_mb=("input_float64_mb","mean"),
        data_generation_sec=("data_generation_sec","mean"),
    )
    summary["input_elements"] = summary.n.astype(np.int64) * summary.d.astype(np.int64)
    summary["deterministic_partition"] = summary.unique_partition_hashes == 1
    atomic_csv(summary.sort_values(["axis","n","d"]), scale_dir / "scaling_summary.csv")
    _write_scaling_exponents(summary, scale_dir)
    plot_scaling(summary, out)
    return df


def _plot_scaling_line_band(x, y, err, xlabel, ylabel, stem, color, marker="o", logy=False):
    fig, ax = plt.subplots(figsize=(6.25, 4.05))
    y = np.asarray(y,float); err = np.nan_to_num(np.asarray(err,float), nan=0.0)
    lo, hi = y-err, y+err
    if logy: lo = np.maximum(lo, np.finfo(float).tiny)
    ax.fill_between(x, lo, hi, color=pps.lighten(color,0.74), alpha=0.82, linewidth=0)
    ax.plot(x, y, color=color, marker=marker, linewidth=2.0, markersize=5.0)
    ax.set_xscale("log")
    if logy and np.all(y>0): ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); pps.polish_axes(ax, grid_axis="both")
    pps.save_figure(fig, stem, dpi=FIGURE_DPI)


def plot_scaling(summary: pd.DataFrame, out: Path) -> None:
    """Create only reviewer-essential single figures: runtime and peak memory."""
    fig_dir = out / "figures" / "scalability"; fig_dir.mkdir(parents=True, exist_ok=True)
    for axis in ("n", "d", "joint"):
        z = summary[summary.axis == axis].copy()
        if z.empty:
            continue
        if axis == "n":
            z=z.sort_values("n"); x=z.n.to_numpy(float); xlabel="Number of samples"; prefix="n_scaling"
        elif axis == "d":
            z=z.sort_values("d"); x=z.d.to_numpy(float); xlabel="Feature dimension"; prefix="d_scaling"
        else:
            z=z.sort_values("input_elements"); x=z.input_elements.to_numpy(float); xlabel="Input matrix size"; prefix="joint_scaling"
        _plot_scaling_line_band(x,z.runtime_mean,z.runtime_std,xlabel,"Runtime (s)",fig_dir/f"{prefix}_runtime",pps.COLORS["primary"],"o",True)
        _plot_scaling_line_band(x,z.peak_rss_delta_mb_mean,z.peak_rss_delta_mb_std,xlabel,"Peak RSS increase (MB)",fig_dir/f"{prefix}_memory",pps.COLORS["secondary"],"s",False)


def run_repeated_runtime(root: Path, out: Path, repeats: int = DEFAULT_RUNTIME_REPEATS, fresh: bool = False) -> pd.DataFrame:
    rt_dir = out / "repeated_runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)
    trial_file = rt_dir / "runtime_trials.csv"
    tasks = [t for t in resolve_formal_datasets(root, strict=True) if t[0] == "Real"]
    old = pd.DataFrame()
    if trial_file.exists() and not fresh:
        with contextlib.suppress(Exception): old = pd.read_csv(trial_file)
    rows = old.to_dict("records") if not old.empty else []
    done = set()
    if not old.empty and {"dataset", "repeat", "status"}.issubset(old.columns):
        ok0 = old[old.status == "ok"]
        done = {(str(r.dataset), int(r.repeat)) for r in ok0.itertuples()}
    print(f"\nRepeated MDL-GBTRSC runtime: formal {len(tasks)} real datasets x {repeats} runs")
    for i, (suite, dataset, path) in enumerate(tasks, 1):
        missing = [r for r in range(repeats) if (dataset, r) not in done]
        if not missing:
            print(f"  [{i:03d}/{len(tasks):03d}] {dataset}: all repeats complete")
            continue
        try:
            X, y = load_dataset_compatible(path, suite=suite, dataset=dataset); K = canonical_K(y)
        except Exception as exc:
            print(f"  [{i:03d}/{len(tasks):03d}] {dataset}: LOAD ERROR {type(exc).__name__}: {exc}")
            continue
        for r in missing:
            row = {"suite": suite, "dataset": dataset, "path": str(path), "repeat": r,
                   "n_samples": X.shape[0], "n_features": X.shape[1], "K": K, "status": "error"}
            try:
                mon = RssMonitor().start(); t0 = time.perf_counter()
                model = core.MDLGranularBallTreeRegularizedSpectralClustering(K); pred = model.fit_predict(X)
                runtime = time.perf_counter() - t0; mon.stop(); met = evaluate(y, pred)
                pred_canonical = core._relabel(np.asarray(pred, dtype=int))
                label_hash = hashlib.sha256(pred_canonical.astype(np.int64, copy=False).tobytes()).hexdigest()
                row.update({"runtime_sec": runtime, "peak_rss_mb": mon.peak_mb, "peak_rss_delta_mb": mon.delta_mb,
                            "ARI": met["ARI"], "NMI": met["NMI"], "label_hash": label_hash,
                            "seed_free": bool(model.diagnostics_.get("deterministic_partition", False)), "status": "ok", "error": ""})
            except Exception as exc:
                row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)})
            rows = _replace_rows(pd.DataFrame(rows), [row], keys=("dataset", "repeat")).to_dict("records")
            print(f"  [{i:03d}/{len(tasks):03d}] {dataset} rep={r} status={row['status']} t={row.get('runtime_sec', np.nan):.3f}s")
            atomic_csv(pd.DataFrame(rows), trial_file)
        del X, y
        gc.collect()
    df = pd.DataFrame(rows)
    ok = df[df.status == "ok"] if not df.empty else df
    if not ok.empty:
        summary = ok.groupby(["suite", "dataset", "n_samples", "n_features", "K"], as_index=False).agg(
            runtime_mean=("runtime_sec", "mean"), runtime_std=("runtime_sec", "std"), runtime_median=("runtime_sec", "median"),
            runtime_min=("runtime_sec", "min"), runtime_max=("runtime_sec", "max"),
            peak_rss_delta_mb_mean=("peak_rss_delta_mb", "mean"), peak_rss_delta_mb_max=("peak_rss_delta_mb", "max"),
            unique_label_hashes=("label_hash", "nunique"),
        )
        summary["deterministic_labels"] = summary["unique_label_hashes"].eq(1)
        atomic_csv(summary, rt_dir / "runtime_mean_std.csv")
        fig_dir = out / "figures" / "runtime"; fig_dir.mkdir(parents=True, exist_ok=True)
        zz = summary.sort_values("runtime_mean", ascending=True).reset_index(drop=True)
        yy = np.arange(len(zz))
        fig, ax = plt.subplots(figsize=(7.4, max(4.2, 0.30 * len(zz) + 1.5)))
        ax.errorbar(zz.runtime_mean, yy, xerr=zz.runtime_std.fillna(0), fmt="o",
                    color=pps.COLORS["primary"], ecolor=pps.lighten(pps.COLORS["primary"], 0.45),
                    capsize=2.5, elinewidth=1.2, markersize=5.2)
        if np.all(zz.runtime_mean.to_numpy(float) > 0): ax.set_xscale("log")
        ax.set_yticks(yy, labels=zz.dataset.astype(str))
        ax.set_xlabel("Runtime (s, mean ± SD)")
        pps.polish_axes(ax, grid_axis="x")
        pps.save_figure(fig, fig_dir / "mdl_gbtrsc_repeated_runtime_real", dpi=FIGURE_DPI)
    return df


def plot_ndsc_sensitivity(df: pd.DataFrame, out: Path) -> None:
    if df.empty or not {"suite", "lambda", "ARI", "NMI", "status"}.issubset(df.columns):
        return
    d = df[df["status"].astype(str) == "ok"].copy()
    if d.empty:
        return
    fig_dir = out / "figures" / "ndsc_sensitivity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    suite_styles = {
        "Real": (pps.COLORS["primary"], "o"),
        "Synthetic": (pps.COLORS["secondary"], "s"),
    }
    for metric in ("ARI", "NMI"):
        fig, ax = plt.subplots(figsize=(6.7, 4.15))
        for suite in ("Real", "Synthetic"):
            g = d[d["suite"] == suite]
            if g.empty:
                continue
            agg = g.groupby("lambda")[metric].agg(["mean", "std", "count"]).sort_index()
            x = np.log10(agg.index.to_numpy(float))
            mean = agg["mean"].to_numpy(float)
            std = agg["std"].fillna(0).to_numpy(float)
            color, marker = suite_styles[suite]
            ax.fill_between(x, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1),
                            color=pps.lighten(color, 0.76), alpha=0.85, linewidth=0)
            ax.plot(x, mean, marker=marker, color=color, linewidth=2.0, label=suite)
            for lam, row in agg.iterrows():
                rows.append({"suite": suite, "metric": metric, "lambda": float(lam),
                             "log10_lambda": float(np.log10(lam)), "mean": float(row["mean"]),
                             "std": float(row["std"]) if np.isfinite(row["std"]) else 0.0,
                             "datasets": int(row["count"])})
        ax.axvline(0.0, linestyle="--", linewidth=1.0, color=pps.COLORS["dark"], alpha=0.75)
        ax.text(0.08, 0.04, r"Main setting: $\lambda=1$", transform=ax.get_xaxis_transform(),
                fontsize=8.4, color=pps.COLORS["dark"])
        ax.set_xlabel(r"$\log_{10}(\lambda)$")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="best", ncol=2)
        pps.polish_axes(ax, grid_axis="y")
        pps.save_figure(fig, fig_dir / f"ndsc_lambda_sensitivity_{metric.lower()}", dpi=FIGURE_DPI)
    atomic_csv(pd.DataFrame(rows), fig_dir / "ndsc_lambda_sensitivity_aggregate_summary.csv")
def run_ndsc_sensitivity(root: Path, out: Path, fresh: bool = False) -> pd.DataFrame:
    sens_dir = out / "ndsc_lambda_sensitivity"; sens_dir.mkdir(parents=True, exist_ok=True)
    file = sens_dir / "ndsc_lambda_sensitivity_trials.csv"
    old = pd.DataFrame()
    if file.exists() and not fresh:
        with contextlib.suppress(Exception): old = pd.read_csv(file)
    if not old.empty and "lambda" in old.columns:
        old["lambda_key"] = old["lambda"].astype(float).map(lambda v: f"{v:.12g}")
    rows = old.to_dict("records") if not old.empty else []
    done = set()
    if not old.empty and {"suite", "dataset", "lambda_key", "status"}.issubset(old.columns):
        ok0 = old[old.status == "ok"]
        done = {(str(row["suite"]), str(row["dataset"]), str(row["lambda_key"])) for _, row in ok0.iterrows()}
    tasks = resolve_formal_datasets(root, strict=True)
    lambdas = [float(v) for v in ndsc.NDSC_SENSITIVITY_LAMBDAS]
    print(f"\nN-DSC lambda sensitivity: formal {len(tasks)} datasets x {len(lambdas)} lambdas")
    for di, (suite, dataset, path) in enumerate(tasks, 1):
        missing = [lam for lam in lambdas if (suite, dataset, f"{float(lam):.12g}") not in done]
        if not missing:
            print(f"  [{di:03d}/{len(tasks):03d}] {dataset}: complete")
            continue
        try:
            X_raw, y = load_dataset_compatible(path, suite=suite, dataset=dataset); X = common_preprocess(X_raw); K = canonical_K(y)
        except Exception as exc:
            print(f"  [{di:03d}/{len(tasks):03d}] {dataset}: LOAD ERROR {type(exc).__name__}: {exc}")
            continue
        for lam in missing:
            lam_key = f"{float(lam):.12g}"
            row = {"suite": suite, "dataset": dataset, "path": str(path), "lambda": lam, "lambda_key": lam_key, "K": K, "status": "error"}
            try:
                t0 = time.perf_counter(); pred, diag = ndsc.fit_ndsc(X, K, lam); runtime = time.perf_counter() - t0
                met = evaluate(y, pred); row.update({"ARI": met["ARI"], "ACC": met["ACC"], "NMI": met["NMI"],
                    "runtime_sec": runtime, "status": "ok", "error": "", "diagnostics_json": json.dumps(diag, default=str)})
            except Exception as exc:
                row.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)})
            rows = _replace_rows(pd.DataFrame(rows), [row], keys=("suite", "dataset", "lambda_key")).to_dict("records")
            atomic_csv(pd.DataFrame(rows), file)
        print(f"  [{di:03d}/{len(tasks):03d}] {dataset}")
        del X_raw, X, y
        gc.collect()
    df = pd.DataFrame(rows)
    plot_ndsc_sensitivity(df, out)
    return df


def _canonical_plot_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).ravel()
    return LabelEncoder().fit_transform(y)


def _align_pred_labels_for_visualization(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Align predicted cluster IDs to truth IDs for color consistency only."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    tvals = np.unique(yt); pvals = np.unique(yp)
    if len(tvals) == 0 or len(pvals) == 0:
        return yp.copy()
    w = np.zeros((len(pvals), len(tvals)), dtype=np.int64)
    p_index = {v: i for i, v in enumerate(pvals)}
    t_index = {v: i for i, v in enumerate(tvals)}
    for a, b in zip(yp, yt):
        w[p_index[a], t_index[b]] += 1
    rr, cc = linear_sum_assignment(w.max() - w)
    mapping = {int(pvals[r]): int(tvals[c]) for r, c in zip(rr, cc)}
    next_label = int(tvals.max()) + 1
    out = np.empty_like(yp)
    for i, v in enumerate(yp):
        iv = int(v)
        if iv not in mapping:
            mapping[iv] = next_label; next_label += 1
        out[i] = mapping[iv]
    return out


def _safe_figure_stem(name: str) -> str:
    z = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return z or "dataset"


def _deterministic_plot_indices(labels: np.ndarray, max_points: Optional[int]) -> np.ndarray:
    labels = np.asarray(labels).ravel()
    n = len(labels)
    if max_points is None or max_points <= 0 or n <= max_points:
        return np.arange(n, dtype=int)
    uniq, counts = np.unique(labels, return_counts=True)
    chosen = []
    remaining = int(max_points)
    remaining_n = int(n)
    for j, (u, count) in enumerate(zip(uniq, counts)):
        idx = np.flatnonzero(labels == u)
        if j == len(uniq) - 1:
            take = min(len(idx), remaining)
        else:
            take = max(1, int(round(remaining * len(idx) / max(remaining_n, 1))))
            take = min(take, len(idx), remaining)
        if take >= len(idx): chosen.append(idx)
        elif take > 0:
            pos = np.linspace(0, len(idx) - 1, num=take, dtype=int)
            chosen.append(idx[pos])
        remaining -= take
        remaining_n -= int(count)
    if not chosen:
        return np.arange(min(n, int(max_points)), dtype=int)
    out_idx = np.unique(np.concatenate(chosen))
    if len(out_idx) > max_points:
        out_idx = out_idx[np.linspace(0, len(out_idx) - 1, num=int(max_points), dtype=int)]
    return np.sort(out_idx.astype(int))


def _scatter_2d(ax, Z: np.ndarray, labels: np.ndarray, colors: Sequence[str], marker_size: float) -> None:
    for lab in np.unique(labels):
        m = labels == lab
        ax.scatter(Z[m, 0], Z[m, 1], s=marker_size, color=colors[int(lab) % len(colors)],
                   alpha=0.82, linewidths=0, rasterized=(len(Z) > 10000))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")


def _set_3d_limits_and_aspect(ax, Z: np.ndarray) -> None:
    mins = Z.min(axis=0); maxs = Z.max(axis=0)
    center = 0.5 * (mins + maxs); span = np.maximum(maxs - mins, 1e-12)
    half = 0.52 * float(np.max(span))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    with contextlib.suppress(Exception): ax.set_box_aspect((1, 1, 1))


def _scatter_3d(ax, Z: np.ndarray, labels: np.ndarray, colors: Sequence[str], marker_size: float) -> None:
    for lab in np.unique(labels):
        m = labels == lab
        ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=marker_size,
                   color=colors[int(lab) % len(colors)], alpha=0.82,
                   linewidths=0, depthshade=False, rasterized=(len(Z) > 12000))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False)
    ax.view_init(elev=24, azim=38)
    _set_3d_limits_and_aspect(ax, Z)
    for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
        with contextlib.suppress(Exception): axis_obj.pane.set_alpha(0.0)


def run_visualization(root: Path, out: Path, max_points: Optional[int] = VISUALIZATION_MAX_POINTS, fresh: bool = False) -> pd.DataFrame:
    fig_dir = out / "figures" / "visualization"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary_file = fig_dir / "visualization_summary.csv"
    old = pd.DataFrame()
    if summary_file.exists() and not fresh:
        with contextlib.suppress(Exception): old = pd.read_csv(summary_file)
    rows = old.to_dict("records") if not old.empty else []
    done = set()
    if not old.empty and {"dataset", "status", "figure_pdf", "figure_png"}.issubset(old.columns):
        for r in old[old.status == "ok"].itertuples():
            if Path(str(r.figure_pdf)).is_file() and Path(str(r.figure_png)).is_file(): done.add(str(r.dataset))
    tasks = [t for t in discover_benchmark_datasets(root) if t[0] == "Synthetic"]
    print(f"\nVisualizing every Synthetic1 dataset in native 2D/3D: {len(tasks)} datasets")
    for i, (_, name, path) in enumerate(tasks, 1):
        if name in done:
            print(f"  [{i:03d}/{len(tasks):03d}] {name}: skip existing figure")
            continue
        row = {"dataset": name, "path": str(path), "status": "error"}
        try:
            X, y = load_dataset_compatible(path, suite="Synthetic", dataset=name)
            if X.shape[1] not in (2, 3):
                raise ValueError(f"Synthetic visualization expects 2D or 3D data, got d={X.shape[1]} for {name}.")
            K = canonical_K(y)
            t0 = time.perf_counter()
            pred, diag = method_trial("MDL-GBTRSC", X, K)
            runtime = time.perf_counter() - t0
            met = evaluate(y, pred)
            yt = _canonical_plot_labels(y)
            yp_raw = _canonical_plot_labels(pred)
            yp = _align_pred_labels_for_visualization(yt, yp_raw)
            idx = _deterministic_plot_indices(yt, max_points)
            Z = common_preprocess(np.asarray(X, dtype=float))[idx]
            yt_plot, yp_plot = yt[idx], yp[idx]
            k_color = max(int(yt_plot.max(initial=0)), int(yp_plot.max(initial=0))) + 1
            colors = pps.class_colors(k_color)
            marker_size = max(2.0, min(18.0, 52000.0 / max(len(idx), 1)))
            stem_base = _safe_figure_stem(name) + "_groundtruth_vs_mdl_gbtrsc"

            dim_tag = "2d" if X.shape[1] == 2 else "3d"
            stems = {}
            for view_name, labels_plot in (("groundtruth", yt_plot), ("mdl_gbtrsc", yp_plot)):
                if X.shape[1] == 2:
                    fig, ax = plt.subplots(figsize=(3.55, 3.35))
                    _scatter_2d(ax, Z, labels_plot, colors, marker_size)
                else:
                    fig = plt.figure(figsize=(3.8, 3.55))
                    ax = fig.add_subplot(111, projection="3d")
                    _scatter_3d(ax, Z, labels_plot, colors, marker_size)
                stem = f"{_safe_figure_stem(name)}_{view_name}_{dim_tag}"
                pps.save_figure(fig, fig_dir / stem, dpi=FIGURE_DPI)
                stems[view_name] = stem
            row.update({"n_samples": len(X), "n_features": X.shape[1], "K": K,
                        "visualized_points": int(len(idx)), "projection": f"native {X.shape[1]}D",
                        "ARI": met["ARI"], "ACC": met["ACC"], "NMI": met["NMI"],
                        "runtime_sec": runtime,
                        "figure_pdf": str(fig_dir / f"{stems['mdl_gbtrsc']}.pdf"),
                        "figure_png": str(fig_dir / f"{stems['mdl_gbtrsc']}.png"),
                        "groundtruth_pdf": str(fig_dir / f"{stems['groundtruth']}.pdf"),
                        "groundtruth_png": str(fig_dir / f"{stems['groundtruth']}.png"),
                        "status": "ok", "error": ""})
        except Exception as exc:
            row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=6)})
        rows = _replace_rows(pd.DataFrame(rows), [row], keys=("dataset",)).to_dict("records")
        atomic_csv(pd.DataFrame(rows), summary_file)
        print(f"  [{i:03d}/{len(tasks):03d}] {name}: {row['status']}")
        gc.collect()
    return pd.DataFrame(rows)
def complete_case_matrix(summary: pd.DataFrame, suite: str, metric: str, methods: Sequence[str]) -> Tuple[pd.DataFrame, List[str]]:
    d = summary[summary["suite"] == suite].copy()
    # Use only protocol-complete method/dataset results in inferential statistics.
    # A stochastic baseline enters the matrix only after all 20 prescribed seeds
    # have completed successfully for that dataset.
    if "complete" in d.columns:
        d = d[d["complete"].astype(bool)]
    value_col = f"{metric}_mean"
    if value_col not in d.columns: return pd.DataFrame(), []
    d = d[d.method.isin(methods)]
    piv = d.pivot_table(index="dataset", columns="method", values=value_col, aggfunc="first")
    present_methods = [m for m in methods if m in piv.columns]
    piv = piv[present_methods].dropna(axis=0, how="any")
    return piv, present_methods


def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float); m = len(p)
    order = np.argsort(p); adjusted_sorted = np.empty(m, dtype=float); running = 0.0
    for j, idx in enumerate(order):
        val = min(1.0, (m - j) * p[idx]); running = max(running, val); adjusted_sorted[j] = running
    out = np.empty(m, dtype=float)
    for j, idx in enumerate(order): out[idx] = adjusted_sorted[j]
    return out


def import_orange_cd_tools():
    """Return Orange CD utilities when Orange3 is available, otherwise (None, None)."""
    try:
        from Orange.evaluation.scoring import compute_CD, graph_ranks
        return compute_CD, graph_ranks
    except Exception:
        return None, None


def _fallback_cd_value(num_methods: int, num_datasets: int, alpha: float = 0.05) -> float:
    q_alpha = float(studentized_range.ppf(1.0 - alpha, num_methods, np.inf) / math.sqrt(2.0))
    return q_alpha * math.sqrt(num_methods * (num_methods + 1) / (6.0 * num_datasets))


def _maximal_nonsignificant_intervals(ranks: np.ndarray, cd: float) -> List[Tuple[int, int]]:
    """Maximal contiguous groups on sorted ranks whose extreme difference <= CD."""
    groups: List[Tuple[int, int]] = []
    n = len(ranks)
    for i in range(n):
        j = i
        while j + 1 < n and ranks[j + 1] - ranks[i] <= cd + 1e-12:
            j += 1
        if j > i:
            groups.append((i, j))
    maximal = []
    for g in groups:
        if not any(h != g and h[0] <= g[0] and h[1] >= g[1] for h in groups):
            maximal.append(g)
    return maximal


def _draw_builtin_cd_diagram(average_ranks: pd.Series, num_datasets: int, output_stem: Path, alpha: float = 0.05) -> float:
    """Dependency-free Orange-like CD diagram used only when Orange3 is unavailable."""
    sr = average_ranks.sort_values()
    names = list(sr.index)
    ranks = sr.to_numpy(float)
    k = len(ranks)
    cd = _fallback_cd_value(k, int(num_datasets), alpha=alpha)
    groups = _maximal_nonsignificant_intervals(ranks, cd)

    fig, ax = plt.subplots(figsize=(9.2, max(3.2, 0.32 * k + 1.5)))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-0.2, 1.65 + 0.10 * max(0, len(groups) - 1))
    ax.axis("off")
    y_axis = 1.10
    ax.plot([1, k], [y_axis, y_axis], linewidth=1.2, color=pps.COLORS["dark"])
    for r in range(1, k + 1):
        ax.plot([r, r], [y_axis - 0.035, y_axis + 0.035], linewidth=1.0, color=pps.COLORS["dark"])
        ax.text(r, y_axis + 0.08, str(r), ha="center", va="bottom", fontsize=9)

    # CD bar at upper left.
    x0 = 1.0
    x1 = min(float(k), x0 + cd)
    y_cd = y_axis + 0.35
    ax.plot([x0, x1], [y_cd, y_cd], linewidth=2.0, color=pps.COLORS["primary"])
    ax.plot([x0, x0], [y_cd - 0.035, y_cd + 0.035], linewidth=1.2, color=pps.COLORS["primary"])
    ax.plot([x1, x1], [y_cd - 0.035, y_cd + 0.035], linewidth=1.2, color=pps.COLORS["primary"])
    ax.text((x0 + x1) / 2, y_cd + 0.06, f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=9)

    # Algorithm labels split across left/right margins to reduce overlap.
    mid = (k + 1) / 2.0
    left = [(n, r) for n, r in zip(names, ranks) if r <= mid]
    right = [(n, r) for n, r in zip(names, ranks) if r > mid]
    label_step = 0.105
    for idx, (name, r) in enumerate(left):
        y = 0.88 - idx * label_step
        c = pps.method_color(name)
        ax.plot([r, r, 0.62], [y_axis, y, y], linewidth=0.9, color=c)
        ax.text(0.58, y, f"{name}  {r:.2f}", ha="right", va="center", fontsize=8.7, color=pps.COLORS["dark"])
    for idx, (name, r) in enumerate(reversed(right)):
        y = 0.88 - idx * label_step
        c = pps.method_color(name)
        ax.plot([r, r, k + 0.38], [y_axis, y, y], linewidth=0.9, color=c)
        ax.text(k + 0.42, y, f"{r:.2f}  {name}", ha="left", va="center", fontsize=8.7, color=pps.COLORS["dark"])

    # Horizontal bars denote maximal groups not separated by more than the CD.
    for level, (i, j) in enumerate(groups):
        y = y_axis - 0.10 - 0.065 * level
        ax.plot([ranks[i], ranks[j]], [y, y], linewidth=3.0, solid_capstyle="butt", color=pps.COLORS["dark"])

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.savefig(output_stem.with_suffix(".png"), dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return cd


def draw_orange_cd_diagram(
    average_ranks: pd.Series,
    num_datasets: int,
    output_stem: Path,
    *,
    alpha: str = "0.05",
    width: float = 7.5,
    textspace: float = 1.5,
) -> Tuple[float, str]:
    """Draw a Nemenyi CD diagram; prefer Orange, fall back to built-in rendering."""
    average_ranks = average_ranks.sort_values()
    compute_CD, graph_ranks = import_orange_cd_tools()
    if compute_CD is None or graph_ranks is None:
        cd = _draw_builtin_cd_diagram(average_ranks, num_datasets, output_stem, alpha=float(alpha))
        return cd, "builtin-orange-like"

    names = list(average_ranks.index)
    ranks = np.asarray(average_ranks.values, dtype=float)
    cd = float(compute_CD(ranks, int(num_datasets), alpha=alpha, test="nemenyi"))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.2, 3.2))
    graph_ranks(ranks, names, cd=cd, width=width, textspace=textspace, reverse=False)
    plt.savefig(output_stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.savefig(output_stem.with_suffix(".png"), dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    return cd, "Orange3"


def run_statistics(summary: pd.DataFrame, out: Path, alpha: float = 0.05, draw_cd: bool = True) -> None:
    stats_dir = out / "statistics"; stats_dir.mkdir(parents=True, exist_ok=True)
    methods = [m for m in FINAL_METHOD_ORDER if m in set(summary.get("method", []))]
    fr_rows, rank_rows, wil_rows, cd_rows = [], [], [], []
    for suite in ("Real", "Synthetic"):
        for metric in ("ARI", "ACC", "NMI"):
            piv, ms = complete_case_matrix(summary, suite, metric, methods)
            if len(ms) < 2 or len(piv) < 2: continue
            # Larger score is better -> rank negative score ascending.
            ranks = np.vstack([rankdata(-row, method="average") for row in piv.to_numpy(float)])
            avg = ranks.mean(axis=0); N, k = piv.shape
            if k >= 3:
                stat, p_f = friedmanchisquare(*[piv[m].to_numpy(float) for m in ms])
            else:
                stat, p_f = np.nan, np.nan
            se = math.sqrt(k * (k + 1) / (6.0 * N))
            q_alpha = float(studentized_range.ppf(1.0 - alpha, k, np.inf) / math.sqrt(2.0)) if k > 1 else np.nan
            cd = q_alpha * se if k > 1 else np.nan
            fr_rows.append({"suite": suite, "metric": metric, "datasets_complete": N, "methods": k,
                            "friedman_statistic": stat, "friedman_p": p_f, "nemenyi_alpha": alpha,
                            "nemenyi_q_alpha": q_alpha, "critical_difference": cd,
                            "complete_datasets": ";".join(map(str, piv.index))})
            for m, r in zip(ms, avg): rank_rows.append({"suite": suite, "metric": metric, "method": m, "average_rank": float(r), "N": N, "k": k})

            if "MDL-GBTRSC" in ms:
                raw_ps = []; comparisons = []
                ours = piv["MDL-GBTRSC"].to_numpy(float)
                for m in ms:
                    if m == "MDL-GBTRSC": continue
                    other = piv[m].to_numpy(float); diff = ours - other
                    try:
                        if np.allclose(diff, 0.0): w_stat, p_w = 0.0, 1.0
                        else: w_stat, p_w = wilcoxon(ours, other, alternative="two-sided", zero_method="wilcox")
                    except Exception: w_stat, p_w = np.nan, np.nan
                    raw_ps.append(float(p_w)); comparisons.append((m, float(w_stat), float(p_w), float(np.mean(diff)), int(np.sum(diff > 0)), int(np.sum(diff < 0))))
                adj = holm_adjust([1.0 if not np.isfinite(p) else p for p in raw_ps])
                for comp, p_adj in zip(comparisons, adj):
                    m, w_stat, p_w, md, wins, losses = comp
                    wil_rows.append({"suite": suite, "metric": metric, "reference": "MDL-GBTRSC", "competitor": m,
                                     "N": N, "wilcoxon_statistic": w_stat, "p_raw": p_w, "p_holm": p_adj,
                                     "reject_holm_0.05": bool(p_adj < alpha), "mean_score_difference": md,
                                     "wins": wins, "losses": losses, "ties": int(N - wins - losses)})

            if draw_cd and metric == "ARI":
                avg_series = pd.Series(avg, index=ms, dtype=float).sort_values()
                stem = out / "figures" / "cd" / f"{suite.lower()}_{metric.lower()}_cd_orange"
                cd_orange, cd_engine = draw_orange_cd_diagram(
                    avg_series, N, stem, alpha=f"{alpha:.2f}", width=7.5, textspace=1.5
                )
                for method, rank_value in avg_series.items():
                    cd_rows.append({
                        "suite": suite, "metric": metric, "method": method,
                        "average_rank": float(rank_value), "datasets_complete": int(N),
                        "methods": int(k), "cd_orange": float(cd_orange), "cd_engine": cd_engine,
                        "figure_pdf": str(stem.with_suffix(".pdf")),
                        "figure_png": str(stem.with_suffix(".png")),
                    })

    atomic_csv(pd.DataFrame(fr_rows), stats_dir / "friedman_nemenyi.csv")
    atomic_csv(pd.DataFrame(rank_rows), stats_dir / "average_ranks.csv")
    atomic_csv(pd.DataFrame(wil_rows), stats_dir / "wilcoxon_holm_vs_mdl_gbtrsc.csv")
    if cd_rows:
        atomic_csv(pd.DataFrame(cd_rows), stats_dir / "cd_summary_ranks_orange.csv")
    write_main_tables(summary, out)


def plot_benchmark_runtime(summary: pd.DataFrame, out: Path) -> None:
    if summary.empty or "runtime_sec_mean" not in summary.columns:
        return
    d = summary[summary["suite"] == "Real"].copy()
    if "complete" in d.columns:
        d = d[d["complete"].astype(bool)]
    if d.empty:
        return
    rt = d.groupby("method", as_index=False)["runtime_sec_mean"].mean()
    order = [m for m in FINAL_METHOD_ORDER if m in set(rt["method"])]
    rt["method"] = pd.Categorical(rt["method"], categories=order, ordered=True)
    rt = rt.sort_values("runtime_sec_mean", ascending=True).reset_index(drop=True)
    fig_dir = out / "figures" / "benchmark"
    fig_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(rt, fig_dir / "real_average_runtime_for_figure.csv")

    yy = np.arange(len(rt))
    fig, ax = plt.subplots(figsize=(7.2, 4.35))
    values = rt["runtime_sec_mean"].to_numpy(float)
    colors = [pps.method_color(str(m)) if str(m) == "MDL-GBTRSC" else pps.lighten(pps.method_color(str(m)), 0.18)
              for m in rt["method"].astype(str)]
    ax.barh(yy, values, height=0.62, color=colors)
    if np.all(values > 0): ax.set_xscale("log")
    ax.set_yticks(yy, labels=rt["method"].astype(str))
    ax.set_xlabel("Mean runtime on real datasets (s)")
    pps.polish_axes(ax, grid_axis="x")
    pps.save_figure(fig, fig_dir / "real_average_runtime", dpi=FIGURE_DPI)
def write_figure_index(out: Path) -> None:
    fig_root = out / "figures"
    rows = []
    if fig_root.exists():
        for p in sorted(fig_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".pdf", ".png"}:
                rows.append({"figure": p.stem, "format": p.suffix.lower().lstrip("."),
                             "relative_path": str(p.relative_to(out))})
    atomic_csv(pd.DataFrame(rows, columns=["figure", "format", "relative_path"]), out / "figure_index.csv")


def fmt_mean_std(mean, std) -> str:
    if not np.isfinite(mean): return ""
    if not np.isfinite(std) or abs(std) < 5e-13: return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def write_main_tables(summary: pd.DataFrame, out: Path) -> None:
    table_dir = out / "paper_tables"; table_dir.mkdir(parents=True, exist_ok=True)
    for suite in ("Real", "Synthetic"):
        d = summary[summary.suite == suite].copy()
        if "complete" in d.columns:
            d = d[d["complete"].astype(bool)]
        for metric in ("ARI", "ACC", "NMI"):
            rows = []
            dataset_order = list(dict.fromkeys(d["dataset"].astype(str).tolist()))
            for dataset in dataset_order:
                row = {"Dataset": dataset}
                dd = d[d.dataset.map(norm_name) == norm_name(dataset)]
                for method in FINAL_METHOD_ORDER:
                    z = dd[dd.method == method]
                    if z.empty: row[method] = ""
                    else: row[method] = fmt_mean_std(float(z[f"{metric}_mean"].iloc[0]), float(z.get(f"{metric}_std", pd.Series([0.0])).iloc[0]))
                rows.append(row)
            atomic_csv(pd.DataFrame(rows), table_dir / f"{suite.lower()}_{metric.lower()}_mean_std.csv")
    real = summary[summary.suite == "Real"].copy()
    if "complete" in real.columns:
        real = real[real["complete"].astype(bool)]
    if not real.empty and "runtime_sec_mean" in real:
        rt = real.groupby("method", as_index=False)["runtime_sec_mean"].mean().sort_values("runtime_sec_mean")
        atomic_csv(rt, table_dir / "real_average_runtime.csv")



def write_baseline_protocol(out: Path) -> pd.DataFrame:
    """Write a reviewer-facing baseline taxonomy and exact experiment protocol."""
    rows = [
        {"method": "MDL-GBTRSC", "family": "proposed granular-ball regularized spectral clustering", "stochastic": False, "runs": 1, "settings": "seed-free deterministic; K only at final graph selection/partitioning"},
        {"method": "STSC-FK", "family": "self-tuning spectral clustering", "stochastic": False, "runs": 1, "settings": "fixed-K self-tuning affinity; deterministic ClusterQR protocol"},
        {"method": "N-DSC", "family": "adaptive-affinity spectral clustering", "stochastic": False, "runs": 1, "settings": "lambda=1.0 for main table; no label-based parameter selection"},
        {"method": "FastSC", "family": "scalable spectral clustering", "stochastic": True, "runs": 20, "settings": "symmetric unweighted 10-NN graph; seeds 0..19"},
        {"method": "SC-kNN", "family": "nearest-neighbor spectral clustering", "stochastic": True, "runs": 20, "settings": "k=10; discretize assignment; seeds 0..19"},
        {"method": "SC-RBF", "family": "RBF spectral clustering", "stochastic": True, "runs": 20, "settings": "gamma=1.0; seeds 0..19"},
        {"method": "GBCT", "family": "granular-ball clustering for complex/nonconvex structure", "stochastic": True, "runs": 20, "settings": "supplied source; minimum_ball=2; percent_avg=0.2; original KMeans seeds 0/1/5 externalized as trial seed offsets"},
        {"method": "MDMSC", "family": "density/manifold clustering with MDL-related model selection", "stochastic": True, "runs": 20, "settings": "k=4; lambda_ratio=1.5; belta=16; KMeans seed varied 0..19"},
        {"method": "GBSC", "family": "granular-ball spectral clustering", "stochastic": True, "runs": 20, "settings": "deta=0.1; seeds 0..19"},
        {"method": "GMM-SC", "family": "granular mixture-model spectral clustering", "stochastic": True, "runs": 20, "settings": "tau=0.8; M=250; s=15; seeds 0..19"},
    ]
    df = pd.DataFrame(rows)
    d = out / "reviewer_tables"; d.mkdir(parents=True, exist_ok=True)
    atomic_csv(df, d / "baseline_protocol.csv")
    return df


def write_suite_method_summary(summary: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Dataset-wise suite summary used to discuss where each baseline is strong/weak."""
    d = summary.copy()
    if "complete" in d.columns:
        d = d[d["complete"].astype(bool)]
    rows = []
    for suite in ("Real", "Synthetic"):
        ds = d[d["suite"] == suite].copy()
        if ds.empty:
            continue
        for metric in ("ARI", "ACC", "NMI"):
            pivot = ds.pivot(index="dataset", columns="method", values=f"{metric}_mean")
            methods = [m for m in FINAL_METHOD_ORDER if m in pivot.columns]
            pivot = pivot[methods].dropna(axis=0, how="any")
            if pivot.empty:
                continue
            ranks = pivot.rank(axis=1, ascending=False, method="average")
            maxima = pivot.max(axis=1)
            for method in methods:
                rows.append({
                    "suite": suite,
                    "metric": metric,
                    "method": method,
                    "datasets": int(pivot.shape[0]),
                    "mean_score": float(pivot[method].mean()),
                    "median_score": float(pivot[method].median()),
                    "average_rank": float(ranks[method].mean()),
                    "best_or_tied_count": int(np.isclose(pivot[method].to_numpy(float), maxima.to_numpy(float), rtol=1e-12, atol=1e-12).sum()),
                })
    df = pd.DataFrame(rows)
    droot = out / "reviewer_tables"; droot.mkdir(parents=True, exist_ok=True)
    atomic_csv(df, droot / "suite_method_summary.csv")
    return df


def write_banknote_analysis(summary: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Generate an objective Banknote comparison without assuming the proposed method wins."""
    d = summary[(summary["suite"] == "Real") & (summary["dataset"].map(norm_name) == norm_name("Banknote"))].copy()
    if "complete" in d.columns:
        d = d[d["complete"].astype(bool)]
    if d.empty:
        return pd.DataFrame()
    d = d[d["method"].isin(FINAL_METHOD_ORDER)].copy()
    for metric in ("ARI", "ACC", "NMI"):
        d[f"{metric}_rank"] = d[f"{metric}_mean"].rank(ascending=False, method="min").astype(int)
    d["method_order"] = d["method"].map({m:i for i,m in enumerate(FINAL_METHOD_ORDER)})
    d = d.sort_values(["ARI_rank", "NMI_rank", "method_order"]).drop(columns=["method_order"])
    droot = out / "reviewer_tables"; droot.mkdir(parents=True, exist_ok=True)
    atomic_csv(d, droot / "banknote_method_comparison.csv")

    # Single reviewer-facing ARI comparison; ACC/NMI remain in the table.
    order = d.sort_values("ARI_mean", ascending=True).reset_index(drop=True)
    yy = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.9, max(3.8, 0.33 * len(order) + 1.2)))
    vals = order["ARI_mean"].to_numpy(float)
    errs = order["ARI_std"].to_numpy(float) if "ARI_std" in order else np.zeros(len(order))
    for i, row in order.iterrows():
        c = pps.method_color(str(row["method"]))
        ax.errorbar(vals[i], yy[i], xerr=errs[i], fmt="o", ms=5.4, color=c, ecolor=pps.lighten(c, 0.42),
                    capsize=2.4, elinewidth=1.25, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    ax.set_yticks(yy, labels=order["method"].astype(str))
    ax.set_xlabel("ARI")
    ax.set_xlim(-0.03, 1.03)
    pps.polish_axes(ax, grid_axis="x")
    pps.save_figure(fig, out / "figures" / "reviewer" / "banknote_ari_comparison", dpi=FIGURE_DPI)

    ari_best = d.sort_values("ARI_mean", ascending=False).iloc[0]
    nmi_best = d.sort_values("NMI_mean", ascending=False).iloc[0]
    mdl = d[d["method"] == "MDL-GBTRSC"]
    nds = d[d["method"] == "N-DSC"]
    lines = [
        "Banknote comparison is generated from the current benchmark results; no method is assumed to be best.",
        f"Best ARI: {ari_best['method']} ({float(ari_best['ARI_mean']):.4f}).",
        f"Best NMI: {nmi_best['method']} ({float(nmi_best['NMI_mean']):.4f}).",
    ]
    if not mdl.empty:
        r = mdl.iloc[0]
        lines.append(f"MDL-GBTRSC: ARI={float(r['ARI_mean']):.4f}, rank={int(r['ARI_rank'])}; NMI={float(r['NMI_mean']):.4f}, rank={int(r['NMI_rank'])}.")
    if not nds.empty:
        r = nds.iloc[0]
        lines.append(f"N-DSC: ARI={float(r['ARI_mean']):.4f}, rank={int(r['ARI_rank'])}; NMI={float(r['NMI_mean']):.4f}, rank={int(r['NMI_rank'])}.")
    if not mdl.empty and not nds.empty and float(nds.iloc[0]["ARI_mean"]) > float(mdl.iloc[0]["ARI_mean"]):
        lines.append("N-DSC outperforms MDL-GBTRSC on Banknote in ARI; the response should present Banknote as a dataset-specific limitation rather than an exclusive advantage of MDL-GBTRSC.")
    (droot / "banknote_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def write_mdl_structural_diagnostics(out: Path) -> pd.DataFrame:
    """Flatten the proposed method's per-dataset diagnostics from the benchmark checkpoint."""
    f = out / "benchmark" / "benchmark_trials_builtin.csv"
    if not f.exists():
        return pd.DataFrame()
    trials = pd.read_csv(f)
    d = trials[(trials["method"] == "MDL-GBTRSC") & (trials["status"] == "ok")].copy()
    rows = []
    for _, r in d.iterrows():
        try:
            diag = json.loads(r.get("diagnostics_json", "{}") or "{}")
        except Exception:
            diag = {}
        sg = diag.get("sample_graph", {}) if isinstance(diag.get("sample_graph", {}), dict) else {}
        rows.append({
            "suite": r.get("suite"), "dataset": r.get("dataset"),
            "n_samples": r.get("n_samples"), "n_features": r.get("n_features"), "K": r.get("K"),
            "tree_depth": diag.get("tree_depth"), "n_leaf_balls": diag.get("n_leaf_balls"),
            "leaf_size_min": diag.get("leaf_size_min"), "leaf_size_median": diag.get("leaf_size_median"),
            "leaf_size_mean": diag.get("leaf_size_mean"), "leaf_size_max": diag.get("leaf_size_max"),
            "reciprocal_components": sg.get("reciprocal_components"), "completed_components": sg.get("completed_components"),
            "selected_components": sg.get("components"), "isolated_vertices": sg.get("isolated_vertices"),
            "graph_mode": sg.get("mode"), "graph_nnz": sg.get("nnz"),
            "partition_mode": diag.get("partition_mode"), "component_allocation": json.dumps(diag.get("component_allocation", [])),
            "admissible_cut_count": diag.get("admissible_cut_count"), "full_split_evals": diag.get("full_split_evals"),
            "ARI": r.get("ARI"), "ACC": r.get("ACC"), "NMI": r.get("NMI"),
        })
    df = pd.DataFrame(rows).sort_values(["suite", "dataset"]) if rows else pd.DataFrame()
    droot = out / "reviewer_tables"; droot.mkdir(parents=True, exist_ok=True)
    atomic_csv(df, droot / "formal38_mdl_structural_diagnostics.csv")
    return df


def write_reviewer_tables(summary: pd.DataFrame, out: Path) -> None:
    write_baseline_protocol(out)
    if summary is None or summary.empty:
        return
    write_suite_method_summary(summary, out)
    write_banknote_analysis(summary, out)
    write_mdl_structural_diagnostics(out)

def write_manifest(root: Path, out: Path, suites: Sequence[str], args) -> None:
    manifest = {
        "protocol": "MDL-GBTRSC-R5.10.2-formal38-reviewer-complete-singlefig",
        "timestamp": pd.Timestamp.now().isoformat(),
        "dataset_root": str(root), "output_root": str(out), "suites": list(suites),
        "formal_real_count": len(FORMAL_REAL),
        "formal_synthetic_count": len(FORMAL_SYNTHETIC),
        "formal_benchmark_total": len(FORMAL_REAL) + len(FORMAL_SYNTHETIC),
        "aux_discovered_total": len(discover_benchmark_datasets(root)),
        "stochastic_seeds": list(SEEDS), "stochastic_methods": sorted(STOCHASTIC_METHODS),
        "deterministic_methods": sorted(DETERMINISTIC_METHODS), "runtime_repeats": int(args.runtime_repeats),
        "scaling_repeats": int(args.scaling_repeats), "n_scaling": list(N_SCALING), "d_scaling": list(D_SCALING),
        "joint_scaling": [list(x) for x in JOINT_SCALING], "scaling_max_joint_cells": args.max_joint_cells,
        "visualization_max_points": int(args.visualization_max_points),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
        "notes": [
            "MDL-GBTRSC uses seed-free normalized spectral embedding plus deterministic ClusterQR and is evaluated once per dataset for clustering quality.",
            "Repeated MDL-GBTRSC runtime runs quantify system timing variability and also verify identical canonical label hashes.",
            "Stochastic baselines use seeds 0..19 and dataset-wise mean +/- sample std.",
            "Ground-truth labels are used only to determine K and compute external metrics.",
            "MDMSC uses the supplied implementation with only KMeans random_state exposed to seeds 0..19.",
            "GBCT is restored using the supplied source; its fixed KMeans seeds are externalized for seeds 0..19 while seed=0 reproduces the original 0/1/5 initialization pattern.",
            "Banknote reviewer analysis is generated dynamically from benchmark results; it does not assume MDL-GBTRSC is best and can show N-DSC outperforming it.",
            "Orange Critical Difference diagrams are generated automatically for Real/Synthetic x ARI/ACC/NMI unless --skip-cd is specified.",
            "The main benchmark is fixed to the 18 Real + 20 Synthetic paper datasets resolved from Real/ and Synthetic1/.",
            "Every Synthetic1 dataset is visualized as an auxiliary qualitative analysis in native 2D/3D geometry; no PCA projection is used.",
            "Controlled scaling uses revised dimension-stable synthetic geometry, extends to n=200,000 and d=20,000, and includes joint (n,d) scaling up to 100,000 x 1,000; --max-n/--max-d/--max-joint-cells can cap these grids.",
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Run MDL-GBTRSC R5.10.2 reviewer-complete single-figure experiments.")
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="Dataset root with Real/ and Synthetic1/.")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output directory.")
    p.add_argument("--suite", nargs="*", default=["all"], choices=["all", "benchmark", "ablation", "split", "k", "structural", "numerical", "audit", "scaling", "runtime", "ndsc-sensitivity", "visualization", "stats"], help="One or more suites; default all.")
    p.add_argument("--fresh", action="store_true", help="Ignore benchmark/audit checkpoints and rerun.")
    p.add_argument("--runtime-repeats", type=int, default=DEFAULT_RUNTIME_REPEATS)
    p.add_argument("--scaling-repeats", type=int, default=3)
    p.add_argument("--max-n", type=int, default=None, help="Optional cap for controlled n-scaling.")
    p.add_argument("--max-d", type=int, default=None, help="Optional cap for controlled d-scaling.")
    p.add_argument("--max-joint-cells", type=int, default=None, help="Optional cap on n*d for joint scaling; useful on memory-limited machines.")
    p.add_argument("--visualization-max-points", type=int, default=VISUALIZATION_MAX_POINTS, help="Maximum plotted points per Synthetic1 figure; clustering still uses all samples. <=0 plots all points.")
    p.add_argument("--skip-cd", action="store_true", help="Skip Orange CD figure generation while retaining Friedman/Nemenyi rank CSVs.")
    return p.parse_args()


def main():
    args = parse_args(); root = args.root.expanduser(); out = args.out.expanduser()
    suites = ["benchmark", "ablation", "split", "k", "structural", "numerical", "audit", "scaling", "runtime", "stats"] if "all" in args.suite else list(dict.fromkeys(args.suite))
    write_manifest(root, out, suites, args)
    print("=" * 88)
    print("MDL-GBTRSC R5.10.2 formal-38 reviewer-complete single-figure runner")
    print(f"Dataset root : {root}")
    print(f"Output root  : {out}")
    print(f"Suites       : {suites}")
    print("=" * 88)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}\nEdit DEFAULT_DATASET_ROOT or run with --root <path>.")

    discovered_manifest = write_discovered_dataset_manifest(root, out)
    print(f"Auxiliary discovery manifest: {len(discovered_manifest)} total; "
          f"{int((discovered_manifest.suite == 'Real').sum())} Real; "
          f"{int((discovered_manifest.suite == 'Synthetic').sum())} Synthetic1")

    builtin_summary = pd.DataFrame()
    if "benchmark" in suites:
        trials = run_benchmark(root, out / "benchmark", fresh=args.fresh)
        builtin_summary = write_benchmark_summaries(trials, out / "benchmark")
    else:
        f = out / "benchmark" / "benchmark_dataset_mean_std_builtin.csv"
        if f.exists(): builtin_summary = pd.read_csv(f)

    if any(s in suites for s in ("ablation", "split", "k")):
        run_ablation_split_k(root, out, suites)
    if any(s in suites for s in ("structural", "numerical")):
        import diagnostics as reviewer_diag
        if "structural" in suites:
            reviewer_diag.run_structural(root, out, fresh=args.fresh)
        if "numerical" in suites:
            reviewer_diag.run_numerical_edgecases(out, fresh=args.fresh)
    if "audit" in suites: run_audit(root, out, fresh=args.fresh)
    if "scaling" in suites: run_scaling(out, repeats=max(1, args.scaling_repeats), max_n=args.max_n, max_d=args.max_d, max_joint_cells=args.max_joint_cells, fresh=args.fresh)
    if "runtime" in suites: run_repeated_runtime(root, out, repeats=max(1, args.runtime_repeats), fresh=args.fresh)
    if "ndsc-sensitivity" in suites: run_ndsc_sensitivity(root, out, fresh=args.fresh)
    if "visualization" in suites: run_visualization(root, out, max_points=args.visualization_max_points, fresh=args.fresh)

    combined = builtin_summary.copy()
    if combined.empty:
        f = out / "benchmark" / "benchmark_dataset_mean_std_builtin.csv"
        if f.exists():
            combined = pd.read_csv(f)
    if not combined.empty:
        atomic_csv(combined, out / "benchmark" / "benchmark_dataset_mean_std_all_methods.csv")
    if not combined.empty:
        plot_benchmark_runtime(combined, out)
        write_reviewer_tables(combined, out)
    else:
        write_baseline_protocol(out)
    if "stats" in suites:
        if combined.empty:
            print("Statistics skipped: no benchmark summary is available.")
        else:
            run_statistics(combined, out, draw_cd=not args.skip_cd)

    write_figure_index(out)
    print("\nCompleted requested suites.")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
