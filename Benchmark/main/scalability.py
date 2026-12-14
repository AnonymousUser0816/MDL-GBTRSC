# -*- coding: utf-8 -*-
"""
Standalone single-figure scalability experiments for deterministic MDL-GBTRSC R5.10.2.

This script is intentionally independent of the main reviewer experiment runner.
It writes only to its own output directory and therefore does not touch any
benchmark / ablation / CD / visualization result that may already be running.

Direct run (no required arguments):
    python scalability.py

Default experiments
-------------------
1) n-scaling: increase sample count at fixed d=10, K=5.
2) d-scaling: increase feature dimension at fixed n=2000, K=5.
3) joint scaling: increase n and d together at fixed K=5.

The algorithmic MDL-GBTRSC implementation is unchanged and seed-free.
A fixed random_state is used only to generate reproducible synthetic data.

Outputs
-------
R5_10_2_Scalability_SingleFig_Results/
    scaling_trials.csv
    scaling_summary.csv
    empirical_scaling_exponents.csv
    experiment_manifest.json
    figures/
        n_scaling_runtime.pdf/png
        n_scaling_memory.pdf/png
        n_scaling_quality.pdf/png
        n_scaling_ball_compression.pdf/png
        n_scaling_graph_sparsity.pdf/png
        d_scaling_runtime.pdf/png
        d_scaling_memory.pdf/png
        d_scaling_quality.pdf/png
        d_scaling_ball_compression.pdf/png
        d_scaling_graph_sparsity.pdf/png
        joint_scaling_runtime.pdf/png
        joint_scaling_memory.pdf/png
        joint_scaling_quality.pdf/png
        joint_scaling_ball_compression.pdf/png
        joint_scaling_graph_sparsity.pdf/png

Dependencies:
    pip install numpy pandas scipy scikit-learn matplotlib psutil
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mdl_gbtrsc as core
import paper_plot_style as pps

pps.apply_paper_style()

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = HERE / "R5_10_2_Scalability_SingleFig_Results"

# -----------------------------------------------------------------------------
# Controlled scaling grids
# -----------------------------------------------------------------------------
# > 1e5 samples, while keeping d fixed for clean sample-complexity isolation.
N_SCALING = (
    1_000, 2_000, 4_000, 8_000, 16_000, 32_000,
    64_000, 100_000, 128_000, 160_000, 200_000,
)

# > 1e4 features, while keeping n fixed for clean dimension-complexity isolation.
D_SCALING = (
    2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000,
    5_000, 10_000, 16_384, 20_000,
)

# Joint growth is deliberately separate from the two one-factor-at-a-time tests.
# The largest default pair reaches 1e5 samples and 1e3 dimensions simultaneously.
# This is already a much heavier stress test than either marginal experiment.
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
N_SCALING_D_FIXED = 10
D_SCALING_N_FIXED = 2_000
DATA_RANDOM_STATE = 20260904
CLUSTER_STD = 1.0
CENTER_SEPARATION = 7.5
DEFAULT_REPEATS = 3
FIGURE_DPI = 600


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def _replace_rows(old: pd.DataFrame, new_rows: Sequence[dict], keys: Sequence[str]) -> pd.DataFrame:
    new = pd.DataFrame(list(new_rows))
    if old.empty:
        return new
    if new.empty:
        return old
    keyset = {tuple(str(row.get(k, "")) for k in keys) for row in new_rows}
    keep = []
    for _, row in old.iterrows():
        key = tuple(str(row.get(k, "")) for k in keys)
        keep.append(key not in keyset)
    return pd.concat([old.loc[keep], new], ignore_index=True)


def canonical_partition_hash(labels: np.ndarray) -> str:
    """Hash a partition after deterministic relabeling, removing label-permutation ambiguity."""
    labels = np.asarray(labels).ravel()
    mapping = {}
    next_id = 0
    canonical = np.empty(labels.shape[0], dtype=np.int64)
    for i, value in enumerate(labels.tolist()):
        key = str(value)
        if key not in mapping:
            mapping[key] = next_id
            next_id += 1
        canonical[i] = mapping[key]
    return hashlib.sha256(canonical.tobytes()).hexdigest()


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
                with contextlib.suppress(Exception):
                    rss = int(proc.memory_info().rss)
                    if self.peak_bytes is None or rss > self.peak_bytes:
                        self.peak_bytes = rss
                self._stop.wait(self.interval)
            with contextlib.suppress(Exception):
                rss = int(proc.memory_info().rss)
                if self.peak_bytes is None or rss > self.peak_bytes:
                    self.peak_bytes = rss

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


# -----------------------------------------------------------------------------
# Controlled synthetic data
# -----------------------------------------------------------------------------
def deterministic_centers(K: int, d: int, separation: float = CENTER_SEPARATION) -> np.ndarray:
    """
    Construct deterministic K Gaussian centers in R^d.

    Harmonic coordinates are repeated as d grows. Their pairwise separation
    therefore grows approximately with sqrt(d), matching the sqrt(d) growth of
    isotropic within-cluster noise. This keeps cluster difficulty broadly
    comparable across d while changing dimensional computational load.
    """
    K = int(K)
    d = int(d)
    if K < 2 or d < 1:
        raise ValueError("K must be >=2 and d must be >=1")

    centers = np.empty((K, d), dtype=np.float64)
    angles = 2.0 * np.pi * np.arange(K, dtype=np.float64) / float(K)

    # Start from a regular K-gon in two dimensions and repeat its orthogonal
    # cosine/sine coordinates as d grows. Hence both between-cluster distance
    # and isotropic noise norm scale with sqrt(d), keeping the geometric
    # difficulty broadly stable instead of making added dimensions pure noise.
    c = separation * np.cos(angles)
    s = separation * np.sin(angles)
    for j in range(d):
        centers[:, j] = c if j % 2 == 0 else s

    centers -= centers.mean(axis=0, keepdims=True)
    return centers


def make_scaling_data(n: int, d: int, K: int = SCALING_K) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate one reproducible controlled Gaussian-cluster dataset."""
    t0 = time.perf_counter()
    centers = deterministic_centers(K, d)
    X, y = make_blobs(
        n_samples=int(n),
        centers=centers,
        cluster_std=float(CLUSTER_STD),
        random_state=int(DATA_RANDOM_STATE),
        shuffle=True,
    )
    generation_sec = time.perf_counter() - t0
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), float(generation_sec)


# -----------------------------------------------------------------------------
# One complete MDL-GBTRSC profile
# -----------------------------------------------------------------------------
def one_mdl_profile(X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    K = int(np.unique(y).size)
    monitor = RssMonitor().start()
    t0 = time.perf_counter()
    model = core.MDLGranularBallTreeRegularizedSpectralClustering(K)
    pred = model.fit_predict(X)
    runtime = time.perf_counter() - t0
    monitor.stop()

    metrics = core.evaluate_clustering_performance(y, pred)
    n = int(X.shape[0])
    graph_nnz = int(model.graph_.nnz) if getattr(model, "graph_", None) is not None else 0
    n_leaf = float(model.diagnostics_.get("n_leaf_balls", np.nan))

    return {
        "runtime_sec": float(runtime),
        "peak_rss_mb": monitor.peak_mb,
        "peak_rss_delta_mb": monitor.delta_mb,
        "ARI": float(metrics["ARI"]),
        "ACC": float(metrics["ACC"]),
        "NMI": float(metrics["NMI"]),
        "n_leaf_balls": n_leaf,
        "ball_compression_ratio": float(n_leaf / n) if np.isfinite(n_leaf) and n > 0 else np.nan,
        "graph_order": float(model.diagnostics_.get("sample_graph", {}).get("graph_order", np.nan)),
        "graph_nnz": graph_nnz,
        "graph_nnz_per_sample": float(graph_nnz / n) if n > 0 else np.nan,
        "graph_density": float(graph_nnz / (n * n)) if n > 0 else np.nan,
        "partition_hash": canonical_partition_hash(pred),
    }


# -----------------------------------------------------------------------------
# Experiment runner with checkpointing
# -----------------------------------------------------------------------------
def _iter_experiments(
    suites: Sequence[str],
    max_n: Optional[int],
    max_d: Optional[int],
    max_joint_cells: Optional[int],
) -> Iterable[Tuple[str, int, int]]:
    if "n" in suites:
        for n in N_SCALING:
            if max_n is not None and n > max_n:
                continue
            yield "n", int(n), int(N_SCALING_D_FIXED)

    if "d" in suites:
        for d in D_SCALING:
            if max_d is not None and d > max_d:
                continue
            yield "d", int(D_SCALING_N_FIXED), int(d)

    if "joint" in suites:
        for n, d in JOINT_SCALING:
            if max_n is not None and n > max_n:
                continue
            if max_d is not None and d > max_d:
                continue
            if max_joint_cells is not None and n * d > max_joint_cells:
                continue
            yield "joint", int(n), int(d)


def run_scalability(
    out: Path,
    suites: Sequence[str],
    repeats: int = DEFAULT_REPEATS,
    max_n: Optional[int] = None,
    max_d: Optional[int] = None,
    max_joint_cells: Optional[int] = None,
    fresh: bool = False,
) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    trial_file = out / "scaling_trials.csv"

    old = pd.DataFrame()
    if trial_file.exists() and not fresh:
        with contextlib.suppress(Exception):
            old = pd.read_csv(trial_file)

    done = set()
    if not old.empty and {"axis", "n", "d", "repeat", "status"}.issubset(old.columns):
        ok = old[old["status"] == "ok"]
        done = {(str(r.axis), int(r.n), int(r.d), int(r.repeat)) for r in ok.itertuples()}

    df = old.copy()
    experiments = list(_iter_experiments(suites, max_n, max_d, max_joint_cells))
    print(f"\nStandalone MDL-GBTRSC scalability: {len(experiments)} scale points x {repeats} repeats")

    for point_idx, (axis, n, d) in enumerate(experiments, 1):
        missing = [r for r in range(repeats) if (axis, n, d, r) not in done]
        if not missing:
            print(f"[{point_idx:02d}/{len(experiments):02d}] {axis}: n={n:,}, d={d:,} already complete")
            continue

        input_mb = n * d * np.dtype(np.float64).itemsize / 2**20
        print(f"\n[{point_idx:02d}/{len(experiments):02d}] {axis}: n={n:,}, d={d:,}, raw-X≈{input_mb:,.1f} MiB")

        try:
            X, y, generation_sec = make_scaling_data(n, d)
        except Exception as exc:
            # Record one generation failure for each missing repeat so the point is visible.
            for r in missing:
                row = {
                    "axis": axis, "n": n, "d": d, "K": SCALING_K, "repeat": r,
                    "status": "error", "stage": "data_generation",
                    "input_elements": int(n * d), "input_float64_mb": float(input_mb),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                }
                df = _replace_rows(df, [row], keys=("axis", "n", "d", "repeat"))
                atomic_csv(df, trial_file)
            gc.collect()
            continue

        for r in missing:
            row = {
                "axis": axis,
                "n": n,
                "d": d,
                "K": SCALING_K,
                "repeat": r,
                "status": "error",
                "stage": "algorithm",
                "input_elements": int(n * d),
                "input_float64_mb": float(X.nbytes / 2**20),
                "data_generation_sec": float(generation_sec),
            }
            try:
                row.update(one_mdl_profile(X, y))
                row.update({"status": "ok", "stage": "complete", "error": ""})
            except Exception as exc:
                row.update({
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                })

            df = _replace_rows(df, [row], keys=("axis", "n", "d", "repeat"))
            atomic_csv(df.sort_values(["axis", "n", "d", "repeat"]), trial_file)
            print(
                f"  rep={r}: {row['status']} | "
                f"t={row.get('runtime_sec', np.nan):.3f}s | "
                f"ΔRSS={row.get('peak_rss_delta_mb', np.nan):.1f}MB | "
                f"ARI={row.get('ARI', np.nan):.4f} | "
                f"m*/n={row.get('ball_compression_ratio', np.nan):.4g}"
            )

        del X, y
        gc.collect()

    summarize_and_plot(df, out)
    return df


# -----------------------------------------------------------------------------
# Summary + empirical slopes
# -----------------------------------------------------------------------------
def _sample_std(series: pd.Series) -> float:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    return float(np.std(x, ddof=1)) if x.size >= 2 else 0.0


def summarize_and_plot(trials: pd.DataFrame, out: Path) -> pd.DataFrame:
    if trials.empty or "status" not in trials.columns:
        return pd.DataFrame()

    ok = trials[trials["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()

    summary = ok.groupby(["axis", "n", "d", "K"], as_index=False).agg(
        repeats_completed=("repeat", "count"),
        runtime_mean=("runtime_sec", "mean"),
        runtime_std=("runtime_sec", _sample_std),
        runtime_median=("runtime_sec", "median"),
        peak_rss_mb_mean=("peak_rss_mb", "mean"),
        peak_rss_delta_mb_mean=("peak_rss_delta_mb", "mean"),
        peak_rss_delta_mb_std=("peak_rss_delta_mb", _sample_std),
        ARI_mean=("ARI", "mean"),
        ARI_std=("ARI", _sample_std),
        ACC_mean=("ACC", "mean"),
        ACC_std=("ACC", _sample_std),
        NMI_mean=("NMI", "mean"),
        NMI_std=("NMI", _sample_std),
        n_leaf_balls_mean=("n_leaf_balls", "mean"),
        ball_compression_ratio_mean=("ball_compression_ratio", "mean"),
        graph_nnz_mean=("graph_nnz", "mean"),
        graph_nnz_per_sample_mean=("graph_nnz_per_sample", "mean"),
        graph_density_mean=("graph_density", "mean"),
        unique_partition_hashes=("partition_hash", "nunique"),
        input_float64_mb=("input_float64_mb", "mean"),
        data_generation_sec=("data_generation_sec", "mean"),
    )
    summary["input_elements"] = summary["n"].astype(np.int64) * summary["d"].astype(np.int64)
    summary["deterministic_partition"] = summary["unique_partition_hashes"] == 1

    atomic_csv(summary.sort_values(["axis", "n", "d"]), out / "scaling_summary.csv")

    exponents = compute_empirical_exponents(summary)
    atomic_csv(exponents, out / "empirical_scaling_exponents.csv")
    plot_scalability(summary, out)
    return summary


def _loglog_slope(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return np.nan, np.nan
    lx = np.log(x)
    ly = np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = np.nan if ss_tot <= 0 else 1.0 - ss_res / ss_tot
    return float(slope), float(r2)


def compute_empirical_exponents(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for axis in ("n", "d", "joint"):
        z = summary[summary["axis"] == axis].copy()
        if z.empty:
            continue
        if axis == "n":
            x_name = "n"
            x = z["n"].to_numpy(float)
        elif axis == "d":
            x_name = "d"
            x = z["d"].to_numpy(float)
        else:
            x_name = "n*d"
            x = z["input_elements"].to_numpy(float)

        for metric in ("runtime_mean", "peak_rss_delta_mb_mean", "n_leaf_balls_mean", "graph_nnz_mean"):
            slope, r2 = _loglog_slope(x, z[metric].to_numpy(float))
            rows.append({
                "axis": axis,
                "x_variable": x_name,
                "response": metric,
                "empirical_loglog_slope": slope,
                "R2_loglog": r2,
                "n_scale_points": int(len(z)),
            })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Paper-style figures
# -----------------------------------------------------------------------------
def _plot_line_band(
    x: np.ndarray,
    y: np.ndarray,
    err: np.ndarray,
    xlabel: str,
    ylabel: str,
    stem: Path,
    color: str,
    marker: str = "o",
    logx: bool = True,
    logy: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(6.25, 4.05))
    y = np.asarray(y, dtype=float)
    err = np.nan_to_num(np.asarray(err, dtype=float), nan=0.0)
    lower = y - err
    upper = y + err
    if logy:
        lower = np.maximum(lower, np.finfo(float).tiny)
    ax.fill_between(x, lower, upper, color=pps.lighten(color, 0.74), alpha=0.82, linewidth=0)
    ax.plot(x, y, color=color, marker=marker, linewidth=2.0, markersize=5.0)
    if logx:
        ax.set_xscale("log")
    if logy and np.all(y > 0):
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    pps.polish_axes(ax, grid_axis="both")
    pps.save_figure(fig, stem, dpi=FIGURE_DPI)


def _plot_quality(z: pd.DataFrame, x: np.ndarray, xlabel: str, stem: Path, logx: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(6.25, 4.05))
    for metric, color, marker in (
        ("ARI", pps.COLORS["primary"], "o"),
        ("NMI", pps.COLORS["teal"], "s"),
        ("ACC", pps.COLORS["secondary"], "D"),
    ):
        y = z[f"{metric}_mean"].to_numpy(float)
        e = z[f"{metric}_std"].to_numpy(float)
        ax.fill_between(x, np.clip(y - e, -1.0, 1.0), np.clip(y + e, -1.0, 1.0),
                        color=pps.lighten(color, 0.80), alpha=0.58, linewidth=0)
        ax.plot(x, y, color=color, marker=marker, linewidth=1.9, label=metric)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Clustering quality")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", ncol=3)
    pps.polish_axes(ax, grid_axis="y")
    pps.save_figure(fig, stem, dpi=FIGURE_DPI)


def _plot_structure(z: pd.DataFrame, x: np.ndarray, xlabel: str, fig_dir: Path, prefix: str, logx: bool = True) -> None:
    # Granular-ball compression ratio m*/n.
    fig, ax = plt.subplots(figsize=(6.25, 4.05))
    ax.plot(x, z["ball_compression_ratio_mean"], color=pps.COLORS["purple"], marker="o", linewidth=2.0)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Granular-ball compression ratio")
    pps.polish_axes(ax, grid_axis="both")
    pps.save_figure(fig, fig_dir / f"{prefix}_ball_compression", dpi=FIGURE_DPI)

    # Graph sparsity expressed as nonzeros per sample.
    fig, ax = plt.subplots(figsize=(6.25, 4.05))
    ax.plot(x, z["graph_nnz_per_sample_mean"], color=pps.COLORS["vermillion"], marker="s", linewidth=2.0)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Graph nonzeros per sample")
    pps.polish_axes(ax, grid_axis="both")
    pps.save_figure(fig, fig_dir / f"{prefix}_graph_sparsity", dpi=FIGURE_DPI)


def plot_scalability(summary: pd.DataFrame, out: Path) -> None:
    """Only reviewer-essential single figures: runtime and peak memory."""
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for axis in ("n", "d", "joint"):
        z = summary[summary["axis"] == axis].copy()
        if z.empty:
            continue
        if axis == "n":
            z = z.sort_values("n"); x = z["n"].to_numpy(float); xlabel = "Number of samples"; prefix = "n_scaling"
        elif axis == "d":
            z = z.sort_values("d"); x = z["d"].to_numpy(float); xlabel = "Feature dimension"; prefix = "d_scaling"
        else:
            z = z.sort_values("input_elements"); x = z["input_elements"].to_numpy(float); xlabel = "Input matrix size"; prefix = "joint_scaling"

        _plot_line_band(
            x=x, y=z["runtime_mean"].to_numpy(float), err=z["runtime_std"].to_numpy(float),
            xlabel=xlabel, ylabel="Runtime (s)", stem=fig_dir / f"{prefix}_runtime",
            color=pps.COLORS["primary"], marker="o", logx=True, logy=True,
        )
        _plot_line_band(
            x=x, y=z["peak_rss_delta_mb_mean"].to_numpy(float), err=z["peak_rss_delta_mb_std"].to_numpy(float),
            xlabel=xlabel, ylabel="Peak RSS increase (MB)", stem=fig_dir / f"{prefix}_memory",
            color=pps.COLORS["secondary"], marker="s", logx=True, logy=False,
        )

def write_manifest(out: Path, args: argparse.Namespace, suites: Sequence[str]) -> None:
    payload = {
        "algorithm": "MDL-GBTRSC R5.10.2 deterministic core",
        "algorithm_seed_free": True,
        "data_generation_random_state": int(DATA_RANDOM_STATE),
        "K": int(SCALING_K),
        "cluster_std": float(CLUSTER_STD),
        "center_separation": float(CENTER_SEPARATION),
        "repeats": int(args.repeats),
        "suites": list(suites),
        "n_scaling": list(N_SCALING),
        "d_scaling": list(D_SCALING),
        "joint_scaling": [list(x) for x in JOINT_SCALING],
        "n_scaling_fixed_d": int(N_SCALING_D_FIXED),
        "d_scaling_fixed_n": int(D_SCALING_N_FIXED),
        "max_n": args.max_n,
        "max_d": args.max_d,
        "max_joint_cells": args.max_joint_cells,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "output_root": str(out.resolve()),
        "notes": [
            "Data generation is excluded from algorithm runtime and recorded separately.",
            "Peak RSS delta is sampled after X,y are already allocated, so it measures incremental algorithm memory rather than raw input storage.",
            "All three suites use exactly the same MDL-GBTRSC implementation; no large-n or high-d algorithm switch is introduced.",
            "Repeated runs use the same dataset and only quantify runtime/memory variability; partition_hash checks deterministic outputs.",
        ],
    }
    (out / "experiment_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone MDL-GBTRSC scalability experiments")
    parser.add_argument(
        "--suite", nargs="+", default=["all"], choices=["all", "n", "d", "joint"],
        help="Scaling suites to run. Default: all (n, d, joint).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Independent output directory.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="Runtime/memory repeats per scale point.")
    parser.add_argument("--max-n", type=int, default=None, help="Optional cap for n in n/joint scaling.")
    parser.add_argument("--max-d", type=int, default=None, help="Optional cap for d in d/joint scaling.")
    parser.add_argument(
        "--max-joint-cells", type=int, default=None,
        help="Optional cap on n*d for joint scaling, useful when running alongside other jobs.",
    )
    parser.add_argument("--fresh", action="store_true", help="Ignore completed checkpoint rows and rerun requested points.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repeats = max(1, int(args.repeats))
    suites = ["n", "d", "joint"] if "all" in args.suite else list(dict.fromkeys(args.suite))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("MDL-GBTRSC R5.9.8 -- standalone scalability experiments")
    print(f"Output : {out.resolve()}")
    print(f"Suites : {', '.join(suites)}")
    print(f"Repeats: {repeats}")
    print("Algorithmic random seed: NONE (deterministic MDL-GBTRSC)")
    print(f"Synthetic data seed     : {DATA_RANDOM_STATE} (data generation only)")
    print("=" * 78)

    args.repeats = repeats
    write_manifest(out, args, suites)
    run_scalability(
        out=out,
        suites=suites,
        repeats=repeats,
        max_n=args.max_n,
        max_d=args.max_d,
        max_joint_cells=args.max_joint_cells,
        fresh=bool(args.fresh),
    )

    print("\nFinished. Key files:")
    print(f"  {out / 'scaling_trials.csv'}")
    print(f"  {out / 'scaling_summary.csv'}")
    print(f"  {out / 'empirical_scaling_exponents.csv'}")
    print(f"  {out / 'figures'}")


if __name__ == "__main__":
    main()
