# -*- coding: utf-8 -*-
"""Reviewer-specific diagnostics for MDL-GBTRSC.

This module is intentionally independent from baseline benchmarking. It runs only
MDL-GBTRSC and produces the evidence directly requested by the reviewers:

1) graph connectivity on every formal benchmark dataset;
2) K-1 / K / K+1 sensitivity on all 38 datasets with graph/partition branch statistics;
3) numerical edge-case validation for duplicate points, zero-variance features,
   zero distances, and degenerate one-cluster geometry.

All paper figures are single-axis figures. Detailed evidence is kept in CSV tables.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import issparse

import benchmark as exp
import paper_plot_style as pps

pps.apply_paper_style()

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets"
DEFAULT_OUT = HERE / "R5_10_2_Reviewer_Diagnostics_Results"
FIGURE_DPI = 600


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def load_formal_dataset(path: Path, suite: str, name: str):
    """Use the final benchmark loader, including the legacy N_y.csv convention."""
    return exp.load_dataset_compatible(path, suite=suite, dataset=name)


def _safe_json(obj) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


def _structural_row(suite: str, dataset: str, X, y, model, pred, runtime_sec: float) -> Dict:
    diag = getattr(model, "diagnostics_", {}) or {}
    sg = diag.get("sample_graph", {}) if isinstance(diag.get("sample_graph", {}), dict) else {}
    metrics = exp.evaluate(y, pred)
    K = exp.canonical_K(y)
    final_components = sg.get("components")
    return {
        "suite": suite,
        "dataset": dataset,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "K": int(K),
        "tree_depth": diag.get("tree_depth"),
        "n_leaf_balls": diag.get("n_leaf_balls", len(getattr(model, "leaf_nodes_", []))),
        "leaf_size_min": diag.get("leaf_size_min"),
        "leaf_size_median": diag.get("leaf_size_median"),
        "leaf_size_mean": diag.get("leaf_size_mean"),
        "leaf_size_max": diag.get("leaf_size_max"),
        "reciprocal_components": sg.get("reciprocal_components"),
        "completed_components": sg.get("completed_components"),
        "final_components": final_components,
        "component_minus_K": (float(final_components) - K) if final_components is not None else np.nan,
        "graph_mode": sg.get("mode"),
        "partition_mode": diag.get("partition_mode"),
        "isolated_vertices": sg.get("isolated_vertices"),
        "graph_nnz": sg.get("nnz"),
        "component_allocation": _safe_json(diag.get("component_allocation", [])),
        "ARI": metrics["ARI"],
        "ACC": metrics["ACC"],
        "NMI": metrics["NMI"],
        "runtime_sec": float(runtime_sec),
        "status": "ok",
        "error": "",
    }


def _plot_connected_components(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        return
    z = df[df["status"].astype(str) == "ok"].copy()
    if z.empty:
        return
    # Real then Synthetic, preserving the formal paper order.
    order = list(exp.FORMAL_REAL) + list(exp.FORMAL_SYNTHETIC)
    rank = {name: i for i, name in enumerate(order)}
    z["_order"] = z["dataset"].map(rank)
    z = z.sort_values("_order", ascending=False).reset_index(drop=True)
    y = np.arange(len(z))

    fig, ax = plt.subplots(figsize=(7.25, max(7.2, 0.245 * len(z) + 1.4)))
    k = pd.to_numeric(z["K"], errors="coerce").to_numpy(float)
    c = pd.to_numeric(z["final_components"], errors="coerce").to_numpy(float)
    ax.hlines(y, np.minimum(k, c), np.maximum(k, c), color=pps.COLORS["mid"], linewidth=1.25, zorder=1)
    ax.scatter(k, y, marker="|", s=90, linewidths=1.7, color=pps.COLORS["dark"], label="Specified K", zorder=3)
    ax.scatter(c, y, marker="o", s=30, color=pps.COLORS["primary"], edgecolors="white", linewidths=0.45,
               label="Final connected components", zorder=4)
    ax.set_yticks(y, labels=z["dataset"].astype(str))
    ax.set_xlabel("Number of connected components")
    finite = np.r_[k[np.isfinite(k)], c[np.isfinite(c)]]
    if finite.size:
        lo = int(np.floor(finite.min())); hi = int(np.ceil(finite.max()))
        if hi - lo <= 20:
            ax.set_xticks(np.arange(lo, hi + 1, dtype=int))
    ax.legend(loc="lower right")
    pps.polish_axes(ax, grid_axis="x")
    pps.save_figure(fig, Path(out) / "figures" / "reviewer" / "formal38_connected_components", dpi=FIGURE_DPI)


def _write_structural_summary(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    ok = df[df["status"].astype(str) == "ok"].copy()
    rows: List[Dict] = []
    if ok.empty:
        summary = pd.DataFrame()
    else:
        rel = pd.to_numeric(ok["final_components"], errors="coerce") - pd.to_numeric(ok["K"], errors="coerce")
        rows.extend([
            {"item": "datasets", "value": int(len(ok))},
            {"item": "final_components_equal_K", "value": int((rel == 0).sum())},
            {"item": "final_components_less_than_K", "value": int((rel < 0).sum())},
            {"item": "final_components_greater_than_K", "value": int((rel > 0).sum())},
        ])
        for mode, count in ok["graph_mode"].fillna("unknown").value_counts().items():
            rows.append({"item": f"graph_mode::{mode}", "value": int(count)})
        for mode, count in ok["partition_mode"].fillna("unknown").value_counts().items():
            rows.append({"item": f"partition_mode::{mode}", "value": int(count)})
        summary = pd.DataFrame(rows)
    atomic_csv(summary, Path(out) / "reviewer_tables" / "graph_connectivity_summary.csv")
    return summary


def run_structural(root: Path, out: Path, fresh: bool = False) -> pd.DataFrame:
    out = Path(out)
    table = out / "reviewer_tables" / "formal38_graph_connectivity.csv"
    old = pd.DataFrame()
    if table.exists() and not fresh:
        with contextlib.suppress(Exception):
            old = pd.read_csv(table)
    rows = old.to_dict("records") if not old.empty else []
    done = set()
    if not old.empty and {"dataset", "status"}.issubset(old.columns):
        done = set(old.loc[old["status"].astype(str) == "ok", "dataset"].astype(str))

    tasks = exp.resolve_formal_datasets(Path(root), strict=True)
    print(f"Formal-38 graph connectivity diagnostics: {len(tasks)} datasets")
    for i, (suite, dataset, path) in enumerate(tasks, 1):
        if dataset in done and not fresh:
            print(f"  [{i:02d}/{len(tasks):02d}] {dataset}: already complete")
            continue
        row = {"suite": suite, "dataset": dataset, "status": "error", "error": ""}
        try:
            X, y = load_formal_dataset(path, suite, dataset)
            K = exp.canonical_K(y)
            t0 = time.perf_counter()
            model = exp.core.Base(K, scale_data=True)
            pred = model.fit_predict(X)
            row = _structural_row(suite, dataset, X, y, model, pred, time.perf_counter() - t0)
            print(
                f"  [{i:02d}/{len(tasks):02d}] {dataset:<18s} "
                f"K={K:<3d} finalCC={row['final_components']} graph={row['graph_mode']} partition={row['partition_mode']}"
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  [{i:02d}/{len(tasks):02d}] {dataset}: ERROR {row['error']}")
        rows = [r for r in rows if str(r.get("dataset")) != dataset]
        rows.append(row)
        atomic_csv(pd.DataFrame(rows).sort_values(["suite", "dataset"]), table)

    df = pd.DataFrame(rows)
    _write_structural_summary(df, out)
    _plot_connected_components(df, out)
    return df


def _plot_k_ari(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"].astype(str) == "ok"].copy()
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.05))
    styles = (
        ("Real", pps.COLORS["primary"], "o"),
        ("Synthetic", pps.COLORS["teal"], "s"),
    )
    for suite, color, marker in styles:
        z = ok[ok["suite"] == suite]
        if z.empty:
            continue
        agg = z.groupby("delta_K")["ARI"].agg(["mean", "std"]).reindex([-1, 0, 1])
        x = agg.index.to_numpy(float)
        mean = agg["mean"].to_numpy(float)
        std = agg["std"].fillna(0).to_numpy(float)
        ax.fill_between(x, np.clip(mean - std, -1, 1), np.clip(mean + std, -1, 1),
                        color=pps.lighten(color, 0.76), alpha=0.7, linewidth=0)
        ax.plot(x, mean, color=color, marker=marker, linewidth=2.0, markersize=5.5, label=suite)
    ax.axvline(0.0, color=pps.COLORS["dark"], linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks([-1, 0, 1], ["K−1", "K", "K+1"])
    ax.set_xlabel("Number of clusters used for repartitioning")
    ax.set_ylabel("ARI")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    pps.polish_axes(ax, grid_axis="y")
    pps.save_figure(fig, Path(out) / "figures" / "reviewer" / "formal38_k_sensitivity_ari", dpi=FIGURE_DPI)


def _write_k_branch_summary(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    ok = df[df["status"].astype(str) == "ok"].copy()
    rows = []
    for dk in (-1, 0, 1):
        d = ok[ok["delta_K"] == dk]
        for mode, count in d["graph_mode"].fillna("unknown").value_counts().items():
            rows.append({"delta_K": dk, "branch_type": "graph_mode", "branch": mode, "count": int(count)})
        for mode, count in d["partition_mode"].fillna("unknown").value_counts().items():
            rows.append({"delta_K": dk, "branch_type": "partition_mode", "branch": mode, "count": int(count)})
        rel = pd.to_numeric(d["selected_components"], errors="coerce") - pd.to_numeric(d["used_K"], errors="coerce")
        rows.extend([
            {"delta_K": dk, "branch_type": "component_relation", "branch": "components=used_K", "count": int((rel == 0).sum())},
            {"delta_K": dk, "branch_type": "component_relation", "branch": "components<used_K", "count": int((rel < 0).sum())},
            {"delta_K": dk, "branch_type": "component_relation", "branch": "components>used_K", "count": int((rel > 0).sum())},
        ])
    out_df = pd.DataFrame(rows)
    atomic_csv(out_df, Path(out) / "reviewer_tables" / "k_sensitivity_branch_activation.csv")
    return out_df


def run_k_sensitivity_full38(root: Path, out: Path, fresh: bool = False) -> pd.DataFrame:
    out = Path(out)
    table = out / "reviewer_tables" / "formal38_k_sensitivity.csv"
    old = pd.DataFrame()
    if table.exists() and not fresh:
        with contextlib.suppress(Exception): old = pd.read_csv(table)
    rows = old.to_dict("records") if not old.empty else []
    done = set()
    if not old.empty and {"dataset", "delta_K", "status"}.issubset(old.columns):
        ok = old[old["status"].astype(str) == "ok"]
        done = {(str(r.dataset), int(r.delta_K)) for r in ok.itertuples()}

    tasks = exp.resolve_formal_datasets(Path(root), strict=True)
    print(f"Formal-38 K sensitivity: {len(tasks)} datasets x K-1/K/K+1")
    for i, (suite, dataset, path) in enumerate(tasks, 1):
        wanted = [dk for dk in (-1, 0, 1) if (dataset, dk) not in done]
        if not wanted and not fresh:
            print(f"  [{i:02d}/{len(tasks):02d}] {dataset}: already complete")
            continue
        try:
            X, y = load_formal_dataset(path, suite, dataset)
            true_K = exp.canonical_K(y)
            model = exp.core.Base(true_K, scale_data=True)
            t0 = time.perf_counter(); model.fit(X); fit_sec = time.perf_counter() - t0
            for dk in (-1, 0, 1):
                if (dataset, dk) in done and not fresh:
                    continue
                used_K = max(1, true_K + dk)
                row = {"suite": suite, "dataset": dataset, "true_K": true_K, "used_K": used_K,
                       "delta_K": dk, "status": "error", "error": "", "base_fit_sec": fit_sec}
                try:
                    t1 = time.perf_counter(); pred = model.repartition(used_K); rep_sec = time.perf_counter() - t1
                    metrics = exp.evaluate(y, pred)
                    diag = model.diagnostics_ or {}; sg = diag.get("sample_graph", {}) or {}
                    row.update({
                        "ARI": metrics["ARI"], "ACC": metrics["ACC"], "NMI": metrics["NMI"],
                        "repartition_sec": rep_sec,
                        "graph_mode": sg.get("mode"),
                        "reciprocal_components": sg.get("reciprocal_components"),
                        "completed_components": sg.get("completed_components"),
                        "selected_components": sg.get("components"),
                        "partition_mode": diag.get("partition_mode"),
                        "isolated_vertices": sg.get("isolated_vertices"),
                        "status": "ok", "error": "",
                    })
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows = [r for r in rows if not (str(r.get("dataset")) == dataset and int(r.get("delta_K", 999)) == dk)]
                rows.append(row)
                atomic_csv(pd.DataFrame(rows).sort_values(["suite", "dataset", "delta_K"]), table)
            print(f"  [{i:02d}/{len(tasks):02d}] {dataset:<18s} base fit={fit_sec:.3f}s")
        except Exception as exc:
            print(f"  [{i:02d}/{len(tasks):02d}] {dataset}: ERROR {type(exc).__name__}: {exc}")

    df = pd.DataFrame(rows)
    _write_k_branch_summary(df, out)
    _plot_k_ari(df, out)
    return df


def _finite_sparse(A) -> bool:
    if A is None:
        return False
    if issparse(A):
        return bool(np.all(np.isfinite(A.data)))
    return bool(np.all(np.isfinite(np.asarray(A))))


def _edgecase_cases() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    # Values are deterministic and deliberately include exact degeneracies.
    base = np.array([
        [0.0, 0.0], [0.0, 0.0], [0.05, 0.02], [0.08, 0.01],
        [1.0, 1.0], [1.0, 1.0], [0.95, 1.02], [1.03, 0.97],
    ], dtype=float)
    y2 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    zero_var = np.column_stack([base, np.ones(len(base))])
    duplicated = np.repeat(base, 2, axis=0)
    ydup = np.repeat(y2, 2)
    constant = np.zeros((8, 4), dtype=float)
    y1 = np.zeros(8, dtype=int)
    tiny = base.copy()
    tiny[:, 1] *= np.nextafter(1.0, 2.0) - 1.0
    return [
        ("duplicate_zero_distance", base, y2),
        ("zero_variance_feature", zero_var, y2),
        ("repeated_duplicate_rows", duplicated, ydup),
        ("all_identical_one_cluster", constant, y1),
        ("near_machine_spacing_coordinate", tiny, y2),
    ]


def run_numerical_edgecases(out: Path, fresh: bool = False) -> pd.DataFrame:
    out = Path(out)
    table = out / "reviewer_tables" / "numerical_edgecase_validation.csv"
    rows = []
    print("Numerical edge-case validation")
    for name, X, y in _edgecase_cases():
        K = int(len(np.unique(y)))
        row = {
            "case": name, "n_samples": len(X), "n_features": X.shape[1], "K": K,
            "machine_epsilon": exp.core.EPS,
            "positive_floor": exp.core.POSITIVE_FLOOR,
            "status": "error", "error": "",
        }
        try:
            model = exp.core.Base(K, scale_data=True)
            pred = model.fit_predict(X)
            metrics = exp.evaluate(y, pred)
            diag = model.diagnostics_ or {}; sg = diag.get("sample_graph", {}) or {}
            row.update({
                "labels_finite": bool(np.all(np.isfinite(np.asarray(pred, dtype=float)))),
                "graph_finite": _finite_sparse(getattr(model, "graph_", None)),
                "base_graph_finite": _finite_sparse(getattr(model, "base_graph_", None)),
                "reciprocal_graph_finite": _finite_sparse(getattr(model, "reciprocal_graph_", None)),
                "completed_graph_finite": _finite_sparse(getattr(model, "completed_graph_", None)),
                "selected_components": sg.get("components"),
                "isolated_vertices": sg.get("isolated_vertices"),
                "ARI": metrics["ARI"], "ACC": metrics["ACC"], "NMI": metrics["NMI"],
                "status": "ok", "error": "",
            })
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"  {name:<34s} {row['status']} {row.get('error','')}")
    df = pd.DataFrame(rows)
    atomic_csv(df, table)
    return df


def run_all(root: Path, out: Path, fresh: bool = False) -> None:
    run_structural(root, out, fresh=fresh)
    run_k_sensitivity_full38(root, out, fresh=fresh)
    run_numerical_edgecases(out, fresh=fresh)


def parse_args():
    p = argparse.ArgumentParser(description="Reviewer-specific MDL-GBTRSC diagnostics")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--suite", nargs="+", choices=("all", "structural", "k", "numerical"), default=["all"])
    p.add_argument("--fresh", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    suites = ["structural", "k", "numerical"] if "all" in args.suite else list(dict.fromkeys(args.suite))
    args.out.mkdir(parents=True, exist_ok=True)
    if "structural" in suites:
        run_structural(args.root, args.out, fresh=args.fresh)
    if "k" in suites:
        run_k_sensitivity_full38(args.root, args.out, fresh=args.fresh)
    if "numerical" in suites:
        run_numerical_edgecases(args.out, fresh=args.fresh)


if __name__ == "__main__":
    main()
