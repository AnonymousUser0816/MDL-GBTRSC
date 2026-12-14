# -*- coding: utf-8 -*-
"""One-click reviewer-complete experiment orchestration for MDL-GBTRSC R5.10.2.

The orchestration is modular by design. Every suite writes to its own directory,
uses checkpoints, and can be run independently. Paper figures are deliberately
single-axis and limited to the reviewer-essential evidence; complete numerical
results remain in CSV tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

import benchmark as mainexp
import ablation as ablation
import scalability as scalability
import diagnostics as reviewer

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets"
DEFAULT_OUT = HERE / "R5_10_2_Reviewer_Complete_Results"

DEFAULT_SUITES = (
    "benchmark",
    "split",
    "structural",
    "k",
    "numerical",
    "ablation",
    "runtime",
    "scaling",
    "stats",
)


def _load_benchmark_summary(out: Path) -> pd.DataFrame:
    candidates = [
        out / "benchmark" / "benchmark_dataset_mean_std_builtin.csv",
        out / "benchmark" / "benchmark_dataset_mean_std_all_methods.csv",
    ]
    for p in candidates:
        if p.exists():
            return pd.read_csv(p)
    return pd.DataFrame()


def run_selected(
    root: Path,
    out: Path,
    suites,
    *,
    fresh: bool = False,
    runtime_repeats: int = 5,
    scaling_repeats: int = 3,
    max_n=None,
    max_d=None,
    max_joint_cells=None,
    ablation_resume=None,
):
    out.mkdir(parents=True, exist_ok=True)
    suites = list(DEFAULT_SUITES) if "all" in suites else list(dict.fromkeys(suites))

    summary = pd.DataFrame()
    if "benchmark" in suites:
        trials = mainexp.run_benchmark(root, out / "benchmark", fresh=fresh)
        summary = mainexp.write_benchmark_summaries(trials, out / "benchmark")
        mainexp.plot_benchmark_runtime(summary, out)
        mainexp.write_reviewer_tables(summary, out)

    if "split" in suites:
        d = out / "revision_diagnostics"; d.mkdir(parents=True, exist_ok=True)
        split_csv = d / "revision_split.csv"
        split_df = mainexp.core.run_revision_split(root, split_csv)
        mainexp.plot_split_search(split_df, out)

    if "structural" in suites:
        reviewer.run_structural(root, out, fresh=fresh)

    if "k" in suites:
        reviewer.run_k_sensitivity_full38(root, out, fresh=fresh)

    if "numerical" in suites:
        reviewer.run_numerical_edgecases(out, fresh=fresh)

    if "ablation" in suites:
        ablation.run_ablation_standalone(
            root=root,
            out=out / "ablation",
            fresh=fresh,
            scope="all",
            resume_from=ablation_resume,
            allow_missing=False,
        )

    if "runtime" in suites:
        mainexp.run_repeated_runtime(root, out, repeats=max(1, int(runtime_repeats)), fresh=fresh)

    if "scaling" in suites:
        scalability.run_scalability(
            out=out / "scalability",
            suites=("n", "d", "joint"),
            repeats=max(1, int(scaling_repeats)),
            max_n=max_n,
            max_d=max_d,
            max_joint_cells=max_joint_cells,
            fresh=fresh,
        )

    if "stats" in suites:
        if summary.empty:
            summary = _load_benchmark_summary(out)
        if summary.empty:
            raise FileNotFoundError(
                "Statistics requested but no benchmark summary was found. Run --suite benchmark stats, or run benchmark first."
            )
        mainexp.run_statistics(summary, out, draw_cd=True)
        mainexp.plot_benchmark_runtime(summary, out)
        mainexp.write_reviewer_tables(summary, out)

    mainexp.write_figure_index(out)


def parse_args():
    p = argparse.ArgumentParser(description="MDL-GBTRSC reviewer-complete single-figure experiment suite")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--suite", nargs="+", default=["all"],
        choices=("all",) + DEFAULT_SUITES,
        help="Run all reviewer suites or selected independent suites.",
    )
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--runtime-repeats", type=int, default=5)
    p.add_argument("--scaling-repeats", type=int, default=3)
    p.add_argument("--max-n", type=int, default=None)
    p.add_argument("--max-d", type=int, default=None)
    p.add_argument("--max-joint-cells", type=int, default=None)
    p.add_argument(
        "--ablation-resume", type=Path, default=None,
        help="Optional previous revision_ablation.csv. Metric-only rows are reused only when reviewer mechanism fields are already present.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 94)
    print("MDL-GBTRSC R5.10.2 -- reviewer-complete single-figure experiment package")
    print(f"Dataset root : {args.root}")
    print(f"Output root  : {args.out}")
    print(f"Suites       : {', '.join(args.suite)}")
    print("Figures      : single-axis only; complete evidence remains in CSV tables")
    print("=" * 94)
    run_selected(
        args.root,
        args.out,
        args.suite,
        fresh=args.fresh,
        runtime_repeats=args.runtime_repeats,
        scaling_repeats=args.scaling_repeats,
        max_n=args.max_n,
        max_d=args.max_d,
        max_joint_cells=args.max_joint_cells,
        ablation_resume=args.ablation_resume,
    )


if __name__ == "__main__":
    main()
