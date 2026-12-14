"""Run the benchmark or selected experiments."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "benchmark")
    p.add_argument("--suite", nargs="+", default=["benchmark"],
                   choices=["benchmark", "ablation", "split", "structural", "k", "numerical", "runtime", "scaling"])
    a = p.parse_args()
    subprocess.run([sys.executable, str(ROOT / "Benchmark/main/run.py"),
                    "--root", str(a.datasets.resolve()), "--out", str(a.out.resolve()),
                    "--suite", *a.suite], check=True)
    if "benchmark" in a.suite:
        subprocess.run([sys.executable, str(ROOT / "Benchmark/statistical_analysis.py"),
                        "--trials", str(a.out.resolve() / "benchmark/benchmark_trials_builtin.csv"),
                        "--out", str(a.out.resolve()), "--no-plots"], check=True)
