"""Run supplementary experiments."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "supplementary_runs")
    p.add_argument("--experiment", default="all", choices=["all","benchmark","variance","scale","ablation","imbalance"])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    subprocess.run([sys.executable, str(ROOT / "Benchmark/supplementary/experiments.py"),
                    "--data-root", str(a.datasets.resolve()), "--out", str(a.out.resolve()),
                    "--experiment", a.experiment, "--workers", str(a.workers),
                    "--imbalance-n", "384", "768", "1536", "--no-plots"], check=True)
