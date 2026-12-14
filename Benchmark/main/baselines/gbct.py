# -*- coding: utf-8 -*-
"""Thin adapter around the supplied GBCT source for 20-seed reviewer trials.

The GBCT algorithm itself is preserved.  Only the fixed KMeans random states in
GranularBallGeneration are externalized as a trial seed.  seed=0 reproduces the
original source's random states 0, 1, and 5 exactly; seed=s uses s+0, s+1, s+5.
"""
from __future__ import annotations

import contextlib
import io
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent / "GBCT_official"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import GBC.GranularBallGeneration as _gb_generation  # noqa: E402
from ball_divide_cluster_final import divide_ball_GBC_y  # noqa: E402


def run_gbct(
    X: np.ndarray,
    n_clusters: int,
    *,
    random_state: int = 0,
    suppress_source_output: bool = True,
) -> Tuple[np.ndarray, Dict]:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("GBCT expects a 2-D feature matrix.")
    if X.shape[0] < 2:
        raise ValueError("GBCT requires at least two samples.")

    seed = int(random_state)
    _gb_generation.set_trial_seed(seed)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if suppress_source_output:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                pred = divide_ball_GBC_y(X, int(n_clusters), False)
        else:
            pred = divide_ball_GBC_y(X, int(n_clusters), False)

    pred = np.asarray(pred, dtype=int).ravel()
    if pred.size != X.shape[0]:
        raise RuntimeError(f"GBCT prediction size mismatch: expected {X.shape[0]}, got {pred.size}.")

    diag = {
        "random_state": seed,
        "random_state_mapping": f"({seed}+0, {seed}+1, {seed}+5)",
        "minimum_ball": 2,
        "percent_avg": 0.2,
        "predicted_K": int(np.unique(pred).size),
        "source_protocol": "supplied GBCT source; only fixed KMeans RNG states externalized",
        "source_warning_count": int(len(caught)),
        "source_warnings": sorted(set(str(w.message) for w in caught)),
    }
    return pred, diag


if __name__ == "__main__":
    from sklearn.datasets import make_moons
    X, _ = make_moons(n_samples=300, noise=0.05, random_state=0)
    y0, d0 = run_gbct(X, 2, random_state=0)
    y1, d1 = run_gbct(X, 2, random_state=1)
    print("seed0 K:", len(np.unique(y0)), d0)
    print("seed1 K:", len(np.unique(y1)), d1)
