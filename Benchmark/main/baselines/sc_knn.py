# -*- coding: utf-8 -*-
"""SC-kNN baseline used by the MDL-GBTRSC reviewer experiments.

The benchmark adapter preserves the supplied implementation.
This wrapper fixes the source-level hard-coded 15-NN inconsistency by honoring
the n_neighbors argument (formal protocol: 10) and exposes random_state so the
caller can run seeds 0..19 and report mean +/- sample std.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering


def run_sc_knn(X, n_clusters, n_neighbors=10, random_state=0):
    X = np.asarray(X, dtype=float)
    k = min(int(n_neighbors), max(1, X.shape[0] - 1))
    model = SpectralClustering(
        n_clusters=int(n_clusters),
        affinity="nearest_neighbors",
        n_neighbors=k,
        assign_labels="discretize",
        random_state=int(random_state),
    )
    labels = model.fit_predict(X)
    return labels, {"n_neighbors": k, "random_state": int(random_state)}
