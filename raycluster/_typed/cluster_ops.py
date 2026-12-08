# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""scikit-learn and SciPy adapter: DBSCAN spatial clustering and k-NN elbow statistics."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]
from sklearn.cluster import DBSCAN  # type: ignore[import-untyped]
from sklearn.neighbors import NearestNeighbors  # type: ignore[import-untyped]

from raycluster.types import Float64Array, Int64Array, Points2D, as_points2d


def run_dbscan_2d(xy: Points2D, eps_m: float, min_samples: int) -> Int64Array:
    """Cluster 2D UTM ``(N, 2)`` coordinates via DBSCAN, returning cluster IDs (``-1`` = noise)."""
    pts = as_points2d(xy)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.int64)
    model = DBSCAN(eps=float(eps_m), min_samples=int(min_samples), metric="euclidean")
    labels = model.fit_predict(pts)
    return np.ascontiguousarray(np.asarray(labels, dtype=np.int64))


def pairwise_distances_2d(pts_a: Points2D, pts_b: Points2D) -> Float64Array:
    """Compute pairwise Euclidean distance matrix between two ``(M, 2)`` and ``(N, 2)`` point sets."""
    a = as_points2d(pts_a)
    b = as_points2d(pts_b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    return np.ascontiguousarray(np.asarray(cdist(a, b, metric="euclidean"), dtype=np.float64))


def sorted_knn_distances(xy: Points2D, k: int) -> tuple[Float64Array, int, float]:
    """Compute sorted k-NN distance curve and geometric knee inflection point ``(curve, idx, eps_m)``."""
    pts = as_points2d(xy)
    if len(pts) <= k:
        return np.zeros(0, dtype=np.float64), 0, 0.0
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(pts)
    dists_raw, _ = nbrs.kneighbors(pts)
    k_dists = np.ascontiguousarray(np.sort(np.asarray(dists_raw[:, k], dtype=np.float64)))
    x_norm = np.linspace(0.0, 1.0, len(k_dists), dtype=np.float64)
    span = float(k_dists[-1] - k_dists[0])
    y_norm = (k_dists - k_dists[0]) / (span if span > 1e-9 else 1.0)
    elbow_idx = int(np.argmax(np.abs(x_norm - y_norm) / np.sqrt(2.0)))
    return k_dists, elbow_idx, float(k_dists[elbow_idx])
