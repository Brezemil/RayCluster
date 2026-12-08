# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""scikit-learn adapter: DBSCAN spatial clustering and (m - 1)-NN elbow statistics."""

from __future__ import annotations

import numpy as np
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


def sorted_knn_distances(xy: Points2D, min_samples: int) -> tuple[Float64Array, int, float]:
    """Compute sorted ``(min_samples - 1)``-NN distance curve and Kneedle elbow estimate.

    In Ester et al. (1996) DBSCAN, ``min_samples = m`` includes the query point itself, so core-point
    reachability corresponds to the ``neighbor_rank = max(1, m - 1)``-th distinct nearest neighbor.
    """
    pts = as_points2d(xy)
    neighbor_rank = max(1, int(min_samples) - 1)
    if len(pts) <= neighbor_rank:
        return np.zeros(0, dtype=np.float64), 0, 0.0
    nbrs = NearestNeighbors(n_neighbors=neighbor_rank + 1).fit(pts)
    dists_raw, _ = nbrs.kneighbors(pts)
    k_dists = np.ascontiguousarray(
        np.sort(np.asarray(dists_raw[:, neighbor_rank], dtype=np.float64))
    )
    x_norm = np.linspace(0.0, 1.0, len(k_dists), dtype=np.float64)
    span = float(k_dists[-1] - k_dists[0])
    y_norm = (k_dists - k_dists[0]) / (span if span > 1e-9 else 1.0)
    diff = x_norm - y_norm
    elbow_idx = int(np.argmax(diff)) if float(np.max(diff)) > 0.0 else int(np.argmax(np.abs(diff)))
    return k_dists, elbow_idx, float(k_dists[elbow_idx])
