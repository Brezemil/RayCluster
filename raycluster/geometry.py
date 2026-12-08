"""Pure-NumPy 2D polygon geometry utilities."""

from __future__ import annotations

import math

import numpy as np

from raycluster.types import BoolMask, Float64Array, Points2D, as_points2d


def densify_ring(ring: Points2D, step_px: float = 10.0) -> Points2D:
    """Insert samples along every edge of a closed ring so spacing never exceeds ``step_px``."""
    pts = as_points2d(ring)
    if step_px <= 0.0:
        raise ValueError("step_px must be positive")
    if len(pts) < 2:
        return pts.copy()
    nxt = np.roll(pts, -1, axis=0)
    out: list[Points2D] = []
    for a, b in zip(pts, nxt, strict=True):
        diff = b - a
        length = math.hypot(float(diff[0]), float(diff[1]))
        n = max(1, int(np.ceil(length / step_px)))
        t = np.arange(n, dtype=np.float64) / n
        out.append(a[None, :] + t[:, None] * diff[None, :])
    return np.concatenate(out, axis=0)


def points_in_ring(points: Points2D, ring: Points2D) -> BoolMask:
    """Vectorized even-odd point-in-polygon test against an implicitly closed 2D ring."""
    pts = as_points2d(points)
    poly = as_points2d(ring)
    m = len(pts)
    if m == 0 or len(poly) < 3:
        return np.zeros(m, dtype=np.bool_)

    nxt = np.roll(poly, -1, axis=0)
    px = pts[:, 0:1]
    py = pts[:, 1:2]
    x1 = poly[:, 0][None, :]
    y1 = poly[:, 1][None, :]
    x2 = nxt[:, 0][None, :]
    y2 = nxt[:, 1][None, :]

    cond_y = (y1 > py) != (y2 > py)
    dy = y2 - y1
    safe_dy = np.where(np.abs(dy) > 0.0, dy, 1.0)
    x_intersect = x1 + (py - y1) * (x2 - x1) / safe_dy
    crossings = cond_y & (px < x_intersect)
    inside = (np.count_nonzero(crossings, axis=1) % 2) == 1
    return np.asarray(inside, dtype=np.bool_)


def shoelace_area(ring: Points2D) -> float:
    """Unsigned planar polygon area using the shoelace formula."""
    pts = as_points2d(ring)
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def pairwise_distances_2d(pts_a: Points2D, pts_b: Points2D) -> Float64Array:
    """Compute pairwise Euclidean distance matrix between ``(M, 2)`` and ``(N, 2)`` point sets."""
    a = as_points2d(pts_a)
    b = as_points2d(pts_b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    return np.ascontiguousarray(
        np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]),
        dtype=np.float64,
    )


def diamond_ring(cx: float, cy: float, radius_m: float = 0.25) -> Points2D:
    """Construct a minimal 4-vertex fallback diamond polygon centered at ``(cx, cy)``."""
    return as_points2d(
        np.array(
            [
                [cx - radius_m, cy],
                [cx, cy - radius_m],
                [cx + radius_m, cy],
                [cx, cy + radius_m],
            ],
            dtype=np.float64,
        )
    )
