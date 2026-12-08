# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Shapely adapter: polygon repair, area, IoU, and Labelme AI-Mask exterior contours."""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely  # type: ignore[import-untyped]
from PIL import Image
from shapely.geometry import Polygon  # type: ignore[import-untyped]
from shapely.ops import unary_union  # type: ignore[import-untyped]

from raycluster._typed.raster import polygonize_binary_mask
from raycluster.types import Points2D, as_points2d


def _polygon_parts(geom: Any) -> list[Any]:
    if geom is None or geom.is_empty:
        return []
    gtype = str(geom.geom_type)
    if gtype == "Polygon":
        return [geom]
    if gtype in ("MultiPolygon", "GeometryCollection"):
        parts: list[Any] = []
        for g in geom.geoms:
            parts.extend(_polygon_parts(g))
        return parts
    return []


def _exterior(poly: Any) -> Points2D:
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)
    return as_points2d(coords[:-1, :2])


def repair_ring(ring: Points2D) -> list[Points2D]:
    """Repair possibly self-intersecting rings into valid simple polygon rings."""
    pts = as_points2d(ring)
    if len(pts) < 3:
        return []
    geom: Any = Polygon(pts)
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return [_exterior(p) for p in _polygon_parts(geom) if float(p.area) > 0.0]


def ring_area(ring: Points2D) -> float:
    """Area of valid enclosed region (repairs bowties first)."""
    pts = as_points2d(ring)
    if len(pts) < 3:
        return 0.0
    geom: Any = Polygon(pts)
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return float(geom.area)


def polygon_iou(ring_a: Points2D, ring_b: Points2D) -> float:
    """Compute exact 2D polygon Intersection-over-Union with AABB fast reject."""
    pts_a = as_points2d(ring_a)
    pts_b = as_points2d(ring_b)
    if len(pts_a) < 3 or len(pts_b) < 3:
        return 0.0
    min_a, max_a = np.min(pts_a, axis=0), np.max(pts_a, axis=0)
    min_b, max_b = np.min(pts_b, axis=0), np.max(pts_b, axis=0)
    if max_a[0] <= min_b[0] or max_b[0] <= min_a[0] or max_a[1] <= min_b[1] or max_b[1] <= min_a[1]:
        return 0.0

    geom_a: Any = Polygon(pts_a)
    if not geom_a.is_valid:
        geom_a = shapely.make_valid(geom_a)
    geom_b: Any = Polygon(pts_b)
    if not geom_b.is_valid:
        geom_b = shapely.make_valid(geom_b)

    area_a = float(geom_a.area)
    area_b = float(geom_b.area)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter = float(geom_a.intersection(geom_b).area)
    if inter <= 0.0:
        return 0.0
    union = area_a + area_b - inter
    return float(min(1.0, max(0.0, inter / union))) if union > 0.0 else 0.0


def union_footprints(rings: Sequence[Points2D], cx: float, cy: float) -> Points2D:
    """Merge valid polygons into a single exterior ring (convex hull if disjoint)."""
    polys: list[Any] = []
    for ring in rings:
        for clean in repair_ring(as_points2d(ring)):
            g: Any = Polygon(clean)
            if not g.is_valid:
                g = shapely.make_valid(g)
            if float(g.area) > 1e-6:
                polys.append(g)
    if not polys:
        return as_points2d(
            np.array(
                [[cx - 0.25, cy], [cx, cy - 0.25], [cx + 0.25, cy], [cx, cy + 0.25]],
                dtype=np.float64,
            )
        )
    merged: Any = unary_union(polys)
    parts = _polygon_parts(merged)
    if len(parts) == 1:
        return _exterior(parts[0])
    hull: Any = merged.convex_hull
    hull_parts = _polygon_parts(hull)
    if hull_parts:
        return _exterior(max(hull_parts, key=lambda p: float(p.area)))
    return _exterior(max(parts, key=lambda p: float(p.area)))


def decode_mask_to_exterior_ring(
    mask_b64: str,
    origin_xy: tuple[float, float],
    min_area_px: float = 4.0,
) -> Points2D | None:
    """Decode a Labelme base64 PNG mask string into the largest exterior polygon ring."""
    if not mask_b64:
        return None
    try:
        raw = base64.b64decode(mask_b64)
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
    except Exception:
        return None
    binary = np.where(arr > 0, np.uint8(1), np.uint8(0))
    rings = polygonize_binary_mask(binary)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    best: Points2D | None = None
    best_area = 0.0
    for r in rings:
        shifted = as_points2d(np.column_stack([r[:, 0] + ox, r[:, 1] + oy]))
        area = ring_area(shifted)
        if area >= min_area_px and area > best_area:
            best_area = area
            best = shifted
    return best
