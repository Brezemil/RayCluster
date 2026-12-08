"""Multi-ray distortion-aware and center-ray 3D casting onto ODM meshes + GT 3D clustering."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from raycluster._typed.cluster_ops import run_dbscan_2d
from raycluster._typed.o3d import MeshScene
from raycluster._typed.odm import ProjectFrame
from raycluster._typed.shapes import repair_ring, ring_area, union_footprints
from raycluster.camera import View
from raycluster.config import RaycastMode
from raycluster.geometry import densify_ring, points_in_ring
from raycluster.io import DatasetSplitData, Detection2D, ExternalGT3D, TileOrigin
from raycluster.types import BoolMask, Float64Array, Points2D, Points3D, as_points2d, as_points3d

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RaycastedDetection:
    """3D intersection of a single tile-local 2D detection projected into UTM coordinates."""

    detection: Detection2D
    split: str
    centroid_utm: tuple[float, float, float]
    camera_center_utm: tuple[float, float, float]
    footprint_utm: Points2D
    ray_hits_utm: Points3D
    view_name: str
    bbox_cam_px: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class GTCluster3D:
    """Canonical ground-truth 3D object reference for spatial clustering evaluation."""

    gt_id: str
    split: str
    class_name: str
    centroid_utm: tuple[float, float, float]
    radius_m: float
    footprint_utm: Points2D | None
    member_raycasts: tuple[RaycastedDetection, ...] = ()


def _fallback_diamond(cx: float, cy: float, radius_m: float = 0.25) -> Points2D:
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


def _largest_repaired_footprint(pts_xy_utm: Points2D, cx: float, cy: float) -> Points2D:
    clean = as_points2d(pts_xy_utm)
    if len(clean) >= 3:
        repaired = repair_ring(clean)
        if repaired:
            best = max(repaired, key=ring_area)
            if ring_area(best) > 1e-6:
                return best
    return _fallback_diamond(cx, cy, radius_m=0.25)


def _sample_interior_grid(ring_cam: Points2D) -> Points2D:
    mn = np.min(ring_cam, axis=0)
    mx = np.max(ring_cam, axis=0)
    w = max(float(mx[0] - mn[0]), 1.0)
    h = max(float(mx[1] - mn[1]), 1.0)
    nx = max(2, min(7, int(w / 18.0) + 2))
    ny = max(2, min(7, int(h / 18.0) + 2))
    xs = np.linspace(float(mn[0]), float(mx[0]), nx, dtype=np.float64)
    ys = np.linspace(float(mn[1]), float(mx[1]), ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    cand = as_points2d(np.column_stack([gx.ravel(), gy.ravel()]))
    inside = points_in_ring(cand, ring_cam)
    return cand[inside]


def _mad_foreground_mask(
    depths: Float64Array, min_tol_m: float = 2.0, n_sigma: float = 3.0
) -> BoolMask:
    valid: BoolMask = np.asarray(np.isfinite(depths) & (depths > 0.0), dtype=np.bool_)
    n_valid = int(np.count_nonzero(valid))
    if n_valid < 5:
        return valid
    d_ok = depths[valid]
    med = float(np.median(d_ok))
    mad = float(np.median(np.abs(d_ok - med)))
    tol = max(1.4826 * mad * n_sigma, min_tol_m)
    filtered: BoolMask = np.asarray(valid & (np.abs(depths - med) <= tol), dtype=np.bool_)
    if int(np.count_nonzero(filtered)) >= 3:
        return filtered
    return valid


class TileRaycaster:
    """Projects tile-space detections through calibrated ODM views onto a triangle mesh."""

    def __init__(
        self,
        scene: MeshScene,
        views: dict[str, View],
        project_frame: ProjectFrame,
    ) -> None:
        self.scene = scene
        self.views = views
        self.project_frame = project_frame
        self._lookup: dict[str, tuple[str, View]] = {}
        for name, view in views.items():
            p = Path(name)
            keys = {name, name.lower(), p.name, p.name.lower(), p.stem, p.stem.lower()}
            for key in keys:
                self._lookup.setdefault(key, (name, view))

    def resolve_view(self, source_image: str) -> tuple[str, View] | None:
        """Resolve a tile's ``source_image`` name or stem against loaded OpenSfM shots."""
        p = Path(source_image)
        for cand in (
            source_image,
            source_image.lower(),
            p.name,
            p.name.lower(),
            p.stem,
            p.stem.lower(),
        ):
            hit = self._lookup.get(cand)
            if hit is not None:
                return hit
        # Also match if candidate stem carries a split prefix
        low_stem = p.stem.lower()
        for pref in ("train-", "val-", "test-"):
            if low_stem.startswith(pref):
                stripped = low_stem[len(pref) :]
                hit = self._lookup.get(stripped)
                if hit is not None:
                    return hit
        return None

    @staticmethod
    def tile_to_cam_px(pts_tile: Points2D, origin: TileOrigin) -> Points2D:
        """Map tile-local pixel coordinates to full parent ODM camera coordinates."""
        pts = as_points2d(pts_tile)
        sx = float(origin.read_w) / float(max(1, origin.out_w))
        sy = float(origin.read_h) / float(max(1, origin.out_h))
        out = np.empty_like(pts, dtype=np.float64)
        out[:, 0] = float(origin.x0) + pts[:, 0] * sx
        out[:, 1] = float(origin.y0) + pts[:, 1] * sy
        return as_points2d(out)

    def _raycast_center(
        self,
        det: Detection2D,
        origin: TileOrigin,
        view_name: str,
        view: View,
        ring_cam: Points2D,
        split: str,
    ) -> RaycastedDetection | None:
        bx0, by0, bx1, by1 = det.bbox_xyxy_tile
        center_tile = as_points2d(
            np.array([[0.5 * (bx0 + bx1), 0.5 * (by0 + by1)]], dtype=np.float64)
        )
        corners_tile = as_points2d(
            np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64)
        )
        pts_cam = self.tile_to_cam_px(np.vstack([center_tile, corners_tile]), origin)
        origins, dirs = view.pixel_rays(pts_cam)
        depths = self.scene.cast_rays(origins, dirs)

        valid_center = bool(np.isfinite(depths[0]) and depths[0] > 0.0)
        corner_valid = np.isfinite(depths[1:]) & (depths[1:] > 0.0)
        if not valid_center and not bool(np.any(corner_valid)):
            return None

        hits_local = (
            origins + dirs * np.nan_to_num(depths, nan=0.0, posinf=0.0, neginf=0.0)[:, None]
        )
        if valid_center:
            cent_local = hits_local[0:1]
        else:
            cent_local = np.mean(hits_local[1:][corner_valid], axis=0, keepdims=True)
        cent_utm = self.project_frame.to_utm_xyz(as_points3d(cent_local))[0]
        cx, cy, cz = float(cent_utm[0]), float(cent_utm[1]), float(cent_utm[2])

        corner_hits_local = hits_local[1:][corner_valid]
        if len(corner_hits_local) >= 3:
            corner_hits_utm = self.project_frame.to_utm_xyz(as_points3d(corner_hits_local))
            footprint_utm = _largest_repaired_footprint(corner_hits_utm[:, :2], cx, cy)
            ray_hits_utm = corner_hits_utm
        else:
            footprint_utm = _fallback_diamond(cx, cy, radius_m=0.25)
            ray_hits_utm = as_points3d(cent_utm[None, :])

        cam_mn = np.min(ring_cam, axis=0)
        cam_mx = np.max(ring_cam, axis=0)
        return RaycastedDetection(
            detection=det,
            split=split,
            centroid_utm=(cx, cy, cz),
            camera_center_utm=self.project_frame.to_utm_vec3(view.center),
            footprint_utm=footprint_utm,
            ray_hits_utm=ray_hits_utm,
            view_name=view_name,
            bbox_cam_px=(float(cam_mn[0]), float(cam_mn[1]), float(cam_mx[0]), float(cam_mx[1])),
        )

    def _raycast_robust(
        self,
        det: Detection2D,
        origin: TileOrigin,
        view_name: str,
        view: View,
        ring_cam: Points2D,
        split: str,
    ) -> RaycastedDetection | None:
        perim = np.max(np.max(ring_cam, axis=0) - np.min(ring_cam, axis=0))
        step = max(4.0, float(perim) / 24.0)
        border_cam = densify_ring(ring_cam, step_px=step)
        if len(border_cam) > 128:
            idx = np.linspace(0, len(border_cam) - 1, 128, dtype=np.int64)
            border_cam = border_cam[idx]
        interior_cam = _sample_interior_grid(ring_cam)
        centroid_cam = np.mean(ring_cam, axis=0, keepdims=True)
        n_border = len(border_cam)

        all_cam = as_points2d(np.vstack([border_cam, interior_cam, centroid_cam]))
        origins, dirs = view.pixel_rays(all_cam)
        depths = self.scene.cast_rays(origins, dirs)
        fg_mask = _mad_foreground_mask(depths)
        if not bool(np.any(fg_mask)):
            return None

        hits_local = origins[fg_mask] + dirs[fg_mask] * depths[fg_mask, None]
        hits_utm = self.project_frame.to_utm_xyz(as_points3d(hits_local))
        cx = float(np.median(hits_utm[:, 0]))
        cy = float(np.median(hits_utm[:, 1]))
        cz = float(np.median(hits_utm[:, 2]))

        border_fg = fg_mask[:n_border]
        if int(np.count_nonzero(border_fg)) >= 3:
            b_local = (
                origins[:n_border][border_fg]
                + dirs[:n_border][border_fg] * depths[:n_border][border_fg, None]
            )
            b_utm = self.project_frame.to_utm_xyz(as_points3d(b_local))
            footprint_utm = _largest_repaired_footprint(b_utm[:, :2], cx, cy)
        else:
            footprint_utm = _largest_repaired_footprint(hits_utm[:, :2], cx, cy)

        cam_mn = np.min(ring_cam, axis=0)
        cam_mx = np.max(ring_cam, axis=0)
        return RaycastedDetection(
            detection=det,
            split=split,
            centroid_utm=(cx, cy, cz),
            camera_center_utm=self.project_frame.to_utm_vec3(view.center),
            footprint_utm=footprint_utm,
            ray_hits_utm=hits_utm,
            view_name=view_name,
            bbox_cam_px=(float(cam_mn[0]), float(cam_mn[1]), float(cam_mx[0]), float(cam_mx[1])),
        )

    def raycast_detection(
        self,
        det: Detection2D,
        origin: TileOrigin,
        *,
        split: str,
        mode: RaycastMode = "robust",
    ) -> RaycastedDetection | None:
        """Raycast a single 2D detection using ``robust`` multi-ray or ``center`` single-ray mode."""
        resolved = self.resolve_view(origin.source_image)
        if resolved is None:
            resolved = self.resolve_view(det.source_image)
        if resolved is None:
            return None
        view_name, view = resolved
        ring_cam = self.tile_to_cam_px(det.ring_tile_px, origin)
        if len(ring_cam) < 3:
            return None
        if mode == "center":
            return self._raycast_center(det, origin, view_name, view, ring_cam, split)
        return self._raycast_robust(det, origin, view_name, view, ring_cam, split)

    def raycast_batch(
        self,
        detections: list[Detection2D],
        origins: dict[str, TileOrigin],
        *,
        split: str,
        mode: RaycastMode = "robust",
    ) -> tuple[list[RaycastedDetection], int]:
        """Raycast all detections in a split, returning hits and count of skipped/missed items."""
        out: list[RaycastedDetection] = []
        skipped = 0
        for det in detections:
            origin = origins.get(det.tile_filename) or origins.get(det.tile_stem)
            if origin is None:
                origin = TileOrigin(
                    tile_filename=det.tile_filename,
                    source_image=det.source_image,
                    x0=0,
                    y0=0,
                    read_w=det.tile_width,
                    read_h=det.tile_height,
                    out_w=det.tile_width,
                    out_h=det.tile_height,
                    split=split,
                )
            rc = self.raycast_detection(det, origin, split=split, mode=mode)
            if rc is None:
                skipped += 1
            else:
                out.append(rc)
        return out, skipped


def _group_gt_raycasts(
    gt_raycasts: list[RaycastedDetection],
    *,
    split: str,
    gt_cluster_eps_m: float,
) -> list[GTCluster3D]:
    """Group multi-tile / multi-camera GT raycasts into unique 3D reference objects."""
    by_class: dict[str, list[RaycastedDetection]] = {}
    for rc in gt_raycasts:
        by_class.setdefault(rc.detection.class_name, []).append(rc)

    clusters: list[GTCluster3D] = []
    for cls_name in sorted(by_class):
        items = by_class[cls_name]
        # Separate items carrying explicit link_id from unlinked items
        linked: dict[str, list[RaycastedDetection]] = {}
        unlinked: list[RaycastedDetection] = []
        for it in items:
            if it.detection.link_id:
                linked.setdefault(it.detection.link_id, []).append(it)
            else:
                unlinked.append(it)

        groups: list[tuple[str, list[RaycastedDetection]]] = []
        for lid, members in sorted(linked.items()):
            groups.append((f"{split}_{cls_name}_{lid}", members))

        if unlinked:
            xy = as_points2d(
                np.array(
                    [[r.centroid_utm[0], r.centroid_utm[1]] for r in unlinked], dtype=np.float64
                )
            )
            labels = run_dbscan_2d(xy, eps_m=max(gt_cluster_eps_m, 1e-3), min_samples=1)
            by_lbl: dict[int, list[RaycastedDetection]] = {}
            for r, lbl in zip(unlinked, labels.tolist(), strict=True):
                by_lbl.setdefault(int(lbl), []).append(r)
            for lbl in sorted(by_lbl):
                groups.append((f"{split}_{cls_name}_gt_{lbl:04d}", by_lbl[lbl]))

        for gid, members in groups:
            pts = np.array([m.centroid_utm for m in members], dtype=np.float64)
            cx = float(np.median(pts[:, 0]))
            cy = float(np.median(pts[:, 1]))
            cz = float(np.median(pts[:, 2]))
            footprint = union_footprints([m.footprint_utm for m in members], cx, cy)
            dists = np.linalg.norm(footprint - np.array([[cx, cy]]), axis=1)
            rad = max(float(np.max(dists)) if len(dists) else 0.5, 0.25)
            clusters.append(
                GTCluster3D(
                    gt_id=gid,
                    split=split,
                    class_name=cls_name,
                    centroid_utm=(cx, cy, cz),
                    radius_m=rad,
                    footprint_utm=footprint,
                    member_raycasts=tuple(members),
                )
            )
    return clusters


def _maybe_to_utm(
    centroid_utm: tuple[float, float, float],
    footprint_utm: Points2D | None,
    project_frame: ProjectFrame,
) -> tuple[tuple[float, float, float], Points2D | None]:
    """Convert WGS84 lon/lat coordinates in GeoJSON to projected UTM when needed."""
    cx, cy, cz = centroid_utm
    if project_frame.epsg is None or not (abs(cx) <= 180.0 and abs(cy) <= 90.0):
        return centroid_utm, footprint_utm
    ux, uy = project_frame.wgs84_to_utm(cx, cy)
    new_poly: Points2D | None = None
    if footprint_utm is not None and len(footprint_utm) >= 3:
        pts_u = np.array(
            [project_frame.wgs84_to_utm(float(p[0]), float(p[1])) for p in footprint_utm],
            dtype=np.float64,
        )
        new_poly = as_points2d(pts_u)
    return (ux, uy, cz), new_poly


def _match_member_raycasts(
    ext: ExternalGT3D,
    utm_centroid: tuple[float, float, float],
    gt_rcs: list[RaycastedDetection],
    gt_cluster_eps_m: float,
) -> tuple[RaycastedDetection, ...]:
    """Link matching 2D-GT raycasts onto a GeoJSON 3D object for snippet visualization."""
    max_dist = max(ext.radius_m * 1.8, gt_cluster_eps_m, 2.5)
    cands = [
        r
        for r in gt_rcs
        if r.detection.class_name == ext.class_name
        and distance_xy(r.centroid_utm, utm_centroid) <= max_dist
    ]
    if ext.tiles:
        tile_set = set(ext.tiles)
        by_tile = [
            r
            for r in cands
            if r.detection.tile_filename in tile_set or r.detection.tile_stem in tile_set
        ]
        if by_tile:
            return tuple(by_tile)
    return tuple(cands)


def _external_to_gt_cluster(
    ext: ExternalGT3D,
    split: str,
    *,
    project_frame: ProjectFrame,
    gt_rcs: list[RaycastedDetection],
    gt_cluster_eps_m: float,
) -> GTCluster3D:
    utm_cent, utm_poly = _maybe_to_utm(ext.centroid_utm, ext.footprint_utm, project_frame)
    members = _match_member_raycasts(ext, utm_cent, gt_rcs, gt_cluster_eps_m)
    return GTCluster3D(
        gt_id=ext.object_id,
        split=split,
        class_name=ext.class_name,
        centroid_utm=utm_cent,
        radius_m=max(ext.radius_m, 0.25),
        footprint_utm=utm_poly
        if utm_poly is not None
        else _fallback_diamond(utm_cent[0], utm_cent[1], radius_m=max(ext.radius_m * 0.5, 0.25)),
        member_raycasts=members,
    )


def project_gt_point_to_split_tiles(
    raycaster: TileRaycaster,
    gt_cluster: GTCluster3D,
    split_data: DatasetSplitData,
) -> list[tuple[str, float, float]]:
    """Project a 3D GT centroid onto matching tile images (`(tile_filename, u_tile, v_tile)`)."""
    ox, oy, oz = raycaster.project_frame.offset_xyz
    lx = gt_cluster.centroid_utm[0] - ox
    ly = gt_cluster.centroid_utm[1] - oy
    lz = gt_cluster.centroid_utm[2] - oz

    # Sample terrain surface elevation via vertical ray if external GT omitted height (z == 0 UTM)
    if abs(gt_cluster.centroid_utm[2]) < 1e-6:
        _, mx = raycaster.scene.bounds
        top_z = float(mx[2]) + 25.0
        depths = raycaster.scene.cast_rays(
            as_points3d(np.array([[lx, ly, top_z]], dtype=np.float64)),
            as_points3d(np.array([[0.0, 0.0, -1.0]], dtype=np.float64)),
        )
        if np.isfinite(depths[0]) and depths[0] > 0.0:
            lz = top_z - float(depths[0])

    pt_local = as_points3d(np.array([[lx, ly, lz]], dtype=np.float64))
    hits: dict[str, tuple[str, float, float]] = {}
    for origin in split_data.tile_origins.values():
        if origin.tile_filename in hits:
            continue
        resolved = raycaster.resolve_view(origin.source_image)
        if resolved is None:
            continue
        _, view = resolved
        uv_cam, valid = view.project(pt_local)
        if not bool(valid[0]):
            continue
        sx = float(origin.read_w) / float(max(1, origin.out_w))
        sy = float(origin.read_h) / float(max(1, origin.out_h))
        u_tile = (float(uv_cam[0, 0]) - float(origin.x0)) / sx
        v_tile = (float(uv_cam[0, 1]) - float(origin.y0)) / sy
        if 0.0 <= u_tile <= float(origin.out_w) and 0.0 <= v_tile <= float(origin.out_h):
            hits[origin.tile_filename] = (origin.tile_filename, u_tile, v_tile)
    return [hits[k] for k in sorted(hits)]


def build_gt_3d_for_splits(
    raycaster: TileRaycaster,
    splits: dict[str, DatasetSplitData],
    *,
    geojson_gt_objects: list[ExternalGT3D] | None = None,
    external_gt_objects: list[ExternalGT3D] | None = None,
    raycast_mode: RaycastMode = "robust",
    gt_cluster_eps_m: float = 1.5,
) -> tuple[dict[str, list[GTCluster3D]], dict[str, list[RaycastedDetection]]]:
    """Build 3D GT objects and keep GT raycasts per split from GeoJSON or 2D GT raycasting."""
    ext = external_gt_objects or []
    geo = geojson_gt_objects or []
    gt_clusters_by_split: dict[str, list[GTCluster3D]] = {}
    gt_raycasts_by_split: dict[str, list[RaycastedDetection]] = {}

    for split, sdata in splits.items():
        gt_rcs, skipped = raycaster.raycast_batch(
            sdata.gt_detections,
            sdata.tile_origins,
            split=split,
            mode=raycast_mode,
        )
        if skipped:
            logger.info("Split '%s': %d GT 2D boxes missed mesh or camera view.", split, skipped)
        gt_raycasts_by_split[split] = gt_rcs

        # 1. Explicit external GT GeoJSON scoped to this split, or untagged external GT on unlabeled test
        ext_split = [o for o in ext if o.split.lower() == split]
        if ext_split:
            gt_clusters_by_split[split] = [
                _external_to_gt_cluster(
                    o,
                    split,
                    project_frame=raycaster.project_frame,
                    gt_rcs=gt_rcs,
                    gt_cluster_eps_m=gt_cluster_eps_m,
                )
                for o in ext_split
            ]
            continue
        if ext and all(not o.split for o in ext) and split == "test" and not sdata.gt_detections:
            gt_clusters_by_split[split] = [
                _external_to_gt_cluster(
                    o,
                    split,
                    project_frame=raycaster.project_frame,
                    gt_rcs=gt_rcs,
                    gt_cluster_eps_m=gt_cluster_eps_m,
                )
                for o in ext
            ]
            continue

        # 2. RayLabel footprints.geojson object_3d entries matching this split (or tile overlap)
        tile_set = set(sdata.tile_origins.keys())
        geo_split = [
            o
            for o in geo
            if (o.split.lower() == split)
            or (not o.split and o.tiles and bool(tile_set.intersection(o.tiles)))
        ]
        if geo_split:
            gt_clusters_by_split[split] = [
                _external_to_gt_cluster(
                    o,
                    split,
                    project_frame=raycaster.project_frame,
                    gt_rcs=gt_rcs,
                    gt_cluster_eps_m=gt_cluster_eps_m,
                )
                for o in geo_split
            ]
            continue

        # 3. Default: cluster raycasted 2D GT detections into physical 3D GT objects
        gt_clusters_by_split[split] = _group_gt_raycasts(
            gt_rcs,
            split=split,
            gt_cluster_eps_m=gt_cluster_eps_m,
        )

    return gt_clusters_by_split, gt_raycasts_by_split


def distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Horizontal UTM Euclidean distance in meters between two 3D centroids."""
    return math.hypot(a[0] - b[0], a[1] - b[1])
