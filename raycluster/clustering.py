"""DBSCAN 3D spatial clustering, train+val grid search, bipartite matching, and QGIS exports."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from raycluster._typed.cluster_ops import (
    pairwise_distances_2d,
    run_dbscan_2d,
    sorted_knn_distances,
)
from raycluster._typed.odm import ProjectFrame
from raycluster._typed.shapes import polygon_iou, union_footprints
from raycluster.config import MatchMode
from raycluster.raycaster import GTCluster3D, RaycastedDetection
from raycluster.types import Float64Array, Points2D, as_points2d


@dataclass(frozen=True, slots=True)
class PredictedCluster3D:
    """Consolidated 3D predicted object formed by clustering multi-view raycasted detections."""

    cluster_id: str
    split: str
    class_name: str
    centroid_utm: tuple[float, float, float]
    mean_conf: float
    max_conf: float
    n_detections: int
    unique_views: tuple[str, ...]
    unique_tiles: tuple[str, ...]
    radius_m: float
    footprint_utm: Points2D
    members: tuple[RaycastedDetection, ...]


@dataclass(frozen=True, slots=True)
class MatchRecord3D:
    """Matched 1-to-1 GT and predicted 3D cluster pair."""

    gt: GTCluster3D
    pred: PredictedCluster3D
    distance_m: float
    iou_3d: float


@dataclass(frozen=True, slots=True)
class Split3DEvalResult:
    """Complete 3D cluster evaluation metrics and assignments for one split/operating point."""

    split: str
    label: str
    eps_m: float
    conf_threshold: float
    min_samples: int
    match_mode: MatchMode
    match_threshold: float
    n_raw_detections: int
    n_clusters: int
    n_gt: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_error_m: float
    median_error_m: float
    mean_iou_3d: float
    matches: tuple[MatchRecord3D, ...]
    fp_clusters: tuple[PredictedCluster3D, ...]
    fn_gts: tuple[GTCluster3D, ...]
    all_clusters: tuple[PredictedCluster3D, ...]
    per_class: dict[str, dict[str, float | int]]


@dataclass(frozen=True, slots=True)
class GridCellResult:
    """Single `(min_samples, eps_m, conf_threshold)` operating point on train+val."""

    min_samples: int
    eps_m: float
    conf_threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_error_m: float
    n_clusters: int


@dataclass(frozen=True, slots=True)
class TrainValGridSearchResult:
    """Step 1 train+val calibration outputs across `min_samples`, `eps_m`, and `conf_threshold`."""

    best_min_samples: int
    best_eps_m: float
    best_conf: float
    best_f1: float
    best_by_min_samples: dict[int, GridCellResult]
    cells: tuple[GridCellResult, ...]
    knn_sorted_dists: Float64Array
    knn_elbow_idx: int
    knn_elbow_eps_m: float
    match_threshold_sensitivity: dict[tuple[float, float], dict[str, float]]
    f1_conf_curves_by_min_samples: dict[int, list[dict[str, float]]]


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def cluster_raycasts(
    raycasts: list[RaycastedDetection],
    *,
    split: str,
    eps_m: float,
    min_samples: int,
    conf_threshold: float,
) -> list[PredictedCluster3D]:
    """Filter predictions by ``conf_threshold`` and run per-class UTM DBSCAN clustering."""
    filtered = [r for r in raycasts if r.detection.confidence >= conf_threshold]
    if not filtered:
        return []

    by_class: dict[str, list[RaycastedDetection]] = {}
    for r in filtered:
        by_class.setdefault(r.detection.class_name, []).append(r)

    raw_clusters: list[PredictedCluster3D] = []
    for cls_name in sorted(by_class):
        items = by_class[cls_name]
        xy = as_points2d(
            np.array([[it.centroid_utm[0], it.centroid_utm[1]] for it in items], dtype=np.float64)
        )
        labels = run_dbscan_2d(xy, eps_m=eps_m, min_samples=min_samples)
        groups: dict[int, list[RaycastedDetection]] = {}
        for item, lbl in zip(items, labels.tolist(), strict=True):
            if lbl < 0:
                continue
            groups.setdefault(int(lbl), []).append(item)

        for lbl in sorted(groups):
            members = groups[lbl]
            pts = np.array([m.centroid_utm for m in members], dtype=np.float64)
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            cz = float(np.mean(pts[:, 2]))
            footprint = union_footprints([m.footprint_utm for m in members], cx, cy)
            dists = np.linalg.norm(footprint - np.array([[cx, cy]]), axis=1)
            rad = max(float(np.max(dists)) if len(dists) else 0.5, 0.25)
            confs = [m.detection.confidence for m in members]
            views = tuple(sorted({m.view_name for m in members}))
            tiles = tuple(sorted({m.detection.tile_filename for m in members}))
            raw_clusters.append(
                PredictedCluster3D(
                    cluster_id="",
                    split=split,
                    class_name=cls_name,
                    centroid_utm=(cx, cy, cz),
                    mean_conf=float(np.mean(confs)),
                    max_conf=float(np.max(confs)),
                    n_detections=len(members),
                    unique_views=views,
                    unique_tiles=tiles,
                    radius_m=rad,
                    footprint_utm=footprint,
                    members=tuple(members),
                )
            )

    raw_clusters.sort(
        key=lambda c: (-c.mean_conf, -c.n_detections, c.centroid_utm[0], c.centroid_utm[1])
    )
    numbered: list[PredictedCluster3D] = []
    for idx, c in enumerate(raw_clusters, start=1):
        numbered.append(
            PredictedCluster3D(
                cluster_id=f"{split}_{c.class_name}_c{idx:04d}",
                split=c.split,
                class_name=c.class_name,
                centroid_utm=c.centroid_utm,
                mean_conf=c.mean_conf,
                max_conf=c.max_conf,
                n_detections=c.n_detections,
                unique_views=c.unique_views,
                unique_tiles=c.unique_tiles,
                radius_m=c.radius_m,
                footprint_utm=c.footprint_utm,
                members=c.members,
            )
        )
    return numbered


def match_clusters_per_class(
    gt_clusters: list[GTCluster3D],
    pred_clusters: list[PredictedCluster3D],
    *,
    match_mode: MatchMode,
    match_threshold: float,
) -> tuple[list[MatchRecord3D], list[PredictedCluster3D], list[GTCluster3D]]:
    """Greedy 1-to-1 per-class matching by horizontal Euclidean distance or 3D footprint IoU."""
    if match_mode == "iou" and not (0.0 < match_threshold <= 1.0):
        raise ValueError(
            f"match_mode='iou' requires match_threshold in (0, 1], got {match_threshold}"
        )

    gt_by_cls: dict[str, list[GTCluster3D]] = {}
    pred_by_cls: dict[str, list[PredictedCluster3D]] = {}
    for g in gt_clusters:
        gt_by_cls.setdefault(g.class_name, []).append(g)
    for p in pred_clusters:
        pred_by_cls.setdefault(p.class_name, []).append(p)

    matches: list[MatchRecord3D] = []
    matched_gt_ids: set[str] = set()
    matched_pred_ids: set[str] = set()

    for cls_name in sorted(set(gt_by_cls.keys()) | set(pred_by_cls.keys())):
        gts = gt_by_cls.get(cls_name, [])
        preds = pred_by_cls.get(cls_name, [])
        if not gts or not preds:
            continue

        gt_xy = as_points2d(
            np.array([[g.centroid_utm[0], g.centroid_utm[1]] for g in gts], dtype=np.float64)
        )
        pr_xy = as_points2d(
            np.array([[p.centroid_utm[0], p.centroid_utm[1]] for p in preds], dtype=np.float64)
        )
        dist_mat = pairwise_distances_2d(gt_xy, pr_xy)

        candidates: list[tuple[float, float, int, int]] = []
        if match_mode == "distance":
            for gi, gt in enumerate(gts):
                for pi, pr in enumerate(preds):
                    d = float(dist_mat[gi, pi])
                    if d <= match_threshold:
                        iou = (
                            polygon_iou(gt.footprint_utm, pr.footprint_utm)
                            if gt.footprint_utm is not None
                            else 0.0
                        )
                        candidates.append((d, -pr.mean_conf, gi, pi))
                        _ = iou  # computed lazily again only on accepted matches if needed
            candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        else:
            for gi, gt in enumerate(gts):
                if gt.footprint_utm is None:
                    continue
                for pi, pr in enumerate(preds):
                    iou = polygon_iou(gt.footprint_utm, pr.footprint_utm)
                    if iou >= match_threshold:
                        d = float(dist_mat[gi, pi])
                        candidates.append((-iou, d, gi, pi))
            candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

        used_gt = [False] * len(gts)
        used_pr = [False] * len(preds)
        for _score_a, _score_b, gi, pi in candidates:
            if used_gt[gi] or used_pr[pi]:
                continue
            used_gt[gi] = True
            used_pr[pi] = True
            gt = gts[gi]
            pr = preds[pi]
            matched_gt_ids.add(gt.gt_id)
            matched_pred_ids.add(pr.cluster_id)
            d = float(dist_mat[gi, pi])
            iou = (
                polygon_iou(gt.footprint_utm, pr.footprint_utm)
                if gt.footprint_utm is not None
                else 0.0
            )
            matches.append(MatchRecord3D(gt=gt, pred=pr, distance_m=d, iou_3d=iou))

    fp_list = [p for p in pred_clusters if p.cluster_id not in matched_pred_ids]
    fn_list = [g for g in gt_clusters if g.gt_id not in matched_gt_ids]
    return matches, fp_list, fn_list


def evaluate_clusters(
    gt_clusters: list[GTCluster3D],
    pred_clusters: list[PredictedCluster3D],
    *,
    split: str,
    label: str,
    eps_m: float,
    conf_threshold: float,
    min_samples: int,
    match_mode: MatchMode,
    match_threshold: float,
    n_raw_detections: int,
) -> Split3DEvalResult:
    """Match predicted clusters against 3D GT and compute global + per-class metrics."""
    matches, fps, fns = match_clusters_per_class(
        gt_clusters,
        pred_clusters,
        match_mode=match_mode,
        match_threshold=match_threshold,
    )
    tp = len(matches)
    fp = len(fps)
    fn = len(fns)
    prec, rec, f1 = _prf(tp, fp, fn)

    errs = [m.distance_m for m in matches]
    ious = [m.iou_3d for m in matches]
    mean_err = float(np.mean(errs)) if errs else math.nan
    med_err = float(np.median(errs)) if errs else math.nan
    mean_iou = float(np.mean(ious)) if ious else 0.0

    # Per-class breakdown
    all_classes = sorted(
        {g.class_name for g in gt_clusters} | {p.class_name for p in pred_clusters}
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for cls_name in all_classes:
        c_matches = [m for m in matches if m.gt.class_name == cls_name]
        c_fp = sum(1 for p in fps if p.class_name == cls_name)
        c_fn = sum(1 for g in fns if g.class_name == cls_name)
        c_tp = len(c_matches)
        cp, cr, cf1 = _prf(c_tp, c_fp, c_fn)
        c_errs = [m.distance_m for m in c_matches]
        per_class[cls_name] = {
            "gt_count": sum(1 for g in gt_clusters if g.class_name == cls_name),
            "pred_clusters": sum(1 for p in pred_clusters if p.class_name == cls_name),
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": cp,
            "recall": cr,
            "f1": cf1,
            "mean_error_m": float(np.mean(c_errs)) if c_errs else math.nan,
        }

    return Split3DEvalResult(
        split=split,
        label=label,
        eps_m=eps_m,
        conf_threshold=conf_threshold,
        min_samples=min_samples,
        match_mode=match_mode,
        match_threshold=match_threshold,
        n_raw_detections=n_raw_detections,
        n_clusters=len(pred_clusters),
        n_gt=len(gt_clusters),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prec,
        recall=rec,
        f1=f1,
        mean_error_m=mean_err,
        median_error_m=med_err,
        mean_iou_3d=mean_iou,
        matches=tuple(matches),
        fp_clusters=tuple(fps),
        fn_gts=tuple(fns),
        all_clusters=tuple(pred_clusters),
        per_class=per_class,
    )


def evaluate_combined_splits(
    raycasts_by_split: dict[str, list[RaycastedDetection]],
    gt_by_split: dict[str, list[GTCluster3D]],
    *,
    splits: tuple[str, ...],
    eps_m: float,
    min_samples: int,
    conf_threshold: float,
    match_mode: MatchMode,
    match_threshold: float,
) -> GridCellResult:
    """Cluster and evaluate each split independently, then micro-aggregate TP/FP/FN."""
    tp_tot = fp_tot = fn_tot = n_clusters_tot = 0
    all_errs: list[float] = []
    for s in splits:
        rcs = raycasts_by_split.get(s, [])
        gts = gt_by_split.get(s, [])
        clusters = cluster_raycasts(
            rcs,
            split=s,
            eps_m=eps_m,
            min_samples=min_samples,
            conf_threshold=conf_threshold,
        )
        res = evaluate_clusters(
            gts,
            clusters,
            split=s,
            label="grid",
            eps_m=eps_m,
            conf_threshold=conf_threshold,
            min_samples=min_samples,
            match_mode=match_mode,
            match_threshold=match_threshold,
            n_raw_detections=sum(1 for r in rcs if r.detection.confidence >= conf_threshold),
        )
        tp_tot += res.tp
        fp_tot += res.fp
        fn_tot += res.fn
        n_clusters_tot += res.n_clusters
        all_errs.extend(m.distance_m for m in res.matches)

    prec, rec, f1 = _prf(tp_tot, fp_tot, fn_tot)
    mean_err = float(np.mean(all_errs)) if all_errs else math.nan
    return GridCellResult(
        min_samples=min_samples,
        eps_m=eps_m,
        conf_threshold=conf_threshold,
        tp=tp_tot,
        fp=fp_tot,
        fn=fn_tot,
        precision=prec,
        recall=rec,
        f1=f1,
        mean_error_m=mean_err,
        n_clusters=n_clusters_tot,
    )


def grid_search_train_val(
    raycasts_by_split: dict[str, list[RaycastedDetection]],
    gt_by_split: dict[str, list[GTCluster3D]],
    *,
    min_samples_list: tuple[int, ...],
    eps_grid: tuple[float, ...],
    conf_grid: tuple[float, ...],
    match_mode: MatchMode,
    match_threshold: float,
    match_threshold_grid: tuple[float, ...],
) -> TrainValGridSearchResult:
    """Step 1: joint `(min_samples, eps_m, conf_threshold)` sweep across `train + val`."""
    cal_splits = tuple(s for s in ("train", "val") if s in gt_by_split or s in raycasts_by_split)
    if not cal_splits:
        raise ValueError("Neither 'train' nor 'val' splits are available for Step 1 grid search.")

    cells: list[GridCellResult] = []
    for ms in min_samples_list:
        for eps in eps_grid:
            for conf in conf_grid:
                cells.append(
                    evaluate_combined_splits(
                        raycasts_by_split,
                        gt_by_split,
                        splits=cal_splits,
                        eps_m=eps,
                        min_samples=ms,
                        conf_threshold=conf,
                        match_mode=match_mode,
                        match_threshold=match_threshold,
                    )
                )

    def _score_key(c: GridCellResult) -> tuple[float, float, float, int]:
        err_key = -c.mean_error_m if math.isfinite(c.mean_error_m) else -1e9
        return (round(c.f1, 12), round(c.precision, 12), err_key, -c.min_samples)

    best_by_ms: dict[int, GridCellResult] = {}
    for ms in min_samples_list:
        ms_cells = [c for c in cells if c.min_samples == ms]
        if ms_cells:
            best_by_ms[ms] = max(ms_cells, key=_score_key)

    overall_best = max(cells, key=_score_key)

    # F1-Conf curve at each min_samples' optimal eps_m
    curves_by_ms: dict[int, list[dict[str, float]]] = {}
    for ms, bcell in best_by_ms.items():
        pts = [c for c in cells if c.min_samples == ms and abs(c.eps_m - bcell.eps_m) < 1e-9]
        pts.sort(key=lambda c: c.conf_threshold)
        curves_by_ms[ms] = [
            {
                "conf": c.conf_threshold,
                "precision": c.precision,
                "recall": c.recall,
                "f1": c.f1,
                "n_clusters": float(c.n_clusters),
            }
            for c in pts
        ]

    # Match-threshold sensitivity grid across (eps_grid x match_threshold_grid) at best (min_samples, conf)
    mt_sens: dict[tuple[float, float], dict[str, float]] = {}
    for eps in eps_grid:
        for mt in match_threshold_grid:
            res = evaluate_combined_splits(
                raycasts_by_split,
                gt_by_split,
                splits=cal_splits,
                eps_m=eps,
                min_samples=overall_best.min_samples,
                conf_threshold=overall_best.conf_threshold,
                match_mode=match_mode,
                match_threshold=mt,
            )
            mt_sens[(eps, mt)] = {
                "f1": res.f1,
                "precision": res.precision,
                "recall": res.recall,
                "mean_error_m": res.mean_error_m if math.isfinite(res.mean_error_m) else math.nan,
            }

    # k-NN elbow curve on combined train+val detections filtered at best_conf
    cal_xy_list = [
        [r.centroid_utm[0], r.centroid_utm[1]]
        for s in cal_splits
        for r in raycasts_by_split.get(s, [])
        if r.detection.confidence >= overall_best.conf_threshold
    ]
    if cal_xy_list:
        k_val = max(2, overall_best.min_samples)
        knn_dists, elbow_idx, elbow_eps = sorted_knn_distances(
            as_points2d(np.array(cal_xy_list, dtype=np.float64)),
            k=k_val,
        )
    else:
        knn_dists, elbow_idx, elbow_eps = np.zeros(0, dtype=np.float64), 0, overall_best.eps_m

    return TrainValGridSearchResult(
        best_min_samples=overall_best.min_samples,
        best_eps_m=overall_best.eps_m,
        best_conf=overall_best.conf_threshold,
        best_f1=overall_best.f1,
        best_by_min_samples=best_by_ms,
        cells=tuple(cells),
        knn_sorted_dists=knn_dists,
        knn_elbow_idx=elbow_idx,
        knn_elbow_eps_m=elbow_eps,
        match_threshold_sensitivity=mt_sens,
        f1_conf_curves_by_min_samples=curves_by_ms,
    )


def evaluate_operating_point(
    raycasts: list[RaycastedDetection],
    gt_clusters: list[GTCluster3D],
    *,
    split: str,
    label: str,
    eps_m: float,
    min_samples: int,
    conf_threshold: float,
    match_mode: MatchMode,
    match_threshold: float,
) -> Split3DEvalResult:
    """Cluster & evaluate one `(eps_m, min_samples, conf_threshold)` point on a single split."""
    n_raw = sum(1 for r in raycasts if r.detection.confidence >= conf_threshold)
    clusters = cluster_raycasts(
        raycasts,
        split=split,
        eps_m=eps_m,
        min_samples=min_samples,
        conf_threshold=conf_threshold,
    )
    return evaluate_clusters(
        gt_clusters,
        clusters,
        split=split,
        label=label,
        eps_m=eps_m,
        conf_threshold=conf_threshold,
        min_samples=min_samples,
        match_mode=match_mode,
        match_threshold=match_threshold,
        n_raw_detections=n_raw,
    )


def export_clusters_geojson(
    result: Split3DEvalResult,
    gt_clusters: list[GTCluster3D],
    project_frame: ProjectFrame,
    out_points_geojson: Path,
    out_polygons_geojson: Path,
) -> None:
    """Export cluster centroids (Points), footprints (Polygons), and GT matches in WGS84 GeoJSON."""
    out_points_geojson.parent.mkdir(parents=True, exist_ok=True)
    matched_pred_info = {m.pred.cluster_id: m for m in result.matches}
    fn_ids = {g.gt_id for g in result.fn_gts}
    matched_gt_info = {m.gt.gt_id: m for m in result.matches}

    point_feats: list[dict[str, Any]] = []
    poly_feats: list[dict[str, Any]] = []

    for c in result.all_clusters:
        m = matched_pred_info.get(c.cluster_id)
        status = "TP" if m is not None else "FP"
        lon, lat = project_frame.utm_to_wgs84(c.centroid_utm[0], c.centroid_utm[1])
        props: dict[str, Any] = {
            "feature_type": "predicted_cluster",
            "cluster_id": c.cluster_id,
            "split": c.split,
            "status": status,
            "class_name": c.class_name,
            "utm_easting_m": round(c.centroid_utm[0], 3),
            "utm_northing_m": round(c.centroid_utm[1], 3),
            "elevation_m": round(c.centroid_utm[2], 3),
            "mean_conf": round(c.mean_conf, 4),
            "max_conf": round(c.max_conf, 4),
            "n_detections": c.n_detections,
            "n_unique_views": len(c.unique_views),
            "radius_m": round(c.radius_m, 3),
            "matched_gt_id": m.gt.gt_id if m is not None else None,
            "match_error_m": round(m.distance_m, 3) if m is not None else None,
            "match_iou_3d": round(m.iou_3d, 4) if m is not None else None,
        }
        point_feats.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [lon, lat, round(c.centroid_utm[2], 3)],
                },
                "properties": props,
            }
        )
        ring_wgs84 = [
            list(project_frame.utm_to_wgs84(float(pt[0]), float(pt[1]))) for pt in c.footprint_utm
        ]
        if ring_wgs84:
            ring_wgs84.append(ring_wgs84[0])
            poly_feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring_wgs84]},
                    "properties": props,
                }
            )

    for g in gt_clusters:
        m_gt = matched_gt_info.get(g.gt_id)
        gt_status = "FN" if g.gt_id in fn_ids else "TP_GT"
        lon, lat = project_frame.utm_to_wgs84(g.centroid_utm[0], g.centroid_utm[1])
        gt_props: dict[str, Any] = {
            "feature_type": "gt_object",
            "gt_id": g.gt_id,
            "split": g.split,
            "status": gt_status,
            "class_name": g.class_name,
            "utm_easting_m": round(g.centroid_utm[0], 3),
            "utm_northing_m": round(g.centroid_utm[1], 3),
            "elevation_m": round(g.centroid_utm[2], 3),
            "matched_cluster_id": m_gt.pred.cluster_id if m_gt is not None else None,
            "match_error_m": round(m_gt.distance_m, 3) if m_gt is not None else None,
        }
        point_feats.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [lon, lat, round(g.centroid_utm[2], 3)],
                },
                "properties": gt_props,
            }
        )
        if g.footprint_utm is not None and len(g.footprint_utm) >= 3:
            g_ring = [
                list(project_frame.utm_to_wgs84(float(pt[0]), float(pt[1])))
                for pt in g.footprint_utm
            ]
            g_ring.append(g_ring[0])
            poly_feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [g_ring]},
                    "properties": gt_props,
                }
            )

    out_points_geojson.write_text(
        json.dumps({"type": "FeatureCollection", "features": point_feats}, indent=2),
        encoding="utf-8",
    )
    out_polygons_geojson.write_text(
        json.dumps({"type": "FeatureCollection", "features": poly_feats}, indent=2),
        encoding="utf-8",
    )


def export_cluster_coordinates_csv(
    result: Split3DEvalResult,
    project_frame: ProjectFrame,
    out_csv: Path,
) -> None:
    """Write human- and GIS-friendly cluster coordinate list CSV (`UTM + WGS84 + status`)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    matched_info = {m.pred.cluster_id: m for m in result.matches}
    fieldnames = [
        "cluster_id",
        "split",
        "class_name",
        "status",
        "utm_easting_m",
        "utm_northing_m",
        "elevation_m",
        "lon_wgs84",
        "lat_wgs84",
        "epsg",
        "mean_conf",
        "max_conf",
        "n_detections",
        "n_unique_views",
        "radius_m",
        "matched_gt_id",
        "match_error_m",
        "match_iou_3d",
        "source_tiles",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in result.all_clusters:
            m = matched_info.get(c.cluster_id)
            lon, lat = project_frame.utm_to_wgs84(c.centroid_utm[0], c.centroid_utm[1])
            writer.writerow(
                {
                    "cluster_id": c.cluster_id,
                    "split": c.split,
                    "class_name": c.class_name,
                    "status": "TP" if m is not None else "FP",
                    "utm_easting_m": f"{c.centroid_utm[0]:.3f}",
                    "utm_northing_m": f"{c.centroid_utm[1]:.3f}",
                    "elevation_m": f"{c.centroid_utm[2]:.3f}",
                    "lon_wgs84": f"{lon:.7f}",
                    "lat_wgs84": f"{lat:.7f}",
                    "epsg": project_frame.epsg or "",
                    "mean_conf": f"{c.mean_conf:.4f}",
                    "max_conf": f"{c.max_conf:.4f}",
                    "n_detections": c.n_detections,
                    "n_unique_views": len(c.unique_views),
                    "radius_m": f"{c.radius_m:.3f}",
                    "matched_gt_id": m.gt.gt_id if m is not None else "",
                    "match_error_m": f"{m.distance_m:.3f}" if m is not None else "",
                    "match_iou_3d": f"{m.iou_3d:.4f}" if m is not None else "",
                    "source_tiles": ";".join(c.unique_tiles),
                }
            )
