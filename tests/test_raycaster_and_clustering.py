"""Tests for closed-loop 3D raycasting, MAD foreground filtering, DBSCAN clustering, and Step 1 isolation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from raycluster._typed.cluster_ops import sorted_knn_distances
from raycluster._typed.o3d import MeshScene
from raycluster._typed.odm import load_reconstruction, resolve_odm_paths
from raycluster.clustering import (
    cluster_raycasts,
    evaluate_operating_point,
    grid_search_train_val,
)
from raycluster.config import RayClusterConfig
from raycluster.io import load_raylabel_dataset, load_split_predictions
from raycluster.raycaster import RaycastedDetection, TileRaycaster, build_gt_3d_for_splits
from raycluster.types import as_points2d
from tests.synthetic_survey import build_synthetic_survey, write_synthetic_predictions


def test_closed_loop_raycast_recovers_utm_centroids(tmp_path: Path) -> None:
    bundle = build_synthetic_survey(tmp_path / "closed_loop", gt_format="coco")
    paths = resolve_odm_paths(bundle.odm_dir)
    recon = load_reconstruction(paths.reconstruction_path, ortho_path=paths.ortho_path)
    scene = MeshScene(paths.mesh_path)
    ds = load_raylabel_dataset(bundle.dataset_dir)
    raycaster = TileRaycaster(scene, recon.views, recon.project_frame)

    for mode in ("robust", "center"):
        gt_3d, _ = build_gt_3d_for_splits(
            raycaster,
            ds.splits,
            raycast_mode=mode,
            gt_cluster_eps_m=1.5,
        )
        # Verify every test GT object recovers its planted UTM centroid within < 0.75 m
        test_objs = [o for o in bundle.gt_objects if o.split == "test"]
        assert len(gt_3d["test"]) == len(test_objs)
        for obj in test_objs:
            best_dist = min(
                math.hypot(g.centroid_utm[0] - obj.utm_xy[0], g.centroid_utm[1] - obj.utm_xy[1])
                for g in gt_3d["test"]
                if g.class_name == obj.class_name
            )
            assert best_dist < 0.75


def test_train_val_grid_search_zero_test_leakage_and_iou_matching(tmp_path: Path) -> None:
    bundle = build_synthetic_survey(tmp_path / "grid", gt_format="yolo", yolo_seg=True)
    preds_dir = write_synthetic_predictions(
        bundle,
        tmp_path / "preds",
        pred_format="yolo",
        yolo_seg=True,
        add_low_conf_clutter=True,
    )
    paths = resolve_odm_paths(bundle.odm_dir)
    recon = load_reconstruction(paths.reconstruction_path, ortho_path=paths.ortho_path)
    scene = MeshScene(paths.mesh_path)
    ds = load_raylabel_dataset(bundle.dataset_dir)
    raycaster = TileRaycaster(scene, recon.views, recon.project_frame)

    gt_3d, _ = build_gt_3d_for_splits(
        raycaster, ds.splits, raycast_mode="robust", gt_cluster_eps_m=1.5
    )
    pred_rcs_a: dict[str, list[RaycastedDetection]] = {}
    for sp in ("train", "val", "test"):
        dets = load_split_predictions(
            preds_dir, split=sp, split_data=ds.splits[sp], class_names=ds.class_names
        )
        rcs, skipped = raycaster.raycast_batch(
            dets, ds.splits[sp].tile_origins, split=sp, mode="robust"
        )
        assert skipped == 0
        pred_rcs_a[sp] = rcs

    grid_a = grid_search_train_val(
        {k: pred_rcs_a[k] for k in ("train", "val")},
        {k: gt_3d[k] for k in ("train", "val")},
        min_samples_list=(1, 2),
        eps_grid=(1.0, 2.0, 3.0),
        conf_grid=(0.15, 0.25, 0.50, 0.70),
        match_mode="distance",
        match_threshold=2.5,
        match_threshold_grid=(1.0, 2.5, 4.0),
    )
    assert grid_a.best_f1 == 1.0
    assert grid_a.best_conf > 0.18  # Filters out the 0.18 low-conf clutter FP!

    # Zero test leakage check: wipe out test predictions completely and verify Step 1 is bit-identical
    pred_rcs_b: dict[str, list[RaycastedDetection]] = {
        "train": pred_rcs_a["train"],
        "val": pred_rcs_a["val"],
        "test": [],
    }
    grid_b = grid_search_train_val(
        {k: pred_rcs_b[k] for k in ("train", "val")},
        {k: gt_3d[k] for k in ("train", "val")},
        min_samples_list=(1, 2),
        eps_grid=(1.0, 2.0, 3.0),
        conf_grid=(0.15, 0.25, 0.50, 0.70),
        match_mode="distance",
        match_threshold=2.5,
        match_threshold_grid=(1.0, 2.5, 4.0),
    )
    assert (grid_a.best_min_samples, grid_a.best_eps_m, grid_a.best_conf) == (
        grid_b.best_min_samples,
        grid_b.best_eps_m,
        grid_b.best_conf,
    )

    # Also test 3D footprint IoU matching on test split
    clusters_test = cluster_raycasts(
        pred_rcs_a["test"],
        split="test",
        eps_m=grid_a.best_eps_m,
        min_samples=grid_a.best_min_samples,
        conf_threshold=grid_a.best_conf,
    )
    eval_iou = evaluate_operating_point(
        pred_rcs_a["test"],
        gt_3d["test"],
        split="test",
        label="iou_test",
        eps_m=grid_a.best_eps_m,
        min_samples=grid_a.best_min_samples,
        conf_threshold=grid_a.best_conf,
        match_mode="iou",
        match_threshold=0.15,
    )
    assert len(clusters_test) >= 2
    assert eval_iou.tp >= 2
    assert eval_iou.fn == 1  # te_mound_missed
    assert math.isfinite(eval_iou.rmse_error_m)
    assert eval_iou.rmse_error_m >= eval_iou.mean_error_m >= 0.0


def test_config_scientific_validation_and_knn_core_distance() -> None:
    with pytest.raises(ValueError, match="eps_grid"):
        RayClusterConfig(eps_grid=(-1.0,))
    with pytest.raises(ValueError, match="conf_grid"):
        RayClusterConfig(conf_grid=(1.5,))
    with pytest.raises(ValueError, match="match_mode='iou'"):
        RayClusterConfig(match_mode="iou", match_threshold=2.5)

    # Regular 1m grid + outlier: with min_samples=2 -> (m-1)=1st nearest neighbor is 1.0 m!
    pts = as_points2d(
        np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    )
    curves_m2, _, _ = sorted_knn_distances(pts, min_samples=2)
    curves_m3, _, _ = sorted_knn_distances(pts, min_samples=3)
    assert len(curves_m2) == 5
    np.testing.assert_allclose(curves_m2, [1.0, 1.0, 1.0, 1.0, 7.0], atol=1e-9)
    np.testing.assert_allclose(curves_m3, [1.0, 1.0, 2.0, 2.0, 8.0], atol=1e-9)
