"""Tests for closed-loop 3D raycasting, MAD foreground filtering, DBSCAN clustering, and Step 1 isolation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from raycluster._typed.cluster_ops import sorted_knn_distances
from raycluster._typed.o3d import MeshScene
from raycluster._typed.odm import ProjectFrame, load_reconstruction, resolve_odm_paths
from raycluster.camera import PinholeIntrinsics, View, look_at
from raycluster.clustering import (
    cluster_raycasts,
    evaluate_operating_point,
    grid_search_train_val,
)
from raycluster.config import RayClusterConfig
from raycluster.io import (
    DatasetSplitData,
    Detection2D,
    TileOrigin,
    load_raylabel_dataset,
    load_split_predictions,
)
from raycluster.raycaster import (
    GTCluster3D,
    RaycastedDetection,
    TileRaycaster,
    build_gt_3d_for_splits,
    project_gt_point_to_split_tiles,
)
from raycluster.types import as_points2d, as_points3d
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


def test_raycast_robust_oblique_elevated_foreground_rejects_background_spillover() -> None:
    # Flat ground terrain at z = 0 plus an elevated 2m x 2m pillar up to z = 6.0 at (0, 0)
    verts = as_points3d(
        np.array(
            [
                [-50.0, -50.0, 0.0],
                [50.0, -50.0, 0.0],
                [50.0, 50.0, 0.0],
                [-50.0, 50.0, 0.0],
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [-1.0, -1.0, 6.0],
                [1.0, -1.0, 6.0],
                [1.0, 1.0, 6.0],
                [-1.0, 1.0, 6.0],
            ],
            dtype=np.float64,
        )
    )
    tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [8, 9, 10],
            [8, 10, 11],  # top face z=6
            [4, 5, 9],
            [4, 9, 8],  # front face y=-1
            [5, 6, 10],
            [5, 10, 9],  # right face x=1
            [6, 7, 11],
            [6, 11, 10],  # back face y=1
            [7, 4, 8],
            [7, 8, 11],  # left face x=-1
        ],
        dtype=np.int64,
    )
    scene = MeshScene((verts, tris))
    intr = PinholeIntrinsics(fx=900.0, fy=900.0, cx=500.0, cy=400.0, w=1000, h=800)
    r_m, t_v = look_at(
        np.array([0.0, -20.0, 18.0], dtype=np.float64),
        np.array([0.0, 0.0, 4.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    view = View(name="oblique.jpg", R=r_m, t=t_v, intrinsics=intr)
    frame = ProjectFrame(epsg=32632, offset_xyz=(500000.0, 5600000.0, 100.0))
    raycaster = TileRaycaster(scene, {"oblique.jpg": view}, frame)

    # Expand 2D box slightly outside pillar silhouette so perimeter rays hit distant z=0 ground
    uv_top, ok = view.project(verts[8:12])
    assert bool(ok.all())
    pad_px = 14.0
    x0 = float(np.min(uv_top[:, 0])) - pad_px
    y0 = float(np.min(uv_top[:, 1])) - pad_px
    x1 = float(np.max(uv_top[:, 0])) + pad_px
    y1 = float(np.max(uv_top[:, 1])) + pad_px
    ring = as_points2d(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))

    det = Detection2D(
        tile_filename="oblique.png",
        tile_stem="oblique",
        source_image="oblique.jpg",
        tile_width=1000,
        tile_height=800,
        class_name="pillar",
        ring_tile_px=ring,
        bbox_xyxy_tile=(x0, y0, x1, y1),
        confidence=0.9,
    )
    origin = TileOrigin(
        tile_filename="oblique.png",
        source_image="oblique.jpg",
        x0=0,
        y0=0,
        read_w=1000,
        read_h=800,
        out_w=1000,
        out_h=800,
        split="test",
    )
    rc = raycaster.raycast_detection(det, origin, split="test", mode="robust")
    assert rc is not None
    assert math.hypot(rc.centroid_utm[0] - 500000.0, rc.centroid_utm[1] - 5600000.0) < 0.75
    assert rc.centroid_utm[2] > 104.0  # Anchored on elevated z=6 foreground, not z=0 terrain


def test_padded_edge_tile_raycasts_with_1to1_raylabel_offset(tmp_path: Path) -> None:
    verts = as_points3d(
        np.array(
            [
                [-100.0, -100.0, 0.0],
                [100.0, -100.0, 0.0],
                [100.0, 100.0, 0.0],
                [-100.0, 100.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    scene = MeshScene((verts, tris))
    intr = PinholeIntrinsics(fx=800.0, fy=800.0, cx=500.0, cy=400.0, w=1000, h=800)
    r_m, t_v = look_at(
        np.array([0.0, 0.0, 20.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    view = View(name="nadir.jpg", R=r_m, t=t_v, intrinsics=intr)
    frame = ProjectFrame(epsg=32632, offset_xyz=(500000.0, 5600000.0, 100.0))
    raycaster = TileRaycaster(scene, {"nadir.jpg": view}, frame)

    # Simulated boundary_mode="pad" edge tile: read_w=300 < out_w=512, starting at x0=600, y0=400
    origin = TileOrigin(
        tile_filename="nadir_s512_x600_y400.png",
        source_image="nadir.jpg",
        x0=600,
        y0=400,
        read_w=300,
        read_h=400,
        out_w=512,
        out_h=512,
        split="test",
    )
    ring_tile = as_points2d(
        np.array([[180.0, 130.0], [220.0, 130.0], [220.0, 170.0], [180.0, 170.0]], dtype=np.float64)
    )
    det = Detection2D(
        tile_filename=origin.tile_filename,
        tile_stem="nadir_s512_x600_y400",
        source_image="nadir.jpg",
        tile_width=512,
        tile_height=512,
        class_name="target",
        ring_tile_px=ring_tile,
        bbox_xyxy_tile=(180.0, 130.0, 220.0, 170.0),
    )

    # Exact 1:1 offset mapping: (200, 150) + (600, 400) -> (800, 550) in parent camera
    cam_pt = raycaster.tile_to_cam_px(
        as_points2d(np.array([[200.0, 150.0]], dtype=np.float64)),
        origin,
        det_size=(det.tile_width, det.tile_height),
    )
    np.testing.assert_allclose(cam_pt, [[800.0, 550.0]], atol=1e-9)

    orig_e, dir_e = view.pixel_rays(cam_pt)
    t_exact = float(scene.cast_rays(orig_e, dir_e)[0])
    expected_utm = frame.to_utm_xyz(as_points3d(orig_e + dir_e * t_exact))[0]

    rc = raycaster.raycast_detection(det, origin, split="test", mode="robust")
    assert rc is not None
    assert (
        math.hypot(rc.centroid_utm[0] - expected_utm[0], rc.centroid_utm[1] - expected_utm[1])
        < 1e-3
    )

    # project_gt_point_to_split_tiles accepts valid region (u_tile=200 <= read_w=300)
    # and rejects point inside the black padded margin (u_cam=950 -> u_tile=350 > read_w=300)
    orig_p, dir_p = view.pixel_rays(as_points2d(np.array([[950.0, 550.0]], dtype=np.float64)))
    t_pad = float(scene.cast_rays(orig_p, dir_p)[0])
    pad_utm = frame.to_utm_xyz(as_points3d(orig_p + dir_p * t_pad))[0]

    split_data = DatasetSplitData(
        split="test",
        image_paths={},
        tile_origins={origin.tile_filename: origin},
        gt_detections=[],
        class_names=("target",),
    )
    gt_valid = GTCluster3D(
        gt_id="gt_valid",
        split="test",
        class_name="target",
        centroid_utm=(float(expected_utm[0]), float(expected_utm[1]), float(expected_utm[2])),
        radius_m=1.0,
        footprint_utm=None,
    )
    gt_padded_zone = GTCluster3D(
        gt_id="gt_pad",
        split="test",
        class_name="target",
        centroid_utm=(float(pad_utm[0]), float(pad_utm[1]), float(pad_utm[2])),
        radius_m=1.0,
        footprint_utm=None,
    )
    hits_valid = project_gt_point_to_split_tiles(raycaster, gt_valid, split_data)
    assert len(hits_valid) == 1
    assert hits_valid[0][1] == pytest.approx(200.0, abs=1e-3)
    assert hits_valid[0][2] == pytest.approx(150.0, abs=1e-3)
    assert project_gt_point_to_split_tiles(raycaster, gt_padded_zone, split_data) == []
