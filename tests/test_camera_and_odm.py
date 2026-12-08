"""Tests for camera distortion models, MeshScene Embree raycasting, and ODM I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raycluster._typed.o3d import MeshScene
from raycluster._typed.odm import (
    ProjectFrame,
    load_reconstruction,
    resolve_odm_paths,
    save_synthetic_reconstruction,
)
from raycluster.camera import (
    FisheyeIntrinsics,
    Intrinsics,
    OpenCVIntrinsics,
    PinholeIntrinsics,
    SimpleRadialIntrinsics,
    View,
    look_at,
    rodrigues_to_rotmat,
    rotmat_to_rodrigues,
)
from raycluster.types import as_points2d, as_points3d


@pytest.mark.parametrize(
    "intr",
    [
        PinholeIntrinsics(fx=900.0, fy=900.0, cx=500.0, cy=400.0, w=1000, h=800),
        SimpleRadialIntrinsics(focal=900.0, cx=500.0, cy=400.0, k1=-0.08, width=1000, height=800),
        OpenCVIntrinsics(
            width=1000,
            height=800,
            fx=900.0,
            fy=900.0,
            cx=500.0,
            cy=400.0,
            k1=-0.06,
            k2=0.01,
            k3=-0.002,
            p1=0.0005,
            p2=-0.0004,
        ),
        FisheyeIntrinsics(
            width=1000, height=800, fx=600.0, fy=600.0, cx=500.0, cy=400.0, k1=0.05, k2=-0.01
        ),
    ],
)
def test_camera_forward_inverse_roundtrip(intr: Intrinsics) -> None:
    center = np.array([2.0, -3.0, 25.0], dtype=np.float64)
    target = np.array([2.0, -3.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    mat_r, vec_t = look_at(center, target, up)
    view = View(name="cam_test.jpg", R=mat_r, t=vec_t, intrinsics=intr)

    pts3d = as_points3d(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [4.0, -1.0, 1.5],
                [1.5, -5.5, 0.5],
            ],
            dtype=np.float64,
        )
    )
    uv, valid = view.project(pts3d)
    assert bool(valid.all())
    origins, dirs = view.pixel_rays(uv)
    # Plane z = pts3d[:, 2] intersection must reproduce original 3D X, Y sub-millimeter
    t_exact = (pts3d[:, 2] - origins[:, 2]) / dirs[:, 2]
    reconstructed = origins + dirs * t_exact[:, None]
    np.testing.assert_allclose(reconstructed, pts3d, atol=1e-4)


def test_rodrigues_roundtrip_and_pi_rotation() -> None:
    for rvec in (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.2, -0.4, 0.6]),
        np.array([np.pi, 0.0, 0.0]),
    ):
        rmat = rodrigues_to_rotmat(rvec)
        rvec2 = rotmat_to_rodrigues(rmat)
        rmat2 = rodrigues_to_rotmat(rvec2)
        np.testing.assert_allclose(rmat2, rmat, atol=1e-6)


def test_mesh_scene_centered_raycast_precision() -> None:
    # Two triangles forming a large flat plane at z = 12.0 shifted far in XY to verify centering
    verts = as_points3d(
        np.array(
            [
                [100000.0, 200000.0, 12.0],
                [100100.0, 200000.0, 12.0],
                [100100.0, 200100.0, 12.0],
                [100000.0, 200100.0, 12.0],
            ],
            dtype=np.float64,
        )
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    scene = MeshScene((verts, tris))
    origins = as_points3d(np.array([[100050.0, 200050.0, 52.0]], dtype=np.float64))
    dirs = as_points3d(np.array([[0.0, 0.0, -1.0]], dtype=np.float64))
    depths = scene.cast_rays(origins, dirs)
    np.testing.assert_allclose(depths, [40.0], atol=1e-3)


def test_odm_save_and_load_roundtrip(tmp_path: Path) -> None:
    odm_dir = tmp_path / "odm"
    (odm_dir / "odm_meshing").mkdir(parents=True)
    (odm_dir / "odm_meshing" / "odm_mesh.ply").write_text("dummy", encoding="utf-8")

    intr = PinholeIntrinsics(fx=700.0, fy=700.0, cx=400.0, cy=300.0, w=800, h=600)
    r_m, t_v = look_at(
        np.array([0.0, 0.0, 30.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    )
    v = View(name="shot_001.jpg", R=r_m, t=t_v, intrinsics=intr)
    frame = ProjectFrame(epsg=32632, offset_xyz=(450000.0, 5500000.0, 100.0))

    rec_path = save_synthetic_reconstruction(
        odm_dir / "opensfm" / "reconstruction.json",
        [v],
        as_points3d(np.array([[1.0, 2.0, 0.0]], dtype=np.float64)),
        project_frame=frame,
    )
    paths = resolve_odm_paths(odm_dir)
    assert paths.reconstruction_path == rec_path.resolve()
    assert paths.coords_path is not None and paths.coords_path.is_file()

    loaded = load_reconstruction(rec_path)
    assert "shot_001.jpg" in loaded.views
    assert loaded.project_frame.epsg == 32632
    assert loaded.project_frame.offset_xyz == pytest.approx((450000.0, 5500000.0, 100.0))
    pts = as_points2d(np.array([[10.0, 20.0]], dtype=np.float64))
    utm = loaded.project_frame.to_utm_xy(pts)
    np.testing.assert_allclose(utm, [[450010.0, 5500020.0]], atol=1e-6)


def test_odm_multi_camera_fisheye_and_brown_roundtrip(tmp_path: Path) -> None:
    odm_dir = tmp_path / "odm_multi"
    r_m, t_v = look_at(
        np.array([0.0, 0.0, 25.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    v_fisheye = View(
        name="fisheye.jpg",
        R=r_m,
        t=t_v,
        intrinsics=FisheyeIntrinsics(
            width=1000, height=800, fx=600.0, fy=600.0, cx=500.0, cy=400.0, k1=0.05, k2=-0.01
        ),
    )
    v_brown = View(
        name="brown.jpg",
        R=r_m,
        t=t_v,
        intrinsics=OpenCVIntrinsics(
            width=1000,
            height=800,
            fx=900.0,
            fy=900.0,
            cx=500.0,
            cy=400.0,
            k1=-0.06,
            k2=0.01,
            k3=-0.002,
            p1=0.0005,
            p2=-0.0004,
        ),
    )
    rec_path = save_synthetic_reconstruction(
        odm_dir / "0" / "reconstruction.json",
        [v_fisheye, v_brown],
        as_points3d(np.array([[0.0, 0.0, 0.0]], dtype=np.float64)),
    )
    paths = resolve_odm_paths(odm_dir)
    assert paths.reconstruction_path == rec_path.resolve()

    loaded = load_reconstruction(paths.reconstruction_path)
    assert isinstance(loaded.views["fisheye.jpg"].intrinsics, FisheyeIntrinsics)
    assert isinstance(loaded.views["brown.jpg"].intrinsics, OpenCVIntrinsics)

    test_uv = as_points2d(np.array([[300.0, 250.0], [720.0, 580.0]], dtype=np.float64))
    for v_orig in (v_fisheye, v_brown):
        v_load = loaded.views[v_orig.name]
        o1, d1 = v_orig.pixel_rays(test_uv)
        o2, d2 = v_load.pixel_rays(test_uv)
        np.testing.assert_allclose(o2, o1, atol=1e-5)
        np.testing.assert_allclose(d2, d1, atol=1e-5)
