"""Tests for Agisoft Metashape XML/OBJ support, float64 OBJ loading, and E2E evaluation."""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyproj
import pytest
from PIL import Image
from typer.testing import CliRunner

from raycluster._typed.metashape import (
    load_metashape_reconstruction,
    save_synthetic_metashape_xml,
)
from raycluster._typed.o3d import MeshScene
from raycluster._typed.odm import load_reconstruction, resolve_project_paths
from raycluster._typed.raster import write_geotiff_rgba
from raycluster.camera import FisheyeIntrinsics, OpenCVIntrinsics, View, look_at
from raycluster.cli import app
from raycluster.types import as_points2d, as_points3d

REAL_MS_2023 = Path(r"C:\Users\emilb\Documents\Github_MSc\_data\photogrammetry\photogrammetry_2023")
REAL_MS_2024 = Path(r"C:\Users\emilb\Documents\Github_MSc\_data\photogrammetry\photogrammetry_2024")


def _write_obj(path: Path, verts: np.ndarray, faces: list[tuple[int, ...]]) -> Path:
    lines: list[str] = ["# synthetic test obj"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} 0.5 0.5 0.5")
    for f in faces:
        lines.append("f " + " ".join(str(i) for i in f))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_nadir_view(name: str, x: float, y: float, z: float, intr: OpenCVIntrinsics) -> View:
    r, t = look_at(
        np.array([x, y, z], dtype=np.float64),
        np.array([x, y, z - 40.0], dtype=np.float64),
        up=np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    return View(name=name, R=r, t=t, intrinsics=intr)


def test_obj_float64_precision_and_face_formats(tmp_path: Path) -> None:
    obj_path = tmp_path / "utm_mesh.obj"
    y0 = 5332159.643011
    x0 = 633156.995652
    z0 = 202.776807
    verts = np.array(
        [
            [x0, y0, z0],
            [x0 + 10.0, y0, z0],
            [x0 + 10.0, y0 + 10.0, z0],
            [x0, y0 + 10.0, z0],
        ],
        dtype=np.float64,
    )
    obj_path.write_text(
        "\n".join(
            [
                "# float64 precision check",
                *[f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} 0.1 0.2 0.3" for v in verts],
                "f 1/1/1 2/2/2 3/3/3 4/4/4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    scene = MeshScene(obj_path)
    assert scene.vertices.shape == (4, 3)
    assert scene.triangles.shape == (2, 3)
    assert np.allclose(scene.vertices[0], verts[0], atol=1e-6, rtol=0.0)

    origins = as_points3d(np.array([[x0 + 5.0, y0 + 5.0, z0 + 25.0]], dtype=np.float64))
    dirs = as_points3d(np.array([[0.0, 0.0, -1.0]], dtype=np.float64))
    t_hit = scene.cast_rays(origins, dirs)
    assert np.isfinite(t_hit[0])
    assert t_hit[0] == pytest.approx(25.0, abs=1e-4)

    neg_obj = tmp_path / "neg.obj"
    neg_obj.write_text(
        "\n".join(
            [
                f"v {x0:.6f} {y0:.6f} {z0:.6f}",
                f"v {x0 + 5.0:.6f} {y0:.6f} {z0:.6f}",
                f"v {x0:.6f} {y0 + 5.0:.6f} {z0:.6f}",
                "f -3 -2 -1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    scene_neg = MeshScene(neg_obj)
    assert np.array_equal(scene_neg.triangles, np.array([[0, 1, 2]], dtype=np.int64))


def test_opencv_k4_b2_roundtrip_and_metashape_p1_p2_swap() -> None:
    intr = OpenCVIntrinsics(
        fx=3000.0,
        fy=2980.0,
        cx=2012.5,
        cy=1490.25,
        k1=-0.03,
        k2=0.015,
        p1=0.0018,
        p2=-0.0011,
        width=4000,
        height=3000,
        k3=-0.004,
        k4=0.0005,
        b2=1.25,
    )
    xy = as_points2d(
        np.array(
            [
                [0.0, 0.0],
                [0.12, -0.09],
                [-0.25, 0.18],
                [0.35, 0.28],
            ],
            dtype=np.float64,
        )
    )
    uv = intr.img_from_cam(xy)
    xy_back = intr.cam_from_img(uv)
    uv_back = intr.img_from_cam(xy_back)
    assert np.allclose(xy_back, xy, atol=1e-9, rtol=0.0)
    assert np.allclose(uv_back, uv, atol=1e-6, rtol=0.0)

    xn, yn = 0.2, -0.15
    r2 = xn * xn + yn * yn
    p1_ms, p2_ms = -0.0011, 0.0018
    rad = 1.0 + intr.k1 * r2 + intr.k2 * r2**2 + intr.k3 * r2**3 + intr.k4 * r2**4
    xd_ms = xn * rad + p1_ms * (r2 + 2.0 * xn * xn) + 2.0 * p2_ms * xn * yn
    yd_ms = yn * rad + p2_ms * (r2 + 2.0 * yn * yn) + 2.0 * p1_ms * xn * yn
    u_ms = intr.fx * xd_ms + intr.b2 * yd_ms + intr.cx
    v_ms = intr.fy * yd_ms + intr.cy
    uv_ocv = intr.img_from_cam(as_points2d(np.array([[xn, yn]], dtype=np.float64)))
    assert uv_ocv[0, 0] == pytest.approx(u_ms, abs=1e-9)
    assert uv_ocv[0, 1] == pytest.approx(v_ms, abs=1e-9)


def test_metashape_xml_edge_cases(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    xml_path = tmp_path / "edge.xml"
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (1000, 800), (80, 120, 80)).save(images_dir / "cam_a.jpg")
    Image.new("RGB", (1000, 800), (80, 120, 80)).save(images_dir / "cam_b.jpg")

    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<document version="2.0.0">
  <chunk label="DisabledChunk" enabled="false"/>
  <chunk label="ActiveChunk" enabled="true">
    <sensors>
      <sensor id="0" type="frame">
        <resolution width="1000" height="800"/>
        <calibration type="frame" class="initial">
          <resolution width="1000" height="800"/>
          <f>900.0</f>
          <b1>5.0</b1>
          <b2>-1.5</b2>
          <cx>10.0</cx>
          <cy>-8.0</cy>
          <k1>-0.02</k1>
          <k2>0.01</k2>
          <k3>-0.001</k3>
          <k4>0.0002</k4>
          <p1>0.003</p1>
          <p2>-0.004</p2>
        </calibration>
      </sensor>
      <sensor id="1" type="fisheye">
        <resolution width="1000" height="800"/>
        <calibration type="fisheye" class="adjusted">
          <resolution width="1000" height="800"/>
          <f>500.0</f>
          <k1>-0.05</k1>
          <k2>0.01</k2>
          <k3>0.002</k3>
        </calibration>
      </sensor>
    </sensors>
    <components next_id="2" active_id="1">
      <component id="0" label="Small"/>
      <component id="1" label="Main"/>
    </components>
    <cameras>
      <camera id="0" sensor_id="0" component_id="0" label="other_comp">
        <transform>1 0 0 1 0 1 0 2 0 0 1 10 0 0 0 1</transform>
      </camera>
      <group label="Flight1">
        <camera id="1" sensor_id="0" component_id="1" label="cam_a">
          <transform>1 0 0 10 0 1 0 20 0 0 1 30 0 0 0 1</transform>
          <orientation>6</orientation>
        </camera>
        <camera id="2" sensor_id="1" component_id="1" label="cam_b">
          <transform>1 0 0 12 0 1 0 20 0 0 1 30 0 0 0 1</transform>
        </camera>
        <camera id="3" sensor_id="0" component_id="1" label="cam_disabled" enabled="false">
          <transform>1 0 0 0 0 1 0 0 0 0 1 10 0 0 0 1</transform>
        </camera>
        <camera id="4" sensor_id="0" component_id="1" label="cam_unaligned"/>
      </group>
    </cameras>
  </chunk>
</document>
"""
    xml_path.write_text(xml_text, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        rec = load_metashape_reconstruction(
            xml_path,
            images_dir=images_dir,
            mesh_offset_xyz=(2.0, 4.0, 6.0),
        )

    assert sorted(rec.views) == ["cam_a.jpg", "cam_b.jpg"]
    va = rec.views["cam_a.jpg"]
    assert isinstance(va.intrinsics, OpenCVIntrinsics)
    assert va.intrinsics.fx == pytest.approx(905.0)
    assert va.intrinsics.fy == pytest.approx(900.0)
    assert va.intrinsics.b2 == pytest.approx(-1.5)
    assert va.intrinsics.k4 == pytest.approx(0.0002)
    assert va.intrinsics.cx == pytest.approx(510.0)
    assert va.intrinsics.cy == pytest.approx(392.0)
    assert va.intrinsics.p1 == pytest.approx(-0.004)
    assert va.intrinsics.p2 == pytest.approx(0.003)
    assert np.allclose(va.center, np.array([8.0, 16.0, 24.0]), atol=1e-9)

    vb = rec.views["cam_b.jpg"]
    assert isinstance(vb.intrinsics, FisheyeIntrinsics)
    assert "EXIF orientation != 1" in caplog.text
    assert "not modeled by FisheyeIntrinsics" in caplog.text


def test_metashape_geo_reference_fallback_to_ortho_and_crs_override(tmp_path: Path) -> None:
    intr = OpenCVIntrinsics(
        fx=1200.0,
        fy=1200.0,
        cx=500.0,
        cy=400.0,
        k1=-0.01,
        k2=0.002,
        p1=0.0,
        p2=0.0,
        width=1000,
        height=800,
    )
    view = _make_nadir_view("v0.jpg", 633200.0, 5332200.0, 280.0, intr)
    xml_path = save_synthetic_metashape_xml(tmp_path / "cameras.xml", [view], epsg=32633)

    tree = ET.parse(xml_path)
    ref_el = tree.getroot().find("./chunk/reference")
    assert ref_el is not None
    ref_el.text = pyproj.CRS.from_epsg(4326).to_wkt("WKT1_GDAL")
    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)

    ortho = tmp_path / "ortho.tif"
    write_geotiff_rgba(
        ortho,
        np.full((8, 8, 4), 128, dtype=np.uint8),
        geotransform=(633150.0, 12.5, 0.0, 5332250.0, 0.0, -12.5),
        epsg=32633,
    )

    rec_ortho = load_reconstruction(xml_path, ortho_path=ortho)
    assert rec_ortho.project_frame.epsg == 32633
    assert np.allclose(
        rec_ortho.views["v0.jpg"].center, np.array([633200.0, 5332200.0, 280.0]), atol=0.05
    )

    rec_override = load_reconstruction(xml_path, crs="EPSG:32633")
    assert rec_override.project_frame.epsg == 32633


def test_folder_autodiscovery_and_ambiguity(tmp_path: Path) -> None:
    proj = tmp_path / "ms_proj"
    proj.mkdir()
    (proj / "cameras_33n.xml").write_text("<document/>", encoding="utf-8")
    (proj / "terrain.obj").write_text("v 0 0 0\n", encoding="utf-8")
    (proj / "ortho_map.tif").write_bytes(b"")
    (proj / "site_dsm.tif").write_bytes(b"")

    paths = resolve_project_paths(proj)
    assert paths.reconstruction_path == (proj / "cameras_33n.xml").resolve()
    assert paths.mesh_path == (proj / "terrain.obj").resolve()
    assert paths.ortho_path == (proj / "ortho_map.tif").resolve()

    (proj / "extra.xml").write_text("<document/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple Metashape XML files"):
        resolve_project_paths(proj)

    resolved = resolve_project_paths(proj, reconstruction_path=proj / "cameras_33n.xml")
    assert resolved.reconstruction_path == (proj / "cameras_33n.xml").resolve()

    (proj / "extra_mesh.ply").write_bytes(b"")
    with pytest.raises(ValueError, match="Multiple mesh files"):
        resolve_project_paths(proj, reconstruction_path=proj / "cameras_33n.xml")


def test_metashape_cli_evaluate_e2e_project_dir_and_explicit(tmp_path: Path) -> None:
    proj = tmp_path / "ms_e2e"
    images_dir = proj / "images"
    images_dir.mkdir(parents=True)

    cx, cy, z0 = 633200.0, 5332200.0, 200.0
    verts = np.array(
        [
            [cx - 80.0, cy - 80.0, z0],
            [cx + 80.0, cy - 80.0, z0],
            [cx + 80.0, cy + 80.0, z0],
            [cx - 80.0, cy + 80.0, z0],
        ],
        dtype=np.float64,
    )
    mesh_file = _write_obj(proj / "scene.obj", verts, [(1, 2, 3), (1, 3, 4)])

    intr = OpenCVIntrinsics(
        fx=1000.0,
        fy=1000.0,
        cx=320.0,
        cy=240.0,
        k1=-0.01,
        k2=0.001,
        p1=0.0005,
        p2=-0.0003,
        width=640,
        height=480,
    )
    view_specs = [
        ("train", "cam_tr0", cx - 10.0, cy),
        ("val", "cam_va0", cx, cy),
        ("test", "cam_te0", cx + 10.0, cy),
    ]
    views = [_make_nadir_view(name, vx, vy, z0 + 50.0, intr) for _, name, vx, vy in view_specs]
    xml_file = save_synthetic_metashape_xml(proj / "cameras.xml", views, epsg=32633)

    # Create ortho backdrop so maps/snippets exercise georeferenced UTM backdrop
    ortho_file = proj / "ortho.tif"
    write_geotiff_rgba(
        ortho_file,
        np.full((64, 64, 4), 120, dtype=np.uint8),
        geotransform=(cx - 60.0, 120.0 / 64.0, 0.0, cy + 60.0, 0.0, -120.0 / 64.0),
        epsg=32633,
    )

    # Build minimal RayLabel-style YOLO dataset + predictions
    ds_dir = tmp_path / "dataset"
    preds_dir = tmp_path / "preds"
    ds_dir.mkdir(parents=True)
    (ds_dir / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames: ['tree']\n",
        encoding="utf-8",
    )
    for (split, name, vx, vy), view in zip(view_specs, views, strict=True):
        (ds_dir / "images" / split).mkdir(parents=True)
        (ds_dir / "labels" / split).mkdir(parents=True)
        (preds_dir / "labels" / split).mkdir(parents=True)
        tile_stem = f"{name}_s640_x0_y0"
        Image.new("RGB", (640, 480), (90, 140, 90)).save(
            ds_dir / "images" / split / f"{tile_stem}.png"
        )
        obj_world = np.array(
            [
                [vx - 3.0, vy - 3.0, z0],
                [vx + 3.0, vy - 3.0, z0],
                [vx + 3.0, vy + 3.0, z0],
                [vx - 3.0, vy + 3.0, z0],
            ],
            dtype=np.float64,
        )
        uv, ok = view.project(obj_world)
        assert bool(ok.all())
        x0_px, y0_px = float(uv[:, 0].min()), float(uv[:, 1].min())
        x1_px, y1_px = float(uv[:, 0].max()), float(uv[:, 1].max())
        xc = ((x0_px + x1_px) * 0.5) / 640.0
        yc = ((y0_px + y1_px) * 0.5) / 480.0
        bw = (x1_px - x0_px) / 640.0
        bh = (y1_px - y0_px) / 480.0
        (ds_dir / "labels" / split / f"{tile_stem}.txt").write_text(
            f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
        )
        (preds_dir / "labels" / split / f"{tile_stem}.txt").write_text(
            f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} 0.90\n", encoding="utf-8"
        )

    runner = CliRunner()
    out_a = tmp_path / "out_project_dir"
    res_a = runner.invoke(
        app,
        [
            "evaluate",
            "--project-dir",
            str(proj),
            "--dataset-dir",
            str(ds_dir),
            "--preds-dir",
            str(preds_dir),
            "--output-dir",
            str(out_a),
            "--eps-grid",
            "1.5,2.5",
            "--conf-grid",
            "0.25,0.50",
            "--match-threshold-grid",
            "1.0,2.5",
        ],
    )
    assert res_a.exit_code == 0, res_a.output
    metrics_a = json.loads((out_a / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_a["reconstruction_backend"] == "metashape"
    assert metrics_a["epsg"] == 32633
    assert metrics_a["step2_test_3d"]["opt"]["f1"] == pytest.approx(1.0)
    assert metrics_a["step2_test_3d"]["opt"]["mean_error_m"] < 0.05

    # Also verify running WITHOUT --project-dir using explicit --reconstruction-path + --mesh-path
    out_b = tmp_path / "out_explicit"
    res_b = runner.invoke(
        app,
        [
            "evaluate",
            "--reconstruction-path",
            str(xml_file),
            "--mesh-path",
            str(mesh_file),
            "--ortho-path",
            str(ortho_file),
            "--dataset-dir",
            str(ds_dir),
            "--preds-dir",
            str(preds_dir),
            "--output-dir",
            str(out_b),
            "--eps-grid",
            "1.5,2.5",
            "--conf-grid",
            "0.25,0.50",
            "--match-threshold-grid",
            "1.0,2.5",
        ],
    )
    assert res_b.exit_code == 0, res_b.output
    metrics_b = json.loads((out_b / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_b["odm_dir"] is None
    assert metrics_b["reconstruction_backend"] == "metashape"
    assert metrics_b["step2_test_3d"]["opt"]["f1"] == pytest.approx(1.0)
    assert metrics_b["step2_test_3d"]["opt"]["mean_error_m"] < 0.05


@pytest.mark.skipif(not REAL_MS_2023.exists(), reason="Real MSc 2023 Metashape dataset absent")
def test_real_msc_metashape_2023_smoke() -> None:
    paths = resolve_project_paths(REAL_MS_2023)
    assert paths.reconstruction_path.name == "cameras.xml"
    assert paths.mesh_path.name == "totareaAug23.obj"

    rec = load_reconstruction(paths.reconstruction_path)
    assert rec.project_frame.epsg == 32633
    assert len(rec.views) == 1520

    scene = MeshScene(paths.mesh_path)
    assert abs(float(scene.vertices[0, 1]) - 5332159.643011) < 1e-5

    sample_views = list(rec.views.values())
    step = max(1, len(sample_views) // 10)
    hits = 0
    for view in sample_views[::step][:10]:
        center_uv = as_points2d(np.array([[view.width * 0.5, view.height * 0.5]], dtype=np.float64))
        orig, direction = view.pixel_rays(center_uv)
        assert float(direction[0, 2]) < -0.5
        t_hit = scene.cast_rays(orig, direction)
        if np.isfinite(t_hit[0]):
            hit_pt = orig[0] + t_hit[0] * direction[0]
            assert 150.0 <= float(hit_pt[2]) <= 260.0
            uv_back, ok = view.project(as_points3d(hit_pt[None, :]))
            assert bool(ok[0])
            assert (
                float(np.hypot(uv_back[0, 0] - center_uv[0, 0], uv_back[0, 1] - center_uv[0, 1]))
                < 0.5
            )
            hits += 1
    assert hits >= 8


@pytest.mark.skipif(not REAL_MS_2024.exists(), reason="Real MSc 2024 Metashape dataset absent")
def test_real_msc_metashape_2024_smoke() -> None:
    paths = resolve_project_paths(REAL_MS_2024)
    assert paths.reconstruction_path.name == "cameras_33n.xml"
    assert paths.mesh_path.name == "totarea_decim.obj"

    rec = load_reconstruction(paths.reconstruction_path)
    assert rec.project_frame.epsg == 32633
    assert len(rec.views) == 1954

    scene = MeshScene(paths.mesh_path)
    sample_views = list(rec.views.values())
    step = max(1, len(sample_views) // 10)
    hits = 0
    for view in sample_views[::step][:10]:
        center_uv = as_points2d(np.array([[view.width * 0.5, view.height * 0.5]], dtype=np.float64))
        orig, direction = view.pixel_rays(center_uv)
        assert float(direction[0, 2]) < -0.5
        t_hit = scene.cast_rays(orig, direction)
        if np.isfinite(t_hit[0]):
            hit_pt = orig[0] + t_hit[0] * direction[0]
            assert 150.0 <= float(hit_pt[2]) <= 260.0
            uv_back, ok = view.project(as_points3d(hit_pt[None, :]))
            assert bool(ok[0])
            assert (
                float(np.hypot(uv_back[0, 0] - center_uv[0, 0], uv_back[0, 1] - center_uv[0, 1]))
                < 0.5
            )
            hits += 1
    assert hits >= 8
