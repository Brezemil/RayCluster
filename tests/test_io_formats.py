"""Tests verifying all RayLabel GT formats & offline prediction formats."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from raycluster.io import (
    load_external_gt_geojson,
    load_raylabel_dataset,
    load_split_predictions,
)
from tests.synthetic_survey import build_synthetic_survey, write_synthetic_predictions


@pytest.mark.parametrize(
    ("gt_format", "yolo_seg", "labelme_mode"),
    [
        ("coco", False, "polygon"),
        ("yolo", False, "polygon"),
        ("yolo", True, "polygon"),
        ("labelme", False, "polygon"),
        ("labelme", False, "rectangle"),
        ("labelme", False, "mask"),
    ],
)
def test_load_all_raylabel_gt_formats(
    tmp_path: Path,
    gt_format: str,
    yolo_seg: bool,
    labelme_mode: str,
) -> None:
    bundle = build_synthetic_survey(
        tmp_path / f"{gt_format}_{yolo_seg}_{labelme_mode}",
        gt_format=gt_format,
        yolo_seg=yolo_seg,
        labelme_mode=labelme_mode,
        include_footprints_geojson=True,
    )
    ds = load_raylabel_dataset(bundle.dataset_dir, gt_format="auto")
    assert set(ds.splits.keys()) == {"train", "val", "test"}
    assert "mound" in ds.class_names and "hole" in ds.class_names
    assert len(ds.geojson_gt_objects) == len(bundle.gt_objects)

    for sp in ("train", "val", "test"):
        sdata = ds.splits[sp]
        assert len(sdata.gt_detections) >= 2
        for det in sdata.gt_detections:
            assert det.tile_filename in sdata.tile_origins
            assert det.ring_tile_px.shape[0] >= 3
            assert det.bbox_xyxy_tile[2] > det.bbox_xyxy_tile[0]
            origin = sdata.tile_origins[det.tile_filename]
            assert origin.x0 == 256 and origin.y0 == 256


@pytest.mark.parametrize(
    ("pred_format", "yolo_seg"),
    [
        ("coco", False),
        ("yolo", False),
        ("yolo", True),
        ("labelme", False),
        ("csv", False),
    ],
)
def test_load_all_prediction_formats(
    tmp_path: Path,
    pred_format: str,
    yolo_seg: bool,
) -> None:
    bundle = build_synthetic_survey(tmp_path / f"pred_{pred_format}_{yolo_seg}", gt_format="coco")
    preds_dir = write_synthetic_predictions(
        bundle,
        tmp_path / f"preds_{pred_format}_{yolo_seg}",
        pred_format=pred_format,
        yolo_seg=yolo_seg,
    )
    ds = load_raylabel_dataset(bundle.dataset_dir)
    for sp in ("train", "val", "test"):
        dets = load_split_predictions(
            preds_dir,
            split=sp,
            split_data=ds.splits[sp],
            class_names=ds.class_names,
            pred_format="auto",
        )
        assert len(dets) >= 4
        assert any(d.confidence < 0.25 for d in dets)
        assert any(d.confidence > 0.70 for d in dets)
        # Verify COCO integer image_id resolves back to exact tile filename!
        for d in dets:
            assert d.tile_filename in ds.splits[sp].tile_origins


def test_load_external_gt_geojson_wgs84_and_utm(tmp_path: Path) -> None:
    bundle = build_synthetic_survey(tmp_path / "ext_gt")
    lon, lat = bundle.project_frame.utm_to_wgs84(500010.0, 5600010.0)
    geo_path = tmp_path / "field_gt.geojson"
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat, 201.5]},
                "properties": {
                    "object_id": "gnss_1",
                    "label": "mound",
                    "split": "test",
                    "radius_m": 2.0,
                },
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [500018.0, 5600018.0],
                            [500022.0, 5600018.0],
                            [500022.0, 5600022.0],
                            [500018.0, 5600022.0],
                            [500018.0, 5600018.0],
                        ]
                    ],
                },
                "properties": {"object_id": "gnss_poly_2", "class": "hole", "split": "test"},
            },
        ],
    }
    geo_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_external_gt_geojson(geo_path, bundle.project_frame)
    assert len(loaded) == 2
    assert loaded[0].centroid_utm[0] == pytest.approx(500010.0, abs=0.05)
    assert loaded[0].centroid_utm[1] == pytest.approx(5600010.0, abs=0.05)
    assert loaded[1].class_name == "hole"
    assert loaded[1].centroid_utm[0] == pytest.approx(500020.0, abs=1e-6)
