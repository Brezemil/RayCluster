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
    seen_classes: set[str] = set()
    for sp in ("train", "val", "test"):
        dets = load_split_predictions(
            preds_dir,
            split=sp,
            split_data=ds.splits[sp],
            class_names=ds.class_names,
            pred_format="auto",
        )
        assert len(dets) >= 4
        seen_classes.update(d.class_name for d in dets)
        assert any(d.confidence < 0.25 for d in dets)
        assert any(d.confidence > 0.70 for d in dets)
        # Verify COCO integer image_id resolves back to exact tile filename!
        for d in dets:
            assert d.tile_filename in ds.splits[sp].tile_origins
    assert seen_classes == {"mound", "hole"}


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


def test_flat_shared_preds_dir_and_zero_based_coco_categories(tmp_path: Path) -> None:
    bundle = build_synthetic_survey(tmp_path / "flat", gt_format="yolo", yolo_seg=False)
    ds = load_raylabel_dataset(bundle.dataset_dir)

    # 1. Flat un-split YOLO directory (including 8-coord OBB polygons + conf) shared across splits
    flat_yolo_dir = tmp_path / "flat_yolo_preds"
    flat_yolo_dir.mkdir(parents=True)
    for sp, trecs in bundle.tile_records.items():
        for rec in trecs:
            stem = Path(str(rec["tile_filename"])).stem
            cls_idx = 0 if sp != "test" else 1
            # 8-coord OBB polygon + confidence 0.88
            (flat_yolo_dir / f"{stem}.txt").write_text(
                f"{cls_idx} 0.40 0.40 0.60 0.40 0.60 0.60 0.40 0.60 0.88\n",
                encoding="utf-8",
            )

    for sp in ("train", "val", "test"):
        dets = load_split_predictions(
            flat_yolo_dir,
            split=sp,
            split_data=ds.splits[sp],
            class_names=ds.class_names,
        )
        # Only tiles belonging to `sp` should load (zero cross-split contamination!)
        expected_tiles = {str(r["tile_filename"]) for r in bundle.tile_records[sp]}
        assert {d.tile_filename for d in dets} == expected_tiles
        assert len(dets) == len(expected_tiles)
        assert all(d.ring_tile_px.shape == (4, 2) for d in dets)

    # 2. Combined flat COCO predictions.json using 0-based category_id on a YOLO-GT dataset
    flat_coco_dir = tmp_path / "flat_coco_preds"
    flat_coco_dir.mkdir(parents=True)
    combined_coco = [
        {
            "image_id": str(bundle.tile_records["train"][0]["tile_filename"]),
            "category_id": 0,  # -> mound (from data.yaml 0: mound)
            "bbox": [100.0, 100.0, 40.0, 40.0],
            "score": 0.9,
        },
        {
            "image_id": str(bundle.tile_records["test"][0]["tile_filename"]),
            "category_id": 1,  # -> hole (from data.yaml 1: hole)
            "bbox": [120.0, 120.0, 35.0, 35.0],
            "score": 0.85,
        },
    ]
    (flat_coco_dir / "predictions.json").write_text(json.dumps(combined_coco), encoding="utf-8")

    tr_dets = load_split_predictions(
        flat_coco_dir, split="train", split_data=ds.splits["train"], class_names=ds.class_names
    )
    te_dets = load_split_predictions(
        flat_coco_dir, split="test", split_data=ds.splits["test"], class_names=ds.class_names
    )
    assert len(tr_dets) == 1 and tr_dets[0].class_name == "mound"
    assert len(te_dets) == 1 and te_dets[0].class_name == "hole"
