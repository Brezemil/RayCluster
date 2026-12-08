"""Deterministic synthetic ODM survey + RayLabel export + multi-format predictions builder."""

from __future__ import annotations

import base64
import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from raycluster._typed.o3d import save_mesh
from raycluster._typed.odm import ProjectFrame, save_synthetic_reconstruction
from raycluster._typed.raster import write_geotiff_rgba, write_image
from raycluster.camera import PinholeIntrinsics, SimpleRadialIntrinsics, View, look_at
from raycluster.geometry import shoelace_area
from raycluster.types import Int64Array, Points2D, Points3D, UInt8Image, as_points2d, as_points3d


@dataclass(frozen=True, slots=True)
class SyntheticGTObject:
    """Known ground-truth 3D object planted in the synthetic ODM terrain mesh."""

    obj_id: str
    split: str
    class_name: str
    local_xy: tuple[float, float]
    utm_xy: tuple[float, float]
    height_m: float
    radius_m: float
    omit_in_preds: bool = False


@dataclass(frozen=True, slots=True)
class SyntheticSurveyBundle:
    """Paths and ground-truth reference objects for end-to-end tests."""

    root_dir: Path
    odm_dir: Path
    dataset_dir: Path
    project_frame: ProjectFrame
    gt_objects: tuple[SyntheticGTObject, ...]
    views: dict[str, View]
    tile_records: dict[str, list[dict[str, Any]]]


def _encode_mask_png_b64(mask_arr: UInt8Image) -> str:
    buf = io.BytesIO()
    Image.fromarray(mask_arr, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_terrain_with_frustums(
    objects: list[SyntheticGTObject],
    half_extent_m: float = 55.0,
    step_m: float = 2.0,
) -> tuple[Points3D, Int64Array]:
    """Create planar ground mesh plus elevated polygonal frustums for 3D objects."""
    xs = np.arange(-half_extent_m, half_extent_m + 0.5 * step_m, step_m, dtype=np.float64)
    ys = np.arange(-half_extent_m, half_extent_m + 0.5 * step_m, step_m, dtype=np.float64)
    nx, ny = len(xs), len(ys)
    verts_list: list[list[float]] = []
    for y in ys:
        for x in xs:
            verts_list.append([float(x), float(y), 0.0])

    tris_list: list[list[int]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = v00 + 1
            v01 = v00 + nx
            v11 = v01 + 1
            tris_list.append([v00, v10, v11])
            tris_list.append([v00, v11, v01])

    # Add elevated frustums on top of terrain
    n_sides = 8
    for obj in objects:
        cx, cy = obj.local_xy
        r_base = obj.radius_m
        r_top = obj.radius_m * 0.72
        z_top = obj.height_m
        base_idx = len(verts_list)
        top_idx = base_idx + n_sides
        center_top_idx = top_idx + n_sides
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            verts_list.append([cx + r_base * math.cos(ang), cy + r_base * math.sin(ang), 0.0])
        for k in range(n_sides):
            ang = 2.0 * math.pi * k / n_sides
            verts_list.append([cx + r_top * math.cos(ang), cy + r_top * math.sin(ang), z_top])
        verts_list.append([cx, cy, z_top])
        for k in range(n_sides):
            k_nxt = (k + 1) % n_sides
            b0, b1 = base_idx + k, base_idx + k_nxt
            t0, t1 = top_idx + k, top_idx + k_nxt
            tris_list.append([b0, b1, t1])
            tris_list.append([b0, t1, t0])
            tris_list.append([t0, t1, center_top_idx])

    return (
        as_points3d(np.array(verts_list, dtype=np.float64)),
        np.ascontiguousarray(np.array(tris_list, dtype=np.int64)),
    )


def _object_ring_world(obj: SyntheticGTObject, n_pts: int = 8) -> Points3D:
    cx, cy = obj.local_xy
    pts = [
        [
            cx + obj.radius_m * 0.85 * math.cos(2.0 * math.pi * k / n_pts),
            cy + obj.radius_m * 0.85 * math.sin(2.0 * math.pi * k / n_pts),
            obj.height_m * 0.6,
        ]
        for k in range(n_pts)
    ]
    return as_points3d(np.array(pts, dtype=np.float64))


def build_synthetic_survey(
    root_dir: Path,
    *,
    gt_format: str = "coco",
    yolo_seg: bool = False,
    labelme_mode: str = "polygon",
    include_footprints_geojson: bool = False,
) -> SyntheticSurveyBundle:
    """Create complete ODM project, orthophoto, mesh, cameras, and RayLabel dataset."""
    root = Path(root_dir).resolve()
    odm_dir = root / "odm_project"
    dataset_dir = root / "raylabel_dataset"
    odm_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    frame = ProjectFrame(epsg=32632, offset_xyz=(500000.0, 5600000.0, 200.0))

    raw_specs = [
        ("tr_mound_1", "train", "mound", (-24.0, 22.0), 1.6, 1.8, False),
        ("tr_hole_1", "train", "hole", (-12.0, 22.0), 1.4, 1.6, False),
        ("va_mound_1", "val", "mound", (0.0, 22.0), 1.6, 1.8, False),
        ("va_mound_2", "val", "mound", (14.0, 22.0), 1.5, 1.7, False),
        ("te_mound_1", "test", "mound", (-16.0, -20.0), 1.6, 1.8, False),
        ("te_hole_1", "test", "hole", (-2.0, -20.0), 1.5, 1.7, False),
        ("te_mound_missed", "test", "mound", (12.0, -20.0), 1.6, 1.8, True),
    ]
    gt_objs = [
        SyntheticGTObject(
            obj_id=oid,
            split=sp,
            class_name=cls,
            local_xy=lxy,
            utm_xy=(lxy[0] + frame.offset_xyz[0], lxy[1] + frame.offset_xyz[1]),
            height_m=ht,
            radius_m=rad,
            omit_in_preds=omit,
        )
        for oid, sp, cls, lxy, ht, rad, omit in raw_specs
    ]

    verts, tris = _build_terrain_with_frustums(gt_objs)
    save_mesh(odm_dir / "odm_meshing" / "odm_mesh.ply", verts, tris)

    # Orthophoto GeoTIFF covering [-55, 55] around UTM offset at 0.25 m/px (440 x 440)
    ortho_px = 0.25
    ortho_w = ortho_h = 440
    rgba = np.zeros((ortho_h, ortho_w, 4), dtype=np.uint8)
    rgba[:, :, 0] = 175
    rgba[:, :, 1] = 190
    rgba[:, :, 2] = 165
    rgba[:, :, 3] = 255
    ox0 = frame.offset_xyz[0] - 55.0
    oy0 = frame.offset_xyz[1] + 55.0
    for obj in gt_objs:
        px = round((obj.utm_xy[0] - ox0) / ortho_px)
        py = round((oy0 - obj.utm_xy[1]) / ortho_px)
        r_px = max(3, round(obj.radius_m / ortho_px))
        y0, y1 = max(0, py - r_px), min(ortho_h, py + r_px + 1)
        x0, x1 = max(0, px - r_px), min(ortho_w, px + r_px + 1)
        rgba[y0:y1, x0:x1, 0] = 210 if obj.class_name == "mound" else 90
        rgba[y0:y1, x0:x1, 1] = 130
        rgba[y0:y1, x0:x1, 2] = 75 if obj.class_name == "mound" else 210

    write_geotiff_rgba(
        odm_dir / "odm_orthophoto" / "odm_orthophoto.tif",
        rgba,
        (ox0, ortho_px, 0.0, oy0, 0.0, -ortho_px),
        32632,
    )

    # Calibrated oblique + nadir cameras across splits (distorted & pinhole mixed)
    intr_pin = PinholeIntrinsics(fx=1100.0, fy=1100.0, cx=512.0, cy=512.0, w=1024, h=1024)
    intr_rad = SimpleRadialIntrinsics(
        focal=1100.0, cx=512.0, cy=512.0, k1=-0.05, width=1024, height=1024
    )
    cam_specs = [
        (
            "cam_train_a.jpg",
            "train",
            np.array([-22.0, 18.0, 92.0]),
            np.array([-18.0, 22.0, 0.0]),
            intr_rad,
        ),
        (
            "cam_train_b.jpg",
            "train",
            np.array([-14.0, 26.0, 96.0]),
            np.array([-18.0, 22.0, 0.0]),
            intr_pin,
        ),
        ("cam_val_a.jpg", "val", np.array([3.0, 18.0, 92.0]), np.array([7.0, 22.0, 0.0]), intr_rad),
        (
            "cam_val_b.jpg",
            "val",
            np.array([11.0, 26.0, 96.0]),
            np.array([7.0, 22.0, 0.0]),
            intr_pin,
        ),
        (
            "cam_test_a.jpg",
            "test",
            np.array([-6.0, -24.0, 92.0]),
            np.array([-2.0, -20.0, 0.0]),
            intr_rad,
        ),
        (
            "cam_test_b.jpg",
            "test",
            np.array([2.0, -16.0, 96.0]),
            np.array([-2.0, -20.0, 0.0]),
            intr_pin,
        ),
    ]
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    views: dict[str, View] = {}
    views_list: list[View] = []
    cam_split_map: dict[str, str] = {}
    for idx, (cname, sp, center, target, intr) in enumerate(cam_specs):
        mat_r, vec_t = look_at(center, target, up)
        v = View(name=cname, R=mat_r, t=vec_t, intrinsics=intr, image_id=idx + 1)
        views[cname] = v
        views_list.append(v)
        cam_split_map[cname] = sp

    save_synthetic_reconstruction(
        odm_dir / "opensfm" / "reconstruction.json",
        views_list,
        verts[:20],
        project_frame=frame,
    )

    # Export dataset across train/val/test
    classes = ["mound", "hole"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    tile_w = tile_h = 512
    tile_x0, tile_y0 = 256, 256

    (dataset_dir / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: mound\n  1: hole\n",
        encoding="utf-8",
    )

    tile_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    geojson_feats: list[dict[str, Any]] = []
    ann_id = 1
    img_id = 1

    for sp in ("train", "val", "test"):
        sp_objs = [o for o in gt_objs if o.split == sp]
        sp_cams = [cname for cname, csp in cam_split_map.items() if csp == sp]

        coco_images: list[dict[str, Any]] = []
        coco_anns: list[dict[str, Any]] = []
        (dataset_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

        for cname in sp_cams:
            view = views[cname]
            cam_stem = Path(cname).stem
            tname = f"{sp}-{cam_stem}_s{tile_w}_x{tile_x0}_y{tile_y0}.png"
            tpath = dataset_dir / "images" / sp / tname

            # Render simple textured synthetic RGB tile
            tile_rgb: UInt8Image = np.full((tile_h, tile_w, 3), 140, dtype=np.uint8)
            tile_rgb[:, :, 1] = 175
            objs_in_tile: list[dict[str, Any]] = []

            for obj in sp_objs:
                ring3d = _object_ring_world(obj)
                uv, valid = view.project(ring3d)
                if not bool(valid.all()):
                    continue
                uv_tile = uv - np.array([[float(tile_x0), float(tile_y0)]], dtype=np.float64)
                mn = np.min(uv_tile, axis=0)
                mx = np.max(uv_tile, axis=0)
                if mx[0] < 10.0 or mn[0] > tile_w - 10.0 or mx[1] < 10.0 or mn[1] > tile_h - 10.0:
                    continue
                uv_clipped = np.clip(uv_tile, 2.0, float(tile_w - 2))
                x_min, y_min = float(np.min(uv_clipped[:, 0])), float(np.min(uv_clipped[:, 1]))
                x_max, y_max = float(np.max(uv_clipped[:, 0])), float(np.max(uv_clipped[:, 1]))
                bw, bh = x_max - x_min, y_max - y_min
                if bw < 6.0 or bh < 6.0:
                    continue

                # Paint bright object blob onto tile RGB so snippet crop shows something visually
                ix0, iy0 = round(x_min), round(y_min)
                ix1, iy1 = round(x_max), round(y_max)
                tile_rgb[iy0:iy1, ix0:ix1, :] = (
                    [215, 135, 80] if obj.class_name == "mound" else [80, 145, 220]
                )

                ring_pts: Points2D = as_points2d(uv_clipped)
                objs_in_tile.append(
                    {
                        "obj": obj,
                        "ring": ring_pts,
                        "bbox_xywh": [x_min, y_min, bw, bh],
                        "bbox_xyxy": [x_min, y_min, x_max, y_max],
                    }
                )

            write_image(tpath, tile_rgb)
            cur_img_id = img_id
            img_id += 1
            coco_images.append(
                {
                    "id": cur_img_id,
                    "file_name": tname,
                    "width": tile_w,
                    "height": tile_h,
                    "source_image": cname,
                    "tile": [tile_x0, tile_y0, tile_x0 + tile_w, tile_y0 + tile_h],
                }
            )

            # Write annotations in requested format(s)
            yolo_lines: list[str] = []
            labelme_shapes: list[dict[str, Any]] = []

            for rec in objs_in_tile:
                obj = rec["obj"]
                ring = rec["ring"]
                x0_b, y0_b, bw, bh = rec["bbox_xywh"]
                x1_b, y1_b = x0_b + bw, y0_b + bh
                cid_coco = class_to_idx[obj.class_name] + 1
                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": cur_img_id,
                        "category_id": cid_coco,
                        "bbox": [round(x0_b, 2), round(y0_b, 2), round(bw, 2), round(bh, 2)],
                        "area": round(shoelace_area(ring), 2),
                        "segmentation": [[round(float(v), 2) for pt in ring for v in pt]],
                        "iscrowd": 0,
                        "link_id": obj.obj_id,
                    }
                )
                ann_id += 1

                cid_yolo = class_to_idx[obj.class_name]
                if yolo_seg:
                    coords = " ".join(
                        f"{float(pt[0]) / tile_w:.6f} {float(pt[1]) / tile_h:.6f}" for pt in ring
                    )
                    yolo_lines.append(f"{cid_yolo} {coords}")
                else:
                    xc = (x0_b + 0.5 * bw) / tile_w
                    yc = (y0_b + 0.5 * bh) / tile_h
                    yolo_lines.append(
                        f"{cid_yolo} {xc:.6f} {yc:.6f} {bw / tile_w:.6f} {bh / tile_h:.6f}"
                    )

                if labelme_mode == "mask":
                    mw = max(4, math.ceil(bw))
                    mh = max(4, math.ceil(bh))
                    mask_arr = np.full((mh, mw), 255, dtype=np.uint8)
                    labelme_shapes.append(
                        {
                            "label": obj.class_name,
                            "points": [
                                [float(x0_b), float(y0_b)],
                                [float(x0_b + mw), float(y0_b + mh)],
                            ],
                            "shape_type": "mask",
                            "mask": _encode_mask_png_b64(mask_arr),
                            "flags": {},
                        }
                    )
                elif labelme_mode == "rectangle":
                    labelme_shapes.append(
                        {
                            "label": obj.class_name,
                            "points": [[x0_b, y0_b], [x1_b, y1_b]],
                            "shape_type": "rectangle",
                            "flags": {},
                        }
                    )
                else:
                    labelme_shapes.append(
                        {
                            "label": obj.class_name,
                            "points": [[float(p[0]), float(p[1])] for p in ring],
                            "shape_type": "polygon",
                            "flags": {},
                        }
                    )

            if gt_format == "yolo":
                (dataset_dir / "labels" / sp / f"{Path(tname).stem}.txt").write_text(
                    "\n".join(yolo_lines), encoding="utf-8"
                )
            elif gt_format == "labelme":
                lm_payload: dict[str, Any] = {
                    "version": "5.5.0",
                    "flags": {},
                    "shapes": labelme_shapes,
                    "imagePath": tname,
                    "imageData": None,
                    "imageHeight": tile_h,
                    "imageWidth": tile_w,
                }
                (dataset_dir / "images" / sp / f"{Path(tname).stem}.json").write_text(
                    json.dumps(lm_payload, indent=2), encoding="utf-8"
                )

            tile_records[sp].append(
                {
                    "image_id": cur_img_id,
                    "tile_filename": tname,
                    "source_image": cname,
                    "tile_w": tile_w,
                    "tile_h": tile_h,
                    "objects": objs_in_tile,
                }
            )

        if gt_format == "coco":
            (dataset_dir / "annotations").mkdir(parents=True, exist_ok=True)
            coco_payload = {
                "images": coco_images,
                "annotations": coco_anns,
                "categories": [
                    {"id": idx + 1, "name": name, "supercategory": "object"}
                    for idx, name in enumerate(classes)
                ],
            }
            (dataset_dir / "annotations" / f"instances_{sp}.json").write_text(
                json.dumps(coco_payload, indent=2), encoding="utf-8"
            )

    if include_footprints_geojson:
        for obj in gt_objs:
            ux, uy = obj.utm_xy
            r = obj.radius_m * 0.85
            ring_wgs = [
                list(frame.utm_to_wgs84(ux - r, uy - r)),
                list(frame.utm_to_wgs84(ux + r, uy - r)),
                list(frame.utm_to_wgs84(ux + r, uy + r)),
                list(frame.utm_to_wgs84(ux - r, uy + r)),
                list(frame.utm_to_wgs84(ux - r, uy - r)),
            ]
            geojson_feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring_wgs]},
                    "properties": {
                        "feature_type": "object_3d",
                        "object_id": obj.obj_id,
                        "label": obj.class_name,
                        "split": obj.split,
                        "radius_m": obj.radius_m,
                    },
                }
            )
        (dataset_dir / "footprints.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": geojson_feats}, indent=2),
            encoding="utf-8",
        )

    (dataset_dir / "export_summary.json").write_text(
        json.dumps({"categories": classes, "tile_size": tile_w}, indent=2),
        encoding="utf-8",
    )

    return SyntheticSurveyBundle(
        root_dir=root,
        odm_dir=odm_dir,
        dataset_dir=dataset_dir,
        project_frame=frame,
        gt_objects=tuple(gt_objs),
        views=views,
        tile_records=tile_records,
    )


def write_synthetic_predictions(
    bundle: SyntheticSurveyBundle,
    preds_dir: Path,
    *,
    pred_format: str = "coco",
    yolo_seg: bool = False,
    add_low_conf_clutter: bool = True,
    add_test_high_conf_fp: bool = True,
    respect_omitted_fn: bool = True,
    pixel_jitter: float = 4.0,
) -> Path:
    """Export multi-format prediction files across train, val, and test splits."""
    out = Path(preds_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    classes = ["mound", "hole"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    for sp in ("train", "val", "test"):
        t_recs = bundle.tile_records.get(sp, [])
        coco_list: list[dict[str, Any]] = []
        csv_rows: list[dict[str, Any]] = []
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)

        for t_idx, trec in enumerate(t_recs):
            tname = str(trec["tile_filename"])
            img_id = int(trec["image_id"])
            tw, th = int(trec["tile_w"]), int(trec["tile_h"])
            yolo_lines: list[str] = []
            lm_shapes: list[dict[str, Any]] = []

            for obj_rec in trec["objects"]:
                obj: SyntheticGTObject = obj_rec["obj"]
                if respect_omitted_fn and obj.omit_in_preds:
                    continue
                ring: Points2D = obj_rec["ring"] + np.array([[pixel_jitter, pixel_jitter * 0.5]])
                ring = as_points2d(np.clip(ring, 1.0, float(tw - 2)))
                x0, y0, bw, bh = obj_rec["bbox_xywh"]
                x0 = min(float(tw - 10), max(1.0, x0 + pixel_jitter))
                y0 = min(float(th - 10), max(1.0, y0 + pixel_jitter * 0.5))
                x1, y1 = min(float(tw - 2), x0 + bw), min(float(th - 2), y0 + bh)
                bw, bh = x1 - x0, y1 - y0
                conf = 0.86 if t_idx == 0 else 0.78

                coco_list.append(
                    {
                        "image_id": img_id,
                        "category_id": class_to_idx[obj.class_name] + 1,
                        "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                        "segmentation": [[round(float(v), 2) for p in ring for v in p]],
                        "score": conf,
                    }
                )
                csv_rows.append(
                    {
                        "tile_filename": tname,
                        "class_name": obj.class_name,
                        "confidence": conf,
                        "xmin": round(x0, 2),
                        "ymin": round(y0, 2),
                        "xmax": round(x1, 2),
                        "ymax": round(y1, 2),
                    }
                )
                cid_y = class_to_idx[obj.class_name]
                if yolo_seg:
                    poly_str = " ".join(
                        f"{float(p[0]) / tw:.6f} {float(p[1]) / th:.6f}" for p in ring
                    )
                    yolo_lines.append(f"{cid_y} {poly_str} {conf:.4f}")
                else:
                    xc = (x0 + 0.5 * bw) / tw
                    yc = (y0 + 0.5 * bh) / th
                    yolo_lines.append(
                        f"{cid_y} {xc:.6f} {yc:.6f} {bw / tw:.6f} {bh / th:.6f} {conf:.4f}"
                    )

                lm_shapes.append(
                    {
                        "label": obj.class_name,
                        "points": [[float(p[0]), float(p[1])] for p in ring],
                        "shape_type": "polygon",
                        "confidence": conf,
                    }
                )

            # Inject low-confidence FP noise in corner (away from any GT object!)
            if add_low_conf_clutter:
                clutter_box = [20.0, 20.0, 48.0, 48.0]
                clutter_conf = 0.18
                coco_list.append(
                    {
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": clutter_box,
                        "score": clutter_conf,
                    }
                )
                csv_rows.append(
                    {
                        "tile_filename": tname,
                        "class_name": "mound",
                        "confidence": clutter_conf,
                        "xmin": 20.0,
                        "ymin": 20.0,
                        "xmax": 68.0,
                        "ymax": 68.0,
                    }
                )
                yolo_lines.append(
                    f"0 {(20 + 24) / tw:.6f} {(20 + 24) / th:.6f} {48 / tw:.6f} {48 / th:.6f} {clutter_conf:.4f}"
                )
                lm_shapes.append(
                    {
                        "label": "mound",
                        "points": [[20.0, 20.0], [68.0, 68.0]],
                        "shape_type": "rectangle",
                        "confidence": clutter_conf,
                    }
                )

            # Inject 1 high-confidence FP on test first tile (triggers FP snippet!)
            if add_test_high_conf_fp and sp == "test" and t_idx == 0:
                fp_x0, fp_y0, fp_bw, fp_bh = 40.0, 420.0, 52.0, 52.0
                fp_conf = 0.91
                coco_list.append(
                    {
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [fp_x0, fp_y0, fp_bw, fp_bh],
                        "score": fp_conf,
                    }
                )
                csv_rows.append(
                    {
                        "tile_filename": tname,
                        "class_name": "mound",
                        "confidence": fp_conf,
                        "xmin": fp_x0,
                        "ymin": fp_y0,
                        "xmax": fp_x0 + fp_bw,
                        "ymax": fp_y0 + fp_bh,
                    }
                )
                yolo_lines.append(
                    f"0 {(fp_x0 + 0.5 * fp_bw) / tw:.6f} {(fp_y0 + 0.5 * fp_bh) / th:.6f} {fp_bw / tw:.6f} {fp_bh / th:.6f} {fp_conf:.4f}"
                )
                lm_shapes.append(
                    {
                        "label": "mound",
                        "points": [[fp_x0, fp_y0], [fp_x0 + fp_bw, fp_y0 + fp_bh]],
                        "shape_type": "rectangle",
                        "confidence": fp_conf,
                    }
                )

            if pred_format == "yolo":
                (out / "labels" / sp / f"{Path(tname).stem}.txt").write_text(
                    "\n".join(yolo_lines), encoding="utf-8"
                )
            elif pred_format == "labelme":
                lm_payload = {
                    "version": "5.5.0",
                    "shapes": lm_shapes,
                    "imagePath": tname,
                    "imageHeight": th,
                    "imageWidth": tw,
                }
                (out / "images" / sp / f"{Path(tname).stem}.json").write_text(
                    json.dumps(lm_payload, indent=2), encoding="utf-8"
                )

        if pred_format == "coco":
            (out / f"predictions_{sp}.json").write_text(
                json.dumps(coco_list, indent=2), encoding="utf-8"
            )
        elif pred_format == "csv":
            csv_file = out / f"{sp}_predictions.csv"
            with csv_file.open("w", newline="", encoding="utf-8") as f:
                fieldnames = [
                    "tile_filename",
                    "class_name",
                    "confidence",
                    "xmin",
                    "ymin",
                    "xmax",
                    "ymax",
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)

    return out
