"""Dataset & prediction loaders supporting all RayLabel outputs (COCO, YOLO, Labelme) and CSV."""

from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from raycluster._typed.odm import ProjectFrame
from raycluster._typed.raster import raster_size
from raycluster._typed.shapes import decode_mask_to_exterior_ring
from raycluster._typed.yaml_cfg import read_yaml_dict
from raycluster.config import GTFormat, PredFormat
from raycluster.types import Points2D, as_points2d

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
_TILE_PATTERN = re.compile(r"^(?P<base>.+?)_s(?P<size>\d+)_x(?P<x0>\d+)_y(?P<y0>\d+)$")
_LEGACY_TILE_PATTERN = re.compile(r"^(?P<base>.+?)_(?P<x0>\d+)_(?P<y0>\d+)$")


@dataclass(frozen=True, slots=True)
class TileOrigin:
    """Pixel crop geometry linking an exported dataset slice back to its parent ODM image."""

    tile_filename: str
    source_image: str
    x0: int
    y0: int
    read_w: int
    read_h: int
    out_w: int
    out_h: int
    split: str = ""


@dataclass(frozen=True, slots=True)
class Detection2D:
    """Unified 2D ground-truth or predicted object in tile-local pixel coordinates."""

    tile_filename: str
    tile_stem: str
    source_image: str
    tile_width: int
    tile_height: int
    class_name: str
    ring_tile_px: Points2D
    bbox_xyxy_tile: tuple[float, float, float, float]
    confidence: float = 1.0
    link_id: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalGT3D:
    """Ground-truth 3D object parsed from ``footprints.geojson`` or external field GNSS GeoJSON."""

    object_id: str
    class_name: str
    centroid_utm: tuple[float, float, float]
    radius_m: float
    footprint_utm: Points2D | None = None
    split: str = ""
    tiles: tuple[str, ...] = ()


@dataclass(slots=True)
class DatasetSplitData:
    """All imagery, tile origins, and 2D ground truth annotations for one dataset split."""

    split: str
    image_paths: dict[str, Path]
    tile_origins: dict[str, TileOrigin]
    gt_detections: list[Detection2D]
    class_names: tuple[str, ...]
    coco_gt_path: Path | None = None
    coco_id_to_filename: dict[str, str] = field(default_factory=dict[str, str])
    coco_category_id_to_name: dict[int, str] = field(default_factory=dict[int, str])


@dataclass(slots=True)
class LoadedRayLabelDataset:
    """Complete RayLabel export dataset parsed into normalized split records."""

    dataset_dir: Path
    splits: dict[str, DatasetSplitData]
    class_names: tuple[str, ...]
    class_id_to_name: dict[int, str] = field(default_factory=dict[int, str])
    geojson_gt_objects: list[ExternalGT3D] = field(default_factory=list[ExternalGT3D])
    export_summary: dict[str, Any] = field(default_factory=dict[str, Any])


def _as_dict_sa(val: Any) -> dict[str, Any]:
    return cast(dict[str, Any], val) if isinstance(val, dict) else {}


def _as_list_any(val: Any) -> list[Any]:
    return cast(list[Any], val) if isinstance(val, list) else []


def _strip_split_prefix(stem: str) -> str:
    low = stem.lower()
    for pref in ("train-", "val-", "test-"):
        if low.startswith(pref):
            return stem[len(pref) :]
    return stem


def _ring_to_xyxy(ring: Points2D) -> tuple[float, float, float, float]:
    mn = np.min(ring, axis=0)
    mx = np.max(ring, axis=0)
    return (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))


def _rect_to_ring(x0: float, y0: float, x1: float, y1: float) -> Points2D:
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
    return as_points2d(
        np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=np.float64)
    )


def _parse_class_names_from_yaml(data_yaml: Path) -> dict[int, str]:
    if not data_yaml.is_file():
        return {}
    data = read_yaml_dict(data_yaml)
    names_raw: Any = data.get("names")
    if isinstance(names_raw, dict):
        out: dict[int, str] = {}
        for k, v in cast(dict[Any, Any], names_raw).items():
            out[int(k)] = str(v)
        return out
    if isinstance(names_raw, list):
        return {idx: str(name) for idx, name in enumerate(cast(list[Any], names_raw))}
    return {}


def _load_footprints_geojson(
    geojson_path: Path,
) -> tuple[dict[str, TileOrigin], list[ExternalGT3D]]:
    """Extract tile origins and pre-clustered ``object_3d`` entries from RayLabel GeoJSON."""
    tile_map: dict[str, TileOrigin] = {}
    objects_3d: list[ExternalGT3D] = []
    if not geojson_path.is_file():
        return tile_map, objects_3d

    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    for feat in payload.get("features", []):
        props: dict[str, Any] = feat.get("properties", {})
        ftype = props.get("feature_type", "")
        if ftype == "object_3d":
            geom = feat.get("geometry", {})
            coords_raw = geom.get("coordinates", [])
            poly_utm: Points2D | None = None
            cx, cy = 0.0, 0.0
            if geom.get("type") == "Polygon" and coords_raw:
                pts = np.asarray(coords_raw[0], dtype=np.float64)[:, :2]
                if len(pts) >= 4:
                    pts = pts[:-1]
                poly_utm = as_points2d(pts)
                cx = float(np.mean(poly_utm[:, 0]))
                cy = float(np.mean(poly_utm[:, 1]))
            elif geom.get("type") == "Point" and len(coords_raw) >= 2:
                cx, cy = float(coords_raw[0]), float(coords_raw[1])
            tiles = tuple(str(t) for t in props.get("tiles", []))
            objects_3d.append(
                ExternalGT3D(
                    object_id=str(props.get("object_id", f"obj_{len(objects_3d)}")),
                    class_name=str(props.get("label", "object")),
                    centroid_utm=(cx, cy, 0.0),
                    radius_m=float(props.get("radius_m", 1.0)),
                    footprint_utm=poly_utm,
                    split=str(props.get("split", "")),
                    tiles=tiles,
                )
            )
    return tile_map, objects_3d


def _infer_tile_origin(
    tile_filename: str,
    tile_w: int,
    tile_h: int,
    split: str,
    known_origins: dict[str, TileOrigin],
) -> TileOrigin:
    stem = Path(tile_filename).stem
    if tile_filename in known_origins:
        return known_origins[tile_filename]
    if stem in known_origins:
        return known_origins[stem]

    clean_stem = _strip_split_prefix(stem)
    m = _TILE_PATTERN.match(clean_stem) or _LEGACY_TILE_PATTERN.match(clean_stem)
    if m:
        base = m.group("base")
        x0 = int(m.group("x0"))
        y0 = int(m.group("y0"))
        # Preserve image extension fallback with parent stem
        return TileOrigin(
            tile_filename=tile_filename,
            source_image=base,
            x0=x0,
            y0=y0,
            read_w=tile_w,
            read_h=tile_h,
            out_w=tile_w,
            out_h=tile_h,
            split=split,
        )

    return TileOrigin(
        tile_filename=tile_filename,
        source_image=clean_stem,
        x0=0,
        y0=0,
        read_w=tile_w,
        read_h=tile_h,
        out_w=tile_w,
        out_h=tile_h,
        split=split,
    )


def _discover_split_images(dataset_dir: Path, split: str) -> dict[str, Path]:
    cand_dirs = [
        dataset_dir / "images" / split,
        dataset_dir / split / "images",
    ]
    out: dict[str, Path] = {}
    for d in cand_dirs:
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    out[p.stem] = p
                    out[p.name] = p
            break
    return out


def _image_dims(
    img_path: Path | None, cache: dict[str, tuple[int, int]], key: str
) -> tuple[int, int]:
    if key in cache:
        return cache[key]
    if img_path is not None and img_path.is_file():
        w, h = raster_size(img_path)
        cache[key] = (w, h)
        return w, h
    return (1024, 1024)


def _load_slice_metadata(dataset_dir: Path) -> dict[str, TileOrigin]:
    """Optional support for ``_trainer_dataset_prep`` style ``slice_metadata.json``."""
    meta_path = dataset_dir / "slice_metadata.json"
    if not meta_path.is_file():
        return {}
    payload: Any = json.loads(meta_path.read_text(encoding="utf-8"))
    origins: dict[str, TileOrigin] = {}
    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(payload, dict):
        payload_d = _as_dict_sa(payload)
        slices_obj: Any = payload_d.get("slices", payload_d)
        if isinstance(slices_obj, dict):
            for k, v in cast(dict[Any, Any], slices_obj).items():
                if isinstance(v, dict):
                    entries.append((str(k), _as_dict_sa(v)))
        elif isinstance(slices_obj, list):
            for item_raw in cast(list[Any], slices_obj):
                if isinstance(item_raw, dict):
                    item = _as_dict_sa(item_raw)
                    fname_key = str(
                        item.get("tile_filename")
                        or item.get("file_name")
                        or item.get("slice_name", "")
                    )
                    entries.append((fname_key, item))
    for fname, info in entries:
        if not fname:
            continue
        x0 = int(info.get("x0", info.get("x_offset", 0)))
        y0 = int(info.get("y0", info.get("y_offset", 0)))
        w = int(info.get("read_w", info.get("width", info.get("slice_width", 1024))))
        h = int(info.get("read_h", info.get("height", info.get("slice_height", 1024))))
        src_img = str(info.get("source_image") or info.get("parent_image") or Path(fname).stem)
        origin = TileOrigin(
            tile_filename=fname,
            source_image=src_img,
            x0=x0,
            y0=y0,
            read_w=w,
            read_h=h,
            out_w=int(info.get("out_w", w)),
            out_h=int(info.get("out_h", h)),
            split=str(info.get("split", "")),
        )
        origins[fname] = origin
        origins[Path(fname).stem] = origin
    return origins


def _load_coco_lookup(
    coco_path: Path,
    split: str,
) -> tuple[dict[str, str], dict[int, str], dict[str, TileOrigin]]:
    """Extract image ID -> filename, category ID -> name, and TileOrigins from COCO GT."""
    if not coco_path.is_file():
        return {}, {}, {}
    payload: Any = json.loads(coco_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}, {}, {}
    payload_d = _as_dict_sa(payload)
    id_to_file: dict[str, str] = {}
    origins: dict[str, TileOrigin] = {}
    for im_raw in _as_list_any(payload_d.get("images")):
        im = _as_dict_sa(im_raw)
        img_id: Any = im.get("id")
        fname = str(im.get("file_name", ""))
        if img_id is not None and fname:
            id_to_file[str(img_id)] = fname
        tile_coords = _as_list_any(im.get("tile"))
        if fname and "source_image" in im and len(tile_coords) == 4:
            x0, y0, x1, y1 = (int(v) for v in tile_coords)
            w = int(im.get("width", max(1, x1 - x0)))
            h = int(im.get("height", max(1, y1 - y0)))
            origins[fname] = TileOrigin(
                tile_filename=fname,
                source_image=str(im["source_image"]),
                x0=x0,
                y0=y0,
                read_w=max(1, x1 - x0),
                read_h=max(1, y1 - y0),
                out_w=w,
                out_h=h,
                split=split,
            )
    cat_map: dict[int, str] = {}
    for cat_raw in _as_list_any(payload_d.get("categories")):
        cat = _as_dict_sa(cat_raw)
        cat_map[int(cat["id"])] = str(cat["name"])
    return id_to_file, cat_map, origins


def _parse_coco_ring(obj: dict[str, Any]) -> Points2D | None:
    seg: Any = obj.get("segmentation")
    if isinstance(seg, list):
        seg_list = cast(list[Any], seg)
        if seg_list and isinstance(seg_list[0], list):
            first_ring = cast(list[Any], seg_list[0])
            if len(first_ring) >= 6:
                return as_points2d(np.asarray(first_ring, dtype=np.float64).reshape(-1, 2))
    bbox = _as_list_any(obj.get("bbox"))
    if len(bbox) == 4:
        bx, by, bw, bh = (float(v) for v in bbox)
        if bw > 0.0 and bh > 0.0:
            return _rect_to_ring(bx, by, bx + bw, by + bh)
    return None


def _known_tile_stems(
    image_paths: dict[str, Path],
    known_origins: dict[str, TileOrigin],
) -> set[str]:
    stems = {Path(k).stem for k in image_paths}
    stems.update(Path(k).stem for k in known_origins)
    return stems


def _load_coco_annotations_or_preds(
    coco_path: Path,
    *,
    is_predictions: bool,
    image_paths: dict[str, Path],
    known_origins: dict[str, TileOrigin],
    split: str,
    class_names_fallback: dict[int, str],
    coco_id_to_filename: dict[str, str] | None = None,
    coco_category_id_to_name: dict[int, str] | None = None,
    filter_to_known_tiles: bool = False,
) -> tuple[list[Detection2D], dict[str, TileOrigin], tuple[str, ...]]:
    payload: Any = json.loads(coco_path.read_text(encoding="utf-8"))
    origins = dict(known_origins)
    dims_cache: dict[str, tuple[int, int]] = {}
    id_lookup = coco_id_to_filename or {}
    cat_override = coco_category_id_to_name or {}
    known_stems = (
        _known_tile_stems(image_paths, known_origins) if filter_to_known_tiles else set[str]()
    )

    # Case A: Standard COCO prediction results array: [{"image_id", "category_id", "bbox", "score"}]
    if isinstance(payload, list):
        by_stem: dict[str, str] = {p.stem: p.name for p in image_paths.values() if p.is_file()}
        item_dicts = [_as_dict_sa(x) for x in cast(list[Any], payload) if isinstance(x, dict)]
        observed_cat_ids = {
            int(it["category_id"]) for it in item_dicts if it.get("category_id") is not None
        }
        zero_based = 0 in observed_cat_ids
        cat_map_1based = {idx + 1: name for idx, name in sorted(class_names_fallback.items())}
        fallback_map = class_names_fallback if zero_based else cat_map_1based

        dets: list[Detection2D] = []
        for item in item_dicts:
            raw_img_id: Any = item.get("image_id")
            if raw_img_id is None:
                continue
            id_str = str(raw_img_id)
            mapped = id_lookup.get(id_str)
            if mapped is not None:
                fname = mapped
            elif id_str in image_paths:
                fname = image_paths[id_str].name
            elif Path(id_str).stem in by_stem:
                fname = by_stem[Path(id_str).stem]
            else:
                if known_stems and Path(id_str).stem not in known_stems:
                    continue
                fname = id_str
            if known_stems and Path(fname).stem not in known_stems:
                continue
            w, h = _image_dims(
                image_paths.get(fname) or image_paths.get(Path(fname).stem), dims_cache, fname
            )
            origin = _infer_tile_origin(fname, w, h, split, origins)
            origins.setdefault(fname, origin)
            cls_idx = int(item.get("category_id", 1))
            cls_name = cat_override.get(
                cls_idx,
                fallback_map.get(
                    cls_idx,
                    class_names_fallback.get(cls_idx, f"class_{cls_idx}"),
                ),
            )
            score = float(item.get("score", item.get("confidence", 1.0)))

            ring = _parse_coco_ring(item)
            if ring is None or len(ring) < 3:
                continue

            dets.append(
                Detection2D(
                    tile_filename=fname,
                    tile_stem=Path(fname).stem,
                    source_image=origin.source_image,
                    tile_width=w,
                    tile_height=h,
                    class_name=cls_name,
                    ring_tile_px=ring,
                    bbox_xyxy_tile=_ring_to_xyxy(ring),
                    confidence=score,
                )
            )
        return dets, origins, tuple(sorted({d.class_name for d in dets}))

    # Case B: COCO dataset dict {"images", "annotations", "categories"}
    payload_d = _as_dict_sa(payload)
    images_by_id: dict[Any, dict[str, Any]] = {}
    for im_raw in _as_list_any(payload_d.get("images")):
        im = _as_dict_sa(im_raw)
        img_id = im["id"]
        images_by_id[img_id] = im
        fname = str(im.get("file_name", f"{img_id}.png"))
        w = int(im.get("width", 1024))
        h = int(im.get("height", 1024))
        dims_cache[fname] = (w, h)
        tile_coords = _as_list_any(im.get("tile"))
        if "source_image" in im and len(tile_coords) == 4:
            x0, y0, x1, y1 = (int(v) for v in tile_coords)
            origins[fname] = TileOrigin(
                tile_filename=fname,
                source_image=str(im["source_image"]),
                x0=x0,
                y0=y0,
                read_w=max(1, x1 - x0),
                read_h=max(1, y1 - y0),
                out_w=w,
                out_h=h,
                split=split,
            )

    cat_names: dict[int, str] = {}
    for cat_raw in _as_list_any(payload_d.get("categories")):
        cat = _as_dict_sa(cat_raw)
        cat_names[int(cat["id"])] = str(cat["name"])

    dets_dict: list[Detection2D] = []
    for ann_raw in _as_list_any(payload_d.get("annotations")):
        ann = _as_dict_sa(ann_raw)
        im_info = images_by_id.get(ann.get("image_id"))
        if im_info is None:
            continue
        fname = str(im_info["file_name"])
        if known_stems and Path(fname).stem not in known_stems:
            continue
        w, h = dims_cache.get(fname, (1024, 1024))
        origin = _infer_tile_origin(fname, w, h, split, origins)
        origins.setdefault(fname, origin)
        cid = int(ann.get("category_id", 1))
        cls_name = cat_names.get(cid, class_names_fallback.get(cid, f"class_{cid}"))
        score = float(ann.get("score", ann.get("confidence", 1.0)))
        if is_predictions and "score" not in ann and "confidence" not in ann:
            score = 1.0

        ring = _parse_coco_ring(ann)
        if ring is None or len(ring) < 3:
            continue

        link_val: Any = ann.get("link_id")
        dets_dict.append(
            Detection2D(
                tile_filename=fname,
                tile_stem=Path(fname).stem,
                source_image=origin.source_image,
                tile_width=w,
                tile_height=h,
                class_name=cls_name,
                ring_tile_px=ring,
                bbox_xyxy_tile=_ring_to_xyxy(ring),
                confidence=score,
                link_id=str(link_val) if link_val is not None else None,
            )
        )
    ordered_cats = tuple(cat_names[k] for k in sorted(cat_names)) or tuple(
        sorted({d.class_name for d in dets_dict})
    )
    return dets_dict, origins, ordered_cats


def _load_yolo_folder(
    labels_dir: Path,
    *,
    is_predictions: bool,
    image_paths: dict[str, Path],
    known_origins: dict[str, TileOrigin],
    split: str,
    class_names_map: dict[int, str],
    filter_to_known_tiles: bool = False,
) -> tuple[list[Detection2D], dict[str, TileOrigin], tuple[str, ...]]:
    origins = dict(known_origins)
    dims_cache: dict[str, tuple[int, int]] = {}
    dets: list[Detection2D] = []
    if not labels_dir.is_dir():
        return dets, origins, ()

    known_stems = (
        _known_tile_stems(image_paths, known_origins) if filter_to_known_tiles else set[str]()
    )
    for txt_path in sorted(labels_dir.glob("*.txt")):
        stem = txt_path.stem
        if known_stems and stem not in known_stems:
            continue
        img_p = image_paths.get(stem)
        fname = img_p.name if img_p is not None else f"{stem}.png"
        w, h = _image_dims(img_p, dims_cache, fname)
        origin = _infer_tile_origin(fname, w, h, split, origins)
        origins.setdefault(fname, origin)

        text = txt_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_idx = int(float(parts[0]))
                nums = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            cls_name = class_names_map.get(cls_idx, f"class_{cls_idx}")

            # 4 values = bbox; 5 values = bbox + conf; >=6 even = polygon; >=7 odd = polygon + conf
            if len(nums) in (4, 5):
                xc, yc, bw, bh = nums[0], nums[1], nums[2], nums[3]
                conf = nums[4] if len(nums) == 5 else 1.0
                if bw <= 0.0 or bh <= 0.0:
                    continue
                x0 = (xc - 0.5 * bw) * float(w)
                x1 = (xc + 0.5 * bw) * float(w)
                y0 = (yc - 0.5 * bh) * float(h)
                y1 = (yc + 0.5 * bh) * float(h)
                ring = _rect_to_ring(x0, y0, x1, y1)
            elif len(nums) >= 6:
                if len(nums) % 2 == 1:
                    conf = nums[-1]
                    poly_vals = nums[:-1]
                else:
                    conf = 1.0
                    poly_vals = nums
                pts = np.asarray(poly_vals, dtype=np.float64).reshape(-1, 2)
                pts[:, 0] *= float(w)
                pts[:, 1] *= float(h)
                ring = as_points2d(pts)
            else:
                continue

            if not is_predictions and len(nums) not in (5,) and len(nums) % 2 == 0:
                conf = 1.0

            dets.append(
                Detection2D(
                    tile_filename=fname,
                    tile_stem=stem,
                    source_image=origin.source_image,
                    tile_width=w,
                    tile_height=h,
                    class_name=cls_name,
                    ring_tile_px=ring,
                    bbox_xyxy_tile=_ring_to_xyxy(ring),
                    confidence=float(conf),
                )
            )
    return dets, origins, tuple(sorted({d.class_name for d in dets}))


def _load_labelme_folder(
    labelme_dir: Path,
    *,
    image_paths: dict[str, Path],
    known_origins: dict[str, TileOrigin],
    split: str,
    filter_to_known_tiles: bool = False,
) -> tuple[list[Detection2D], dict[str, TileOrigin], tuple[str, ...]]:
    origins = dict(known_origins)
    dims_cache: dict[str, tuple[int, int]] = {}
    dets: list[Detection2D] = []
    if not labelme_dir.is_dir():
        return dets, origins, ()

    known_stems = (
        _known_tile_stems(image_paths, known_origins) if filter_to_known_tiles else set[str]()
    )
    for jp in sorted(labelme_dir.glob("*.json")):
        if jp.name in ("export_summary.json", "slice_metadata.json"):
            continue
        data_raw: Any = json.loads(jp.read_text(encoding="utf-8"))
        if not isinstance(data_raw, dict):
            continue
        data = _as_dict_sa(data_raw)
        if "shapes" not in data:
            continue
        stem = jp.stem
        img_name_raw = str(data.get("imagePath", "")).strip()
        fname = Path(img_name_raw).name if img_name_raw else f"{stem}.png"
        if known_stems and stem not in known_stems and Path(fname).stem not in known_stems:
            continue
        img_p = image_paths.get(fname) or image_paths.get(stem)
        w = int(data.get("imageWidth") or 0)
        h = int(data.get("imageHeight") or 0)
        if w <= 0 or h <= 0:
            w, h = _image_dims(img_p, dims_cache, fname)
        origin = _infer_tile_origin(fname, w, h, split, origins)
        origins.setdefault(fname, origin)

        for shape_raw in _as_list_any(data.get("shapes")):
            if not isinstance(shape_raw, dict):
                continue
            shape = _as_dict_sa(shape_raw)
            label = str(shape.get("label", "object"))
            stype = str(shape.get("shape_type", "polygon")).lower()
            flags = _as_dict_sa(shape.get("flags"))
            rl_meta = _as_dict_sa(shape.get("raylabel"))
            raw_pts = _as_list_any(shape.get("points"))

            conf_raw: Any = shape.get(
                "confidence", shape.get("score", flags.get("confidence", 1.0))
            )
            conf = float(conf_raw) if conf_raw is not None else 1.0
            link_id = str(rl_meta["link_id"]) if rl_meta.get("link_id") else None

            ring: Points2D | None = None
            if stype == "mask":
                mask_b64 = str(shape.get("mask", ""))
                p0 = _as_list_any(raw_pts[0]) if raw_pts else []
                ox = float(p0[0]) if len(p0) >= 2 else 0.0
                oy = float(p0[1]) if len(p0) >= 2 else 0.0
                ring = decode_mask_to_exterior_ring(mask_b64, (ox, oy))
            elif stype == "rectangle" or len(raw_pts) == 2:
                if len(raw_pts) == 2:
                    p0 = _as_list_any(raw_pts[0])
                    p1 = _as_list_any(raw_pts[1])
                    if len(p0) >= 2 and len(p1) >= 2:
                        ring = _rect_to_ring(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
            elif len(raw_pts) >= 3:
                ring = as_points2d(np.asarray(raw_pts, dtype=np.float64)[:, :2])

            if ring is None or len(ring) < 3:
                continue

            dets.append(
                Detection2D(
                    tile_filename=fname,
                    tile_stem=stem,
                    source_image=origin.source_image,
                    tile_width=w,
                    tile_height=h,
                    class_name=label,
                    ring_tile_px=ring,
                    bbox_xyxy_tile=_ring_to_xyxy(ring),
                    confidence=conf,
                    link_id=link_id,
                )
            )
    return dets, origins, tuple(sorted({d.class_name for d in dets}))


def _load_csv_predictions(
    csv_path: Path,
    *,
    image_paths: dict[str, Path],
    known_origins: dict[str, TileOrigin],
    split: str,
    class_names_map: dict[int, str],
) -> tuple[list[Detection2D], dict[str, TileOrigin], tuple[str, ...]]:
    origins = dict(known_origins)
    dims_cache: dict[str, tuple[int, int]] = {}
    dets: list[Detection2D] = []
    if not csv_path.is_file():
        return dets, origins, ()

    stems_known = _known_tile_stems(image_paths, known_origins)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_fn = str(
                row.get("tile_filename")
                or row.get("file_name")
                or row.get("filename")
                or row.get("tile")
                or row.get("image")
                or row.get("image_name")
                or ""
            ).strip()
            if not raw_fn:
                continue
            stem = Path(raw_fn).stem
            if stems_known and stem not in stems_known and raw_fn not in image_paths:
                continue
            img_p = image_paths.get(stem) or image_paths.get(raw_fn)
            fname = img_p.name if img_p is not None else raw_fn
            w, h = _image_dims(img_p, dims_cache, fname)
            origin = _infer_tile_origin(fname, w, h, split, origins)
            origins.setdefault(fname, origin)

            cls_raw = row.get("class") or row.get("label")
            if cls_raw:
                cls_name = str(cls_raw)
            else:
                cls_id = int(float(row.get("class_id") or 0))
                cls_name = class_names_map.get(cls_id, f"class_{cls_id}")

            conf_raw = row.get("confidence") or row.get("score")
            conf = float(conf_raw) if conf_raw not in (None, "") else 1.0

            ring: Points2D | None = None
            if row.get("polygon"):
                pts_list = json.loads(str(row["polygon"]))
                if len(pts_list) >= 3:
                    ring = as_points2d(np.asarray(pts_list, dtype=np.float64)[:, :2])
            elif all(row.get(k) not in (None, "") for k in ("xmin", "ymin", "xmax", "ymax")):
                ring = _rect_to_ring(
                    float(row["xmin"]),
                    float(row["ymin"]),
                    float(row["xmax"]),
                    float(row["ymax"]),
                )
            elif all(row.get(k) not in (None, "") for k in ("xc", "yc", "w", "h")):
                xc, yc, bw, bh = (
                    float(row["xc"]) * w,
                    float(row["yc"]) * h,
                    float(row["w"]) * w,
                    float(row["h"]) * h,
                )
                ring = _rect_to_ring(xc - 0.5 * bw, yc - 0.5 * bh, xc + 0.5 * bw, yc + 0.5 * bh)

            if ring is None or len(ring) < 3:
                continue

            dets.append(
                Detection2D(
                    tile_filename=fname,
                    tile_stem=stem,
                    source_image=origin.source_image,
                    tile_width=w,
                    tile_height=h,
                    class_name=cls_name,
                    ring_tile_px=ring,
                    bbox_xyxy_tile=_ring_to_xyxy(ring),
                    confidence=conf,
                )
            )
    return dets, origins, tuple(sorted({d.class_name for d in dets}))


def load_raylabel_dataset(
    dataset_dir: Path,
    *,
    gt_format: GTFormat = "auto",
) -> LoadedRayLabelDataset:
    """Load an exported RayLabel dataset across ``train``, ``val``, and ``test`` splits."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    summary_path = root / "export_summary.json"
    export_summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    yaml_names = _parse_class_names_from_yaml(root / "data.yaml")
    if not yaml_names and export_summary.get("categories"):
        yaml_names = {
            i: str(c) for i, c in enumerate(_as_list_any(export_summary.get("categories")))
        }

    known_origins, geo_objects = _load_footprints_geojson(root / "footprints.geojson")
    slice_meta_origins = _load_slice_metadata(root)
    known_origins.update(slice_meta_origins)
    splits_out: dict[str, DatasetSplitData] = {}
    all_cats: set[str] = set(yaml_names.values())

    for split in ("train", "val", "test"):
        img_map = _discover_split_images(root, split)
        coco_file = root / "annotations" / f"instances_{split}.json"
        yolo_dir_a = root / "labels" / split
        yolo_dir_b = root / split / "labels"
        yolo_dir = yolo_dir_a if yolo_dir_a.is_dir() else yolo_dir_b
        labelme_dir = root / "images" / split

        chosen_fmt = gt_format
        if chosen_fmt == "auto":
            if coco_file.is_file():
                chosen_fmt = "coco"
            elif yolo_dir.is_dir() and any(yolo_dir.glob("*.txt")):
                chosen_fmt = "yolo"
            elif labelme_dir.is_dir() and any(labelme_dir.glob("*.json")):
                chosen_fmt = "labelme"

        dets: list[Detection2D] = []
        coco_id_map, coco_cat_map, coco_origins = _load_coco_lookup(coco_file, split)
        origins = {**known_origins, **coco_origins}
        cats: tuple[str, ...] = ()
        coco_gt_ref: Path | None = coco_file if coco_file.is_file() else None

        if chosen_fmt == "coco" and coco_file.is_file():
            dets, origins, cats = _load_coco_annotations_or_preds(
                coco_file,
                is_predictions=False,
                image_paths=img_map,
                known_origins=origins,
                split=split,
                class_names_fallback=yaml_names,
                coco_id_to_filename=coco_id_map,
                coco_category_id_to_name=coco_cat_map,
            )
        elif chosen_fmt == "yolo" and yolo_dir.is_dir():
            dets, origins, cats = _load_yolo_folder(
                yolo_dir,
                is_predictions=False,
                image_paths=img_map,
                known_origins=origins,
                split=split,
                class_names_map=yaml_names,
            )
        elif chosen_fmt == "labelme" and labelme_dir.is_dir():
            dets, origins, cats = _load_labelme_folder(
                labelme_dir,
                image_paths=img_map,
                known_origins=origins,
                split=split,
            )

        # Ensure every image without annotations still gets a TileOrigin record
        dims_cache: dict[str, tuple[int, int]] = {}
        for k, p in img_map.items():
            if k == p.name and p.name not in origins:
                w, h = _image_dims(p, dims_cache, p.name)
                origins[p.name] = _infer_tile_origin(p.name, w, h, split, origins)

        if not img_map and not dets:
            continue

        all_cats.update(cats)
        splits_out[split] = DatasetSplitData(
            split=split,
            image_paths=img_map,
            tile_origins=origins,
            gt_detections=dets,
            class_names=cats or tuple(yaml_names.values()),
            coco_gt_path=coco_gt_ref,
            coco_id_to_filename=coco_id_map,
            coco_category_id_to_name=coco_cat_map,
        )

    ordered_names: list[str] = []
    seen_names: set[str] = set()
    for k in sorted(yaml_names):
        nm = yaml_names[k]
        if nm not in seen_names:
            ordered_names.append(nm)
            seen_names.add(nm)
    for extra in sorted(all_cats):
        if extra not in seen_names:
            ordered_names.append(extra)
            seen_names.add(extra)

    id_to_name = (
        dict(yaml_names) if yaml_names else {idx: nm for idx, nm in enumerate(ordered_names)}
    )
    return LoadedRayLabelDataset(
        dataset_dir=root,
        splits=splits_out,
        class_names=tuple(ordered_names) if ordered_names else ("object",),
        class_id_to_name=id_to_name,
        geojson_gt_objects=geo_objects,
        export_summary=export_summary,
    )


def _resolve_prediction_target(
    src: Path,
    split: str,
    pred_format: PredFormat,
) -> tuple[PredFormat, Path | None, bool]:
    """Resolve format, path, and whether to filter flat shared directories by split tile stems."""
    cand_coco = [
        src / f"predictions_{split}.json",
        src / f"{split}_predictions.json",
        src / f"coco_predictions_{split}.json",
        src / "annotations" / f"instances_{split}.json",
        src / split / "predictions.json",
    ]
    flat_coco = [src / "predictions.json", src / "coco_predictions.json"]
    cand_csv = [
        src / f"{split}.csv",
        src / f"{split}_predictions.csv",
        src / f"predictions_{split}.csv",
        src / split / "predictions.csv",
    ]
    flat_csv = [src / "predictions.csv", *sorted(src.glob("*.csv"))]
    cand_yolo = [
        src / "labels" / split,
        src / split / "labels",
        src / split,
    ]
    flat_yolo = [src / "labels", src]
    cand_labelme = [
        src / "images" / split,
        src / split / "images",
        src / split,
    ]
    flat_labelme = [src / "images", src]

    fmt = pred_format
    if fmt == "auto":
        if any(p.is_file() for p in cand_coco):
            fmt = "coco"
        elif any(p.is_file() for p in cand_csv):
            fmt = "csv"
        elif any(d.is_dir() and any(d.glob("*.txt")) for d in cand_yolo):
            fmt = "yolo"
        elif any(d.is_dir() and any(d.glob("*.json")) for d in cand_labelme):
            fmt = "labelme"
        elif any(p.is_file() for p in flat_coco):
            fmt = "coco"
        elif any(p.is_file() for p in flat_csv):
            fmt = "csv"
        elif any(d.is_dir() and any(d.glob("*.txt")) for d in flat_yolo):
            fmt = "yolo"
        elif any(d.is_dir() and any(d.glob("*.json")) for d in flat_labelme):
            fmt = "labelme"

    if fmt == "coco":
        cf = next((p for p in cand_coco if p.is_file()), None)
        if cf is not None:
            return "coco", cf, False
        ff = next((p for p in flat_coco if p.is_file()), None)
        return "coco", ff, True

    if fmt == "csv":
        cs = next((p for p in cand_csv if p.is_file()), None)
        if cs is not None:
            return "csv", cs, False
        fs = next((p for p in flat_csv if p.is_file()), None)
        return "csv", fs, True

    if fmt == "yolo":
        yd = next((d for d in cand_yolo if d.is_dir() and any(d.glob("*.txt"))), None)
        if yd is not None:
            return "yolo", yd, False
        fd = next((d for d in flat_yolo if d.is_dir() and any(d.glob("*.txt"))), None)
        return "yolo", fd, True

    if fmt == "labelme":
        ld = next((d for d in cand_labelme if d.is_dir() and any(d.glob("*.json"))), None)
        if ld is not None:
            return "labelme", ld, False
        fl = next((d for d in flat_labelme if d.is_dir() and any(d.glob("*.json"))), None)
        return "labelme", fl, True

    return fmt, None, False


def split_has_prediction_source(
    preds_source: Path | None,
    *,
    split: str,
    split_data: DatasetSplitData,
    pred_format: PredFormat = "auto",
) -> bool:
    """Return True when split-scoped or matching flat prediction files exist for ``split``."""
    if preds_source is None:
        return False
    src = Path(preds_source).resolve()
    if not src.exists():
        return False
    if src.is_file():
        return True
    fmt, target, is_shared = _resolve_prediction_target(src, split, pred_format)
    if target is None:
        return False
    if not is_shared:
        return True
    known = _known_tile_stems(split_data.image_paths, split_data.tile_origins)
    if fmt == "yolo" and target.is_dir():
        return any(p.stem in known for p in target.glob("*.txt"))
    if fmt == "labelme" and target.is_dir():
        return any(p.stem in known for p in target.glob("*.json"))
    # For flat shared COCO/CSV, decide once loaded (detections > 0)
    return False


def load_split_predictions(
    preds_source: Path | None,
    *,
    split: str,
    split_data: DatasetSplitData,
    class_names: tuple[str, ...],
    pred_format: PredFormat = "auto",
) -> list[Detection2D]:
    """Load predictions for ``split`` from a root directory, split directory, JSON, or CSV file."""
    if preds_source is None:
        return []
    src = Path(preds_source).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Prediction path not found for split '{split}': {src}")

    pred_yaml = _parse_class_names_from_yaml(src / "data.yaml") if src.is_dir() else {}
    class_map = pred_yaml if pred_yaml else {i: name for i, name in enumerate(class_names)}

    if src.is_file():
        suf = src.suffix.lower()
        fmt = pred_format
        if fmt == "auto":
            fmt = "csv" if suf == ".csv" else "coco"
        if fmt == "csv":
            dets, _, _ = _load_csv_predictions(
                src,
                image_paths=split_data.image_paths,
                known_origins=split_data.tile_origins,
                split=split,
                class_names_map=class_map,
            )
            return dets
        dets, _, _ = _load_coco_annotations_or_preds(
            src,
            is_predictions=True,
            image_paths=split_data.image_paths,
            known_origins=split_data.tile_origins,
            split=split,
            class_names_fallback=class_map,
            coco_id_to_filename=split_data.coco_id_to_filename,
            coco_category_id_to_name=split_data.coco_category_id_to_name,
        )
        return dets

    fmt, target, filter_shared = _resolve_prediction_target(src, split, pred_format)
    if target is None:
        return []

    if fmt == "coco":
        dets, _, _ = _load_coco_annotations_or_preds(
            target,
            is_predictions=True,
            image_paths=split_data.image_paths,
            known_origins=split_data.tile_origins,
            split=split,
            class_names_fallback=class_map,
            coco_id_to_filename=split_data.coco_id_to_filename,
            coco_category_id_to_name=split_data.coco_category_id_to_name,
            filter_to_known_tiles=filter_shared,
        )
        return dets

    if fmt == "csv":
        dets, _, _ = _load_csv_predictions(
            target,
            image_paths=split_data.image_paths,
            known_origins=split_data.tile_origins,
            split=split,
            class_names_map=class_map,
        )
        return dets

    if fmt == "yolo":
        dets, _, _ = _load_yolo_folder(
            target,
            is_predictions=True,
            image_paths=split_data.image_paths,
            known_origins=split_data.tile_origins,
            split=split,
            class_names_map=class_map,
            filter_to_known_tiles=filter_shared,
        )
        return dets

    if fmt == "labelme":
        dets, _, _ = _load_labelme_folder(
            target,
            image_paths=split_data.image_paths,
            known_origins=split_data.tile_origins,
            split=split,
            filter_to_known_tiles=filter_shared,
        )
        return dets

    return []


def load_external_gt_geojson(
    geojson_path: Path,
    project_frame: ProjectFrame,
) -> list[ExternalGT3D]:
    """Load external GeoJSON field GT Points or Polygons, converting WGS84 to UTM when needed."""
    p = Path(geojson_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"External GT GeoJSON not found: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    out: list[ExternalGT3D] = []
    for idx, feat in enumerate(payload.get("features", [])):
        props: dict[str, Any] = feat.get("properties", {})
        geom = feat.get("geometry", {})
        gtype = str(geom.get("type", ""))
        coords = geom.get("coordinates", [])
        cls_name = str(props.get("class") or props.get("label") or "object")
        obj_id = str(props.get("object_id") or props.get("cluster_id") or f"ext_gt_{idx}")
        split = str(props.get("split", ""))

        if gtype == "Point" and len(coords) >= 2:
            raw_x, raw_y = float(coords[0]), float(coords[1])
            raw_z = float(coords[2]) if len(coords) >= 3 else 0.0
            ux, uy = (
                project_frame.wgs84_to_utm(raw_x, raw_y)
                if (abs(raw_x) <= 180.0 and abs(raw_y) <= 90.0)
                else (raw_x, raw_y)
            )
            out.append(
                ExternalGT3D(
                    object_id=obj_id,
                    class_name=cls_name,
                    centroid_utm=(ux, uy, raw_z),
                    radius_m=float(props.get("radius_m", 1.5)),
                    split=split,
                )
            )
        elif gtype == "Polygon" and coords:
            pts_raw = np.asarray(coords[0], dtype=np.float64)
            if len(pts_raw) >= 4:
                pts_raw = pts_raw[:-1]
            pts_xy: list[list[float]] = []
            for pt in pts_raw:
                px, py = float(pt[0]), float(pt[1])
                if abs(px) <= 180.0 and abs(py) <= 90.0:
                    px, py = project_frame.wgs84_to_utm(px, py)
                pts_xy.append([px, py])
            poly_utm = as_points2d(np.array(pts_xy, dtype=np.float64))
            cx = float(np.mean(poly_utm[:, 0]))
            cy = float(np.mean(poly_utm[:, 1]))
            rad = float(np.max(np.linalg.norm(poly_utm - np.array([[cx, cy]]), axis=1)))
            out.append(
                ExternalGT3D(
                    object_id=obj_id,
                    class_name=cls_name,
                    centroid_utm=(cx, cy, 0.0),
                    radius_m=max(rad, 0.5),
                    footprint_utm=poly_utm,
                    split=split,
                )
            )
    return out
