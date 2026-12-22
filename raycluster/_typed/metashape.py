# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Agisoft Metashape XML camera export parser and synthetic XML writer."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyproj

from raycluster._typed.odm import LoadedReconstruction, ProjectFrame
from raycluster.camera import (
    FisheyeIntrinsics,
    Intrinsics,
    OpenCVIntrinsics,
    View,
)
from raycluster.types import Float64Array, Mat3

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})


def _parse_float_child(parent: ET.Element, tag: str, default: float = 0.0) -> float:
    el = parent.find(tag)
    if el is None or el.text is None or not el.text.strip():
        return default
    return float(el.text.strip())


def _orthonormalize_rotation(mat: Float64Array) -> Mat3:
    u, _, vt = np.linalg.svd(np.asarray(mat, dtype=np.float64))
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return np.ascontiguousarray(rot, dtype=np.float64)


def _extract_epsg(crs: pyproj.CRS, wkt: str) -> int | None:
    """Extract EPSG code robustly from Metashape WKT1 (including WGS84 ensemble WKT)."""
    epsg = crs.to_epsg()
    if epsg is not None:
        return int(epsg)
    epsg_low = crs.to_epsg(min_confidence=20)
    if epsg_low is not None:
        return int(epsg_low)
    m_auth = re.search(r'AUTHORITY\["EPSG","(\d+)"\]\s*\]\s*$', wkt.strip())
    if m_auth:
        return int(m_auth.group(1))
    label = f"{crs.name} {wkt}"
    m_utm = re.search(r"UTM\s+(?:zone\s+)?(\d+)\s*([NS])", label, re.IGNORECASE)
    if m_utm:
        zone = int(m_utm.group(1))
        hemi = m_utm.group(2).upper()
        upper = label.upper()
        if ("ETRS89" in upper or "ETRF" in upper) and hemi == "N" and 28 <= zone <= 38:
            return 25800 + zone
        if "NAD83" in upper and hemi == "N" and 1 <= zone <= 23:
            return 26900 + zone
        return (32600 if hemi == "N" else 32700) + zone
    return None


def _parse_component_transform(
    transform_el: ET.Element | None,
) -> tuple[Mat3, Float64Array, float, Float64Array] | None:
    """Parse Metashape ``<transform>`` (rotation, translation, scale) into similarity transform."""
    if transform_el is None:
        return None
    rot_el = transform_el.find("rotation")
    trans_el = transform_el.find("translation")
    scl_el = transform_el.find("scale")
    if rot_el is None or trans_el is None or scl_el is None:
        return None
    if not (rot_el.text and trans_el.text and scl_el.text):
        return None
    rot_raw = np.array([float(x) for x in rot_el.text.split()], dtype=np.float64).reshape(3, 3)
    r_comp = _orthonormalize_rotation(rot_raw)
    t_comp = np.array([float(x) for x in trans_el.text.split()], dtype=np.float64).reshape(3)
    scale = float(scl_el.text.strip())
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = r_comp * scale
    t_mat[:3, 3] = t_comp
    return r_comp, t_comp, scale, t_mat


def _parse_sensors(chunk: ET.Element) -> dict[str, Intrinsics]:
    sensors: dict[str, Intrinsics] = {}
    sensors_el = chunk.find("sensors")
    if sensors_el is None:
        return sensors

    for s_el in sensors_el.findall("sensor"):
        s_id = s_el.get("id")
        if s_id is None:
            continue
        sensor_type = (s_el.get("type") or "frame").strip().lower()

        calibs = s_el.findall("calibration")
        calib_el: ET.Element | None = None
        for c in calibs:
            if (c.get("class") or "").strip().lower() == "adjusted":
                calib_el = c
                break
        if calib_el is None:
            for c in calibs:
                if (c.get("class") or "").strip().lower() == "initial":
                    calib_el = c
                    break
        if calib_el is None and calibs:
            calib_el = calibs[0]
        if calib_el is None:
            logger.warning("Metashape sensor id=%s has no <calibration>; skipping.", s_id)
            continue

        calib_type = (calib_el.get("type") or sensor_type).strip().lower()
        res_el = calib_el.find("resolution")
        if res_el is None:
            res_el = s_el.find("resolution")
        if res_el is None:
            logger.warning("Metashape sensor id=%s has no <resolution>; skipping.", s_id)
            continue
        width = round(float(res_el.get("width", "0")))
        height = round(float(res_el.get("height", "0")))
        if width <= 0 or height <= 0:
            logger.warning("Metashape sensor id=%s has invalid resolution; skipping.", s_id)
            continue

        f_el = calib_el.find("f")
        if f_el is None or f_el.text is None or not f_el.text.strip():
            logger.warning("Metashape sensor id=%s missing focal length <f>; skipping.", s_id)
            continue
        f_val = float(f_el.text.strip())
        b1 = _parse_float_child(calib_el, "b1", 0.0)
        b2 = _parse_float_child(calib_el, "b2", 0.0)
        cx_ms = _parse_float_child(calib_el, "cx", 0.0)
        cy_ms = _parse_float_child(calib_el, "cy", 0.0)
        k1 = _parse_float_child(calib_el, "k1", 0.0)
        k2 = _parse_float_child(calib_el, "k2", 0.0)
        k3 = _parse_float_child(calib_el, "k3", 0.0)
        k4 = _parse_float_child(calib_el, "k4", 0.0)
        p1_ms = _parse_float_child(calib_el, "p1", 0.0)
        p2_ms = _parse_float_child(calib_el, "p2", 0.0)

        fx = f_val + b1
        fy = f_val
        cx_abs = float(width) * 0.5 + cx_ms
        cy_abs = float(height) * 0.5 + cy_ms

        if sensor_type == "fisheye" or calib_type == "fisheye":
            if max(abs(k3), abs(k4), abs(p1_ms), abs(p2_ms), abs(b2)) > 1e-12:
                logger.warning(
                    "Metashape fisheye sensor id=%s specifies higher-order terms "
                    "(k3/k4/p1/p2/b2) not modeled by FisheyeIntrinsics; ignoring them.",
                    s_id,
                )
            sensors[s_id] = FisheyeIntrinsics(
                fx=fx,
                fy=fy,
                cx=cx_abs,
                cy=cy_abs,
                k1=k1,
                k2=k2,
                width=width,
                height=height,
            )
        else:
            # Per Agisoft Metashape Appendix C, Metashape swaps tangential p1/p2 relative to OpenCV.
            sensors[s_id] = OpenCVIntrinsics(
                fx=fx,
                fy=fy,
                cx=cx_abs,
                cy=cy_abs,
                k1=k1,
                k2=k2,
                p1=p2_ms,
                p2=p1_ms,
                width=width,
                height=height,
                k3=k3,
                k4=k4,
                b2=b2,
            )
    return sensors


def _build_image_stem_map(images_dir: Path | None) -> dict[str, str]:
    """Map lower-cased image stems to unambiguous disk filenames in ``images_dir``."""
    if images_dir is None or not images_dir.is_dir():
        return {}
    by_stem: dict[str, list[str]] = {}
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS:
            by_stem.setdefault(p.stem.lower(), []).append(p.name)
    return {stem: names[0] for stem, names in by_stem.items() if len(names) == 1}


def _resolve_target_crs(
    chunk: ET.Element,
    *,
    ortho_path: Path | None,
    crs_override: str | None,
    read_raster_crs_fn: Callable[[Path], tuple[str, int | None]] | None,
) -> tuple[pyproj.CRS | None, int | None, str]:
    """Resolve target projected CRS from explicit override, XML <reference>, or ortho GeoTIFF."""
    if crs_override is not None and crs_override.strip():
        crs = pyproj.CRS.from_user_input(crs_override.strip())
        wkt = crs.to_wkt()
        return crs, _extract_epsg(crs, wkt), wkt

    ref_text = (chunk.findtext("reference") or "").strip()
    xml_crs: pyproj.CRS | None = None
    xml_wkt = ""
    if ref_text and not ref_text.upper().startswith("LOCAL_CS"):
        try:
            xml_crs = pyproj.CRS.from_wkt(ref_text)
            xml_wkt = ref_text
        except Exception as exc:
            logger.warning("Failed parsing Metashape <reference> WKT: %s", exc)

    ortho_crs: pyproj.CRS | None = None
    ortho_wkt = ""
    ortho_epsg: int | None = None
    if ortho_path is not None and ortho_path.is_file() and read_raster_crs_fn is not None:
        try:
            raw_wkt, raw_epsg = read_raster_crs_fn(ortho_path)
            if raw_wkt:
                cand = pyproj.CRS.from_wkt(raw_wkt)
                if cand.is_projected:
                    ortho_crs = cand
                    ortho_wkt = raw_wkt
                    ortho_epsg = raw_epsg
            elif raw_epsg is not None:
                cand = pyproj.CRS.from_epsg(raw_epsg)
                if cand.is_projected:
                    ortho_crs = cand
                    ortho_wkt = cand.to_wkt()
                    ortho_epsg = raw_epsg
        except Exception as exc:
            logger.warning("Failed reading CRS from orthophoto %s: %s", ortho_path, exc)

    if xml_crs is not None:
        if xml_crs.is_geographic and ortho_crs is not None:
            logger.info(
                "Metashape <reference> is geographic (%s); using projected orthophoto CRS (%s).",
                xml_crs.name,
                ortho_crs.name,
            )
            epsg_val = ortho_epsg if ortho_epsg is not None else _extract_epsg(ortho_crs, ortho_wkt)
            return ortho_crs, epsg_val, ortho_wkt
        return xml_crs, _extract_epsg(xml_crs, xml_wkt), xml_wkt

    if ortho_crs is not None:
        epsg_val = ortho_epsg if ortho_epsg is not None else _extract_epsg(ortho_crs, ortho_wkt)
        return ortho_crs, epsg_val, ortho_wkt

    return None, None, ""


def load_metashape_reconstruction(
    xml_path: Path,
    *,
    ortho_path: Path | None = None,
    images_dir: Path | None = None,
    crs_override: str | None = None,
    mesh_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    read_raster_crs_fn: Callable[[Path], tuple[str, int | None]] | None = None,
) -> LoadedReconstruction:
    """Load an Agisoft Metashape XML camera export into a ``LoadedReconstruction``."""
    p = Path(xml_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Metashape XML file not found: {p}")

    tree = ET.parse(p)
    root = tree.getroot()
    chunks = root.findall("chunk")
    if not chunks:
        raise ValueError(f"No <chunk> element found in Metashape XML: {p}")

    chunk: ET.Element | None = None
    for ch in chunks:
        if (ch.get("enabled") or "true").strip().lower() == "true":
            chunk = ch
            break
    if chunk is None:
        chunk = chunks[0]

    sensors = _parse_sensors(chunk)

    # Parse component transforms (falling back to chunk-level <transform>)
    comp_transforms: dict[str, tuple[Mat3, Float64Array, float, Float64Array]] = {}
    active_comp_id: str | None = None
    components_el = chunk.find("components")
    if components_el is not None:
        active_comp_id = components_el.get("active_id")
        for comp_el in components_el.findall("component"):
            cid = comp_el.get("id")
            parsed_t = _parse_component_transform(comp_el.find("transform"))
            if cid is not None and parsed_t is not None:
                comp_transforms[cid] = parsed_t

    chunk_transform = _parse_component_transform(chunk.find("transform"))

    # Gather aligned enabled cameras (supporting nested <group> elements)
    cameras_root = chunk.find("cameras")
    aligned_cams: list[ET.Element] = []
    if cameras_root is not None:
        for cam_el in cameras_root.findall(".//camera"):
            if (cam_el.get("enabled") or "true").strip().lower() == "false":
                continue
            tf_el = cam_el.find("transform")
            if tf_el is None or not tf_el.text or not tf_el.text.strip():
                continue
            aligned_cams.append(cam_el)

    # Select active or largest component when multiple components exist
    comp_counts: dict[str, int] = {}
    for cam_el in aligned_cams:
        cid = cam_el.get("component_id")
        if cid is not None:
            comp_counts[cid] = comp_counts.get(cid, 0) + 1

    selected_comp_id: str | None = None
    if len(comp_counts) > 1:
        if active_comp_id is not None and comp_counts.get(active_comp_id, 0) > 0:
            selected_comp_id = active_comp_id
        else:
            selected_comp_id = max(sorted(comp_counts), key=lambda k: comp_counts[k])
        logger.info(
            "Metashape XML has %d aligned components; selecting component_id=%s (%d cameras).",
            len(comp_counts),
            selected_comp_id,
            comp_counts[selected_comp_id],
        )
    elif len(comp_counts) == 1:
        selected_comp_id = next(iter(comp_counts))

    selected_cams = [
        cam_el
        for cam_el in aligned_cams
        if selected_comp_id is None
        or cam_el.get("component_id") is None
        or cam_el.get("component_id") == selected_comp_id
    ]

    comp_tf: tuple[Mat3, Float64Array, float, Float64Array] | None = None
    if selected_comp_id is not None:
        comp_tf = comp_transforms.get(selected_comp_id)
    if comp_tf is None and comp_transforms:
        if active_comp_id is not None and active_comp_id in comp_transforms:
            comp_tf = comp_transforms[active_comp_id]
        else:
            comp_tf = next(iter(comp_transforms.values()))
    if comp_tf is None:
        comp_tf = chunk_transform

    target_crs, epsg, crs_wkt = _resolve_target_crs(
        chunk,
        ortho_path=ortho_path,
        crs_override=crs_override,
        read_raster_crs_fn=read_raster_crs_fn,
    )
    use_projected = target_crs is not None and comp_tf is not None
    if target_crs is not None and comp_tf is None:
        logger.warning(
            "Metashape CRS '%s' resolved, but no component/chunk <transform> was found; "
            "falling back to local chunk camera poses.",
            target_crs.name,
        )

    mesh_offset = np.asarray(mesh_offset_xyz, dtype=np.float64)
    stem_to_filename = _build_image_stem_map(images_dir)

    cam_records: list[tuple[str, int, Intrinsics, Float64Array]] = []
    non_unit_orientation = 0
    for idx, cam_el in enumerate(selected_cams, start=1):
        sensor_id = cam_el.get("sensor_id")
        if sensor_id is None or sensor_id not in sensors:
            continue
        label = (cam_el.get("label") or "").strip()
        if not label:
            continue
        tf_el = cam_el.find("transform")
        if tf_el is None or not tf_el.text:
            continue
        t_c2k = np.array([float(x) for x in tf_el.text.split()], dtype=np.float64).reshape(4, 4)

        orient_el = cam_el.find("orientation")
        if orient_el is not None and orient_el.text and orient_el.text.strip():
            try:
                if int(orient_el.text.strip()) != 1:
                    non_unit_orientation += 1
            except ValueError:
                pass

        label_path = Path(label)
        view_name = label
        if not label_path.suffix:
            matched = stem_to_filename.get(label.lower())
            if matched is not None:
                view_name = matched
        elif label_path.name.lower() != label.lower() and images_dir is not None:
            matched = stem_to_filename.get(label_path.stem.lower())
            if matched is not None:
                view_name = matched

        cam_records.append((view_name, idx, sensors[sensor_id], t_c2k))

    if non_unit_orientation > 0:
        logger.warning(
            "Metashape XML reports EXIF orientation != 1 on %d aligned camera(s); "
            "raycasting assumes unrotated sensor pixel layout.",
            non_unit_orientation,
        )

    views: dict[str, View] = {}
    if cam_records:
        if use_projected and target_crs is not None and comp_tf is not None:
            r_comp, _, _, t_comp = comp_tf
            transformer = pyproj.Transformer.from_crs("EPSG:4978", target_crs, always_xy=True)

            n_cams = len(cam_records)
            ecef_batch = np.empty((n_cams * 7, 3), dtype=np.float64)
            for i, (_, _, _, t_c2k) in enumerate(cam_records):
                c_ecef = (t_comp @ np.array([*t_c2k[:3, 3], 1.0], dtype=np.float64))[:3]
                r_c2e = r_comp @ t_c2k[:3, :3]
                base = i * 7
                ecef_batch[base] = c_ecef
                for ax in range(3):
                    ecef_batch[base + 1 + 2 * ax] = c_ecef + r_c2e[:, ax]
                    ecef_batch[base + 2 + 2 * ax] = c_ecef - r_c2e[:, ax]

            tx, ty, tz = transformer.transform(ecef_batch[:, 0], ecef_batch[:, 1], ecef_batch[:, 2])
            proj_batch = np.column_stack([tx, ty, tz]).astype(np.float64)

            for i, (view_name, img_id, intr, _) in enumerate(cam_records):
                base = i * 7
                c_proj = proj_batch[base]
                jac = np.column_stack(
                    [
                        0.5 * (proj_batch[base + 1 + 2 * ax] - proj_batch[base + 2 + 2 * ax])
                        for ax in range(3)
                    ]
                )
                r_c2w = _orthonormalize_rotation(jac)
                r_w2c = np.ascontiguousarray(r_c2w.T, dtype=np.float64)
                c_scene = c_proj - mesh_offset
                t_w2c = np.ascontiguousarray(-(r_w2c @ c_scene), dtype=np.float64)
                views[view_name] = View(
                    name=view_name, R=r_w2c, t=t_w2c, intrinsics=intr, image_id=img_id
                )
        else:
            for view_name, img_id, intr, t_c2k in cam_records:
                r_c2w = _orthonormalize_rotation(t_c2k[:3, :3])
                r_w2c = np.ascontiguousarray(r_c2w.T, dtype=np.float64)
                c_scene = t_c2k[:3, 3] - mesh_offset
                t_w2c = np.ascontiguousarray(-(r_w2c @ c_scene), dtype=np.float64)
                views[view_name] = View(
                    name=view_name, R=r_w2c, t=t_w2c, intrinsics=intr, image_id=img_id
                )

    proj4 = ""
    if target_crs is not None:
        try:
            proj4 = target_crs.to_proj4()
        except Exception:
            proj4 = ""

    project_frame = ProjectFrame(
        epsg=epsg,
        crs_wkt=crs_wkt,
        proj4=proj4,
        offset_xyz=(float(mesh_offset[0]), float(mesh_offset[1]), float(mesh_offset[2])),
    )
    return LoadedReconstruction(
        views=views,
        points3d=np.zeros((0, 3), dtype=np.float64),
        point_ids=np.zeros(0, dtype=np.int64),
        project_frame=project_frame,
    )


def save_synthetic_metashape_xml(
    output_path: Path,
    views: Sequence[View],
    *,
    epsg: int | None = None,
    mesh_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    calibration_class: str = "adjusted",
) -> Path:
    """Write a minimal Agisoft Metashape v2.0.0 XML camera export for tests."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    offset = np.asarray(mesh_offset_xyz, dtype=np.float64)

    doc = ET.Element("document", {"version": "2.0.0"})
    chunk = ET.SubElement(doc, "chunk", {"label": "Synthetic", "enabled": "true"})
    sensors_el = ET.SubElement(chunk, "sensors")

    sensor_map: dict[tuple[Any, ...], str] = {}
    view_sensor_ids: list[str] = []
    for view in views:
        intr = view.intrinsics
        w, h = int(intr.width), int(intr.height)
        if isinstance(intr, FisheyeIntrinsics):
            key: tuple[Any, ...] = (
                "fisheye",
                w,
                h,
                round(intr.fx, 9),
                round(intr.fy, 9),
                round(intr.cx, 9),
                round(intr.cy, 9),
                round(intr.k1, 12),
                round(intr.k2, 12),
            )
        elif isinstance(intr, OpenCVIntrinsics):
            key = (
                "frame",
                w,
                h,
                round(intr.fx, 9),
                round(intr.fy, 9),
                round(intr.cx, 9),
                round(intr.cy, 9),
                round(intr.k1, 12),
                round(intr.k2, 12),
                round(intr.k3, 12),
                round(intr.k4, 12),
                round(intr.p1, 12),
                round(intr.p2, 12),
                round(intr.b2, 12),
            )
        else:
            fx_v = float(getattr(intr, "fx", float(max(w, h))))
            fy_v = float(getattr(intr, "fy", fx_v))
            cx_v = float(getattr(intr, "cx", float(w) * 0.5))
            cy_v = float(getattr(intr, "cy", float(h) * 0.5))
            key = ("frame", w, h, round(fx_v, 9), round(fy_v, 9), round(cx_v, 9), round(cy_v, 9))

        if key not in sensor_map:
            sid = str(len(sensor_map))
            sensor_map[key] = sid
            stype = str(key[0])
            s_el = ET.SubElement(sensors_el, "sensor", {"id": sid, "type": stype})
            ET.SubElement(s_el, "resolution", {"width": str(w), "height": str(h)})
            cal_el = ET.SubElement(s_el, "calibration", {"type": stype, "class": calibration_class})
            ET.SubElement(cal_el, "resolution", {"width": str(w), "height": str(h)})
            fx_v = float(key[3])
            fy_v = float(key[4])
            cx_v = float(key[5]) - float(w) * 0.5
            cy_v = float(key[6]) - float(h) * 0.5
            ET.SubElement(cal_el, "f").text = f"{fy_v:.12g}"
            if abs(fx_v - fy_v) > 1e-12:
                ET.SubElement(cal_el, "b1").text = f"{fx_v - fy_v:.12g}"
            ET.SubElement(cal_el, "cx").text = f"{cx_v:.12g}"
            ET.SubElement(cal_el, "cy").text = f"{cy_v:.12g}"
            if isinstance(intr, FisheyeIntrinsics):
                ET.SubElement(cal_el, "k1").text = f"{intr.k1:.12g}"
                ET.SubElement(cal_el, "k2").text = f"{intr.k2:.12g}"
            elif isinstance(intr, OpenCVIntrinsics):
                if abs(intr.b2) > 1e-15:
                    ET.SubElement(cal_el, "b2").text = f"{intr.b2:.12g}"
                ET.SubElement(cal_el, "k1").text = f"{intr.k1:.12g}"
                ET.SubElement(cal_el, "k2").text = f"{intr.k2:.12g}"
                ET.SubElement(cal_el, "k3").text = f"{intr.k3:.12g}"
                if abs(intr.k4) > 1e-15:
                    ET.SubElement(cal_el, "k4").text = f"{intr.k4:.12g}"
                ET.SubElement(cal_el, "p1").text = f"{intr.p2:.12g}"
                ET.SubElement(cal_el, "p2").text = f"{intr.p1:.12g}"
        view_sensor_ids.append(sensor_map[key])

    components_el = ET.SubElement(chunk, "components", {"next_id": "1", "active_id": "0"})
    comp_el = ET.SubElement(components_el, "component", {"id": "0", "label": "Component 1"})

    r_comp: Mat3 = np.eye(3, dtype=np.float64)
    t_comp = np.zeros(3, dtype=np.float64)
    scale = 1.0
    to_ecef: pyproj.Transformer | None = None
    if epsg is not None and views:
        target_crs = pyproj.CRS.from_epsg(epsg)
        to_ecef = pyproj.Transformer.from_crs(target_crs, "EPSG:4978", always_xy=True)
        origin_world = views[0].center + offset
        e0 = np.array(to_ecef.transform(*origin_world), dtype=np.float64)
        jac = np.column_stack(
            [
                0.5
                * (
                    np.array(
                        to_ecef.transform(
                            origin_world[0] + (1.0 if ax == 0 else 0.0),
                            origin_world[1] + (1.0 if ax == 1 else 0.0),
                            origin_world[2] + (1.0 if ax == 2 else 0.0),
                        ),
                        dtype=np.float64,
                    )
                    - np.array(
                        to_ecef.transform(
                            origin_world[0] - (1.0 if ax == 0 else 0.0),
                            origin_world[1] - (1.0 if ax == 1 else 0.0),
                            origin_world[2] - (1.0 if ax == 2 else 0.0),
                        ),
                        dtype=np.float64,
                    )
                )
                for ax in range(3)
            ]
        )
        r_comp = _orthonormalize_rotation(jac)
        t_comp = e0
        tf_comp = ET.SubElement(comp_el, "transform")
        ET.SubElement(tf_comp, "rotation").text = " ".join(f"{v:.15g}" for v in r_comp.ravel())
        ET.SubElement(tf_comp, "translation").text = " ".join(f"{v:.15g}" for v in t_comp)
        ET.SubElement(tf_comp, "scale").text = f"{scale:.15g}"
        ET.SubElement(chunk, "reference").text = target_crs.to_wkt("WKT1_GDAL")
    elif epsg is not None:
        ET.SubElement(chunk, "reference").text = pyproj.CRS.from_epsg(epsg).to_wkt("WKT1_GDAL")

    cameras_el = ET.SubElement(chunk, "cameras")
    for idx, (view, sid) in enumerate(zip(views, view_sensor_ids, strict=True)):
        r_c2w = view.R.T
        c_world = view.center + offset
        if to_ecef is not None:
            c_chunk = r_comp.T @ (np.array(to_ecef.transform(*c_world), dtype=np.float64) - t_comp)
            r_c2k = r_comp.T @ _orthonormalize_rotation(
                np.column_stack(
                    [
                        0.5
                        * (
                            np.array(to_ecef.transform(*(c_world + r_c2w[:, ax])), dtype=np.float64)
                            - np.array(
                                to_ecef.transform(*(c_world - r_c2w[:, ax])), dtype=np.float64
                            )
                        )
                        for ax in range(3)
                    ]
                )
            )
        else:
            c_chunk = c_world
            r_c2k = r_c2w
        t_c2k = np.eye(4, dtype=np.float64)
        t_c2k[:3, :3] = r_c2k
        t_c2k[:3, 3] = c_chunk
        cam_el = ET.SubElement(
            cameras_el,
            "camera",
            {"id": str(idx), "sensor_id": sid, "component_id": "0", "label": view.name},
        )
        ET.SubElement(cam_el, "transform").text = " ".join(f"{v:.15g}" for v in t_c2k.ravel())
        ET.SubElement(cam_el, "orientation").text = "1"

    ET.indent(tree := ET.ElementTree(doc), space="  ")
    tree.write(out, encoding="UTF-8", xml_declaration=True)
    return out


__all__ = [
    "load_metashape_reconstruction",
    "save_synthetic_metashape_xml",
]
