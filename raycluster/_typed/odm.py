# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""OpenDroneMap (ODM) and OpenSfM typed adapters: reconstruction I/O, ProjectFrame, and path resolution."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyproj

from raycluster._typed.raster import read_raster_crs
from raycluster.camera import (
    FisheyeIntrinsics,
    Intrinsics,
    OpenCVIntrinsics,
    PinholeIntrinsics,
    SimpleRadialIntrinsics,
    View,
    rodrigues_to_rotmat,
    rotmat_to_rodrigues,
)
from raycluster.types import (
    Int64Array,
    Points2D,
    Points3D,
    as_points2d,
    as_points3d,
)

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=16)
def _cached_transformer(src_crs: str, dst_crs: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)


@dataclass(frozen=True, slots=True)
class ProjectFrame:
    """Canonical geospatial coordinate reference frame for an OpenDroneMap project."""

    epsg: int | None = None
    crs_wkt: str = ""
    proj4: str = ""
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_utm_xy(self, pts_xy: Points2D) -> Points2D:
        pts = as_points2d(pts_xy)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        offset = np.array([self.offset_xyz[0], self.offset_xyz[1]], dtype=np.float64)
        return as_points2d(pts + offset)

    def to_utm_xyz(self, pts_xyz: Points3D) -> Points3D:
        pts = as_points3d(pts_xyz)
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        offset = np.array(self.offset_xyz, dtype=np.float64)
        return as_points3d(pts + offset)

    def to_utm_vec3(self, pt: tuple[float, float, float] | Any) -> tuple[float, float, float]:
        arr = np.asarray(pt, dtype=np.float64)
        return (
            float(arr[0] + self.offset_xyz[0]),
            float(arr[1] + self.offset_xyz[1]),
            float(arr[2] + self.offset_xyz[2]),
        )

    def utm_to_wgs84(self, x: float, y: float) -> tuple[float, float]:
        """Convert UTM easting/northing into WGS84 ``(lon, lat)`` using ``epsg`` (or passthrough)."""
        if self.epsg is None:
            return x, y
        lon, lat = _cached_transformer(f"EPSG:{self.epsg}", "EPSG:4326").transform(x, y)
        return float(lon), float(lat)

    def wgs84_to_utm(self, lon: float, lat: float) -> tuple[float, float]:
        """Convert WGS84 ``(lon, lat)`` into project UTM ``(x, y)`` meters."""
        if self.epsg is None:
            return lon, lat
        x, y = _cached_transformer("EPSG:4326", f"EPSG:{self.epsg}").transform(lon, lat)
        return float(x), float(y)


@dataclass(frozen=True, slots=True)
class ODMProjectPaths:
    """Resolved standard OpenDroneMap filesystem artifact paths."""

    odm_dir: Path
    images_dir: Path
    mesh_path: Path
    reconstruction_path: Path
    ortho_path: Path | None = None
    coords_path: Path | None = None
    proj_path: Path | None = None


def resolve_odm_paths(
    odm_dir: Path,
    *,
    images_dir: Path | None = None,
    mesh_path: Path | None = None,
    reconstruction_path: Path | None = None,
    ortho_path: Path | None = None,
) -> ODMProjectPaths:
    """Resolve standard ODM subdirectories and files from ``odm_dir`` with explicit overrides."""
    base = Path(odm_dir).resolve()
    res_images = Path(images_dir).resolve() if images_dir is not None else base / "images"

    if mesh_path is not None:
        res_mesh = Path(mesh_path).resolve()
    elif (base / "odm_meshing" / "odm_mesh.ply").is_file():
        res_mesh = base / "odm_meshing" / "odm_mesh.ply"
    elif (base / "odm_meshing" / "odm_25dmesh.ply").is_file():
        logger.warning(
            "Full 3D mesh odm_mesh.ply not found; falling back to 2.5D mesh %s",
            base / "odm_meshing" / "odm_25dmesh.ply",
        )
        res_mesh = base / "odm_meshing" / "odm_25dmesh.ply"
    elif (base / "mesh.ply").is_file():
        res_mesh = base / "mesh.ply"
    else:
        mesh_cands = (
            sorted(
                p for p in base.iterdir() if p.is_file() and p.suffix.lower() in {".obj", ".ply"}
            )
            if base.is_dir()
            else []
        )
        if len(mesh_cands) == 1:
            res_mesh = mesh_cands[0]
        elif len(mesh_cands) > 1:
            names = ", ".join(p.name for p in mesh_cands)
            raise ValueError(
                f"Multiple mesh files found in {base}: {names}. "
                "Specify one explicitly with --mesh-path."
            )
        else:
            res_mesh = base / "odm_meshing" / "odm_mesh.ply"

    if reconstruction_path is not None:
        res_rec = Path(reconstruction_path).resolve()
    elif (base / "opensfm" / "reconstruction.json").is_file():
        res_rec = base / "opensfm" / "reconstruction.json"
    elif (base / "reconstruction.json").is_file():
        res_rec = base / "reconstruction.json"
    elif (base / "sparse" / "0" / "reconstruction.json").is_file():
        res_rec = base / "sparse" / "0" / "reconstruction.json"
    elif (base / "0" / "reconstruction.json").is_file():
        res_rec = base / "0" / "reconstruction.json"
    else:
        xml_cands = (
            sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() == ".xml")
            if base.is_dir()
            else []
        )
        if len(xml_cands) == 1:
            res_rec = xml_cands[0]
        elif len(xml_cands) > 1:
            names = ", ".join(p.name for p in xml_cands)
            raise ValueError(
                f"Multiple Metashape XML files found in {base}: {names}. "
                "Specify one explicitly with --reconstruction-path."
            )
        else:
            res_rec = base / "opensfm" / "reconstruction.json"

    if ortho_path is not None:
        res_ortho: Path | None = Path(ortho_path).resolve()
    elif (base / "odm_orthophoto" / "odm_orthophoto.tif").is_file():
        res_ortho = base / "odm_orthophoto" / "odm_orthophoto.tif"
    elif (base / "ortho.tif").is_file():
        res_ortho = base / "ortho.tif"
    else:
        tif_cands = (
            sorted(
                p
                for p in base.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".tif", ".tiff"}
                and not any(tok in p.stem.lower() for tok in ("dsm", "dem", "dtm"))
            )
            if base.is_dir()
            else []
        )
        if len(tif_cands) == 1:
            res_ortho = tif_cands[0]
        else:
            if len(tif_cands) > 1:
                logger.warning(
                    "Multiple GeoTIFF candidates found in %s (%s); specify one explicitly with --ortho-path.",
                    base,
                    ", ".join(p.name for p in tif_cands),
                )
            res_ortho = None

    res_coords: Path | None = None
    for cand in (
        base / "odm_georeferencing" / "coords.txt",
        base / "odm_georeferencing" / "odm_georeferencing_model_geo.txt",
        base / "coords.txt",
    ):
        if cand.is_file():
            res_coords = cand
            break

    res_proj: Path | None = None
    for cand in (base / "odm_georeferencing" / "proj.txt", base / "proj.txt"):
        if cand.is_file():
            res_proj = cand
            break

    return ODMProjectPaths(
        odm_dir=base,
        images_dir=res_images,
        mesh_path=res_mesh,
        reconstruction_path=res_rec,
        ortho_path=res_ortho,
        coords_path=res_coords,
        proj_path=res_proj,
    )


def load_project_frame(path: Path, ortho_path: Path | None = None) -> ProjectFrame:
    """Parse ``coords.txt``, ``proj.txt``, ``georef.json``, or orthophoto CRS into ``ProjectFrame``."""
    p = Path(path).resolve()
    candidate_roots = (
        [p.parent, p.parent.parent, p.parent.parent.parent]
        if p.is_file()
        else [p, p.parent, p.parent.parent]
    )

    epsg: int | None = None
    offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    coords_offset_found = False
    proj4 = ""
    crs_wkt = ""

    coords_file: Path | None = (
        p if (p.is_file() and p.suffix.lower() == ".txt" and p.name.lower() != "proj.txt") else None
    )
    if coords_file is None:
        for r in candidate_roots:
            for rel in (
                Path("odm_georeferencing/coords.txt"),
                Path("odm_georeferencing/odm_georeferencing_model_geo.txt"),
                Path("coords.txt"),
            ):
                if (r / rel).is_file():
                    coords_file = r / rel
                    break
            if coords_file is not None:
                break

    if coords_file is not None:
        try:
            lines = [
                ln.strip()
                for ln in coords_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if lines:
                line1 = lines[0]
                m = re.search(r"UTM\s+(?:zone\s+)?(\d+)\s*([NS])", line1, re.IGNORECASE)
                if m:
                    zone = int(m.group(1))
                    hemi = m.group(2).upper()
                    upper1 = line1.upper()
                    if (
                        ("ETRS89" in upper1 or "ETRF" in upper1)
                        and hemi == "N"
                        and 28 <= zone <= 38
                    ):
                        epsg = 25800 + zone
                    elif "NAD83" in upper1 and hemi == "N" and 1 <= zone <= 23:
                        epsg = 26900 + zone
                    else:
                        epsg = (32600 if hemi == "N" else 32700) + zone
                elif line1.upper().startswith("EPSG:"):
                    with contextlib.suppress(ValueError):
                        epsg = int(line1.split(":")[1].strip())
                elif line1.startswith("+proj"):
                    proj4 = line1
                    with contextlib.suppress(Exception):
                        epsg = pyproj.CRS.from_string(line1).to_epsg()
            if len(lines) >= 2:
                parts = lines[1].split()
                if len(parts) >= 2:
                    offset_xyz = (
                        float(parts[0]),
                        float(parts[1]),
                        float(parts[2]) if len(parts) >= 3 else 0.0,
                    )
                    coords_offset_found = True
        except Exception as exc:
            logger.warning("Failed parsing coords file %s: %s", coords_file, exc)

    for r in candidate_roots:
        for rel in (Path("odm_georeferencing/proj.txt"), Path("proj.txt")):
            pf_file = r / rel
            if pf_file.is_file():
                with contextlib.suppress(Exception):
                    txt = pf_file.read_text(encoding="utf-8").strip()
                    if txt:
                        proj4 = txt
                        if epsg is None:
                            epsg = pyproj.CRS.from_string(txt).to_epsg()
                break
        if proj4:
            break

    for r in candidate_roots:
        gj = r / "georef.json"
        if gj.is_file():
            with contextlib.suppress(Exception):
                data: dict[str, Any] = json.loads(gj.read_text(encoding="utf-8"))
                if epsg is None and "epsg" in data:
                    epsg = int(data["epsg"])
                if not coords_offset_found and "origin_utm" in data:
                    orig = data["origin_utm"]
                    offset_xyz = (
                        float(orig[0]),
                        float(orig[1]),
                        float(orig[2]) if len(orig) >= 3 else 0.0,
                    )
            break

    target_ortho: Path | None = (
        Path(ortho_path).resolve()
        if (ortho_path is not None and Path(ortho_path).is_file())
        else None
    )
    if target_ortho is None:
        for r in candidate_roots:
            for rel in (Path("odm_orthophoto/odm_orthophoto.tif"), Path("ortho.tif")):
                if (r / rel).is_file():
                    target_ortho = r / rel
                    break
            if target_ortho is not None:
                break

    if target_ortho is not None:
        with contextlib.suppress(Exception):
            pwkt, ortho_epsg = read_raster_crs(target_ortho)
            if pwkt:
                crs_wkt = pwkt
            if epsg is None and ortho_epsg is not None:
                epsg = ortho_epsg

    if epsg is not None:
        with contextlib.suppress(Exception):
            if not crs_wkt:
                crs_wkt = pyproj.CRS.from_epsg(epsg).to_wkt()

    return ProjectFrame(epsg=epsg, crs_wkt=crs_wkt, proj4=proj4, offset_xyz=offset_xyz)


@dataclass(frozen=True, slots=True)
class LoadedReconstruction:
    """Loaded OpenSfM reconstruction pairing camera ``View`` instances and ``ProjectFrame``."""

    views: dict[str, View]
    points3d: Points3D
    point_ids: Int64Array
    project_frame: ProjectFrame = field(default_factory=ProjectFrame)


def load_reconstruction(
    path: Path,
    ortho_path: Path | None = None,
    *,
    images_dir: Path | None = None,
    crs: str | None = None,
    mesh_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> LoadedReconstruction:
    """Load OpenSfM ``reconstruction.json`` or Agisoft Metashape ``.xml`` with full lens distortion."""
    p = Path(path).resolve()
    if p.is_file() and p.suffix.lower() == ".xml":
        from raycluster._typed.metashape import load_metashape_reconstruction

        return load_metashape_reconstruction(
            p,
            ortho_path=ortho_path,
            images_dir=images_dir,
            crs_override=crs,
            mesh_offset_xyz=mesh_offset_xyz,
            read_raster_crs_fn=read_raster_crs,
        )

    rec_file: Path | None = None
    if p.is_file() and p.suffix.lower() == ".json":
        rec_file = p
    else:
        for rel in (
            Path("reconstruction.json"),
            Path("opensfm/reconstruction.json"),
            Path("sparse/0/reconstruction.json"),
            Path("0/reconstruction.json"),
        ):
            if (p / rel).is_file():
                rec_file = p / rel
                break
        if rec_file is None and p.is_dir():
            xml_cands = sorted(
                cand for cand in p.iterdir() if cand.is_file() and cand.suffix.lower() == ".xml"
            )
            if len(xml_cands) == 1:
                from raycluster._typed.metashape import load_metashape_reconstruction

                return load_metashape_reconstruction(
                    xml_cands[0],
                    ortho_path=ortho_path,
                    images_dir=images_dir,
                    crs_override=crs,
                    mesh_offset_xyz=mesh_offset_xyz,
                    read_raster_crs_fn=read_raster_crs,
                )
            if len(xml_cands) > 1:
                names = ", ".join(cand.name for cand in xml_cands)
                raise ValueError(
                    f"Multiple Metashape XML files found in {p}: {names}. "
                    "Specify one explicitly with --reconstruction-path."
                )
        if rec_file is None:
            for rel in (Path("reconstruction.json"), Path("opensfm/reconstruction.json")):
                if (p.parent / rel).is_file():
                    rec_file = p.parent / rel
                    break

    if rec_file is None or not rec_file.is_file():
        raise FileNotFoundError(f"No reconstruction.json or Metashape .xml found in {path}")

    raw: Any = json.loads(rec_file.read_text(encoding="utf-8"))
    rec_data: dict[str, Any]
    if isinstance(raw, list):
        if not raw:
            return LoadedReconstruction(
                views={},
                points3d=np.zeros((0, 3), dtype=np.float64),
                point_ids=np.zeros(0, dtype=np.int64),
                project_frame=load_project_frame(rec_file, ortho_path=ortho_path),
            )
        raw_list = cast(list[dict[str, Any]], raw)
        if len(raw_list) > 1:
            logger.warning(
                "Multiple (%d) sub-reconstructions in %s; selecting largest",
                len(raw_list),
                rec_file,
            )
            rec_data = max(
                raw_list,
                key=lambda item: (
                    len(cast(dict[str, Any], item["shots"]))
                    if isinstance(item.get("shots"), dict)
                    else 0
                ),
            )
        else:
            rec_data = raw_list[0]
    elif isinstance(raw, dict):
        rec_data = cast(dict[str, Any], raw)
    else:
        raise ValueError(f"Unrecognized reconstruction.json format in {rec_file}")

    cameras_dict: dict[str, Any] = rec_data.get("cameras", {})
    camera_models: dict[str, Intrinsics] = {}
    for cam_id, cam_d in cameras_dict.items():
        width = int(cam_d.get("width", 640))
        height = int(cam_d.get("height", 640))
        normalizer = float(max(width, height))
        cx = float(cam_d.get("c_x", 0.0)) * normalizer + float(width) * 0.5
        cy = float(cam_d.get("c_y", 0.0)) * normalizer + float(height) * 0.5
        fx_n = float(cam_d.get("focal_x", cam_d.get("focal", 0.8)))
        aspect = float(cam_d.get("aspect_ratio", 1.0))
        fy_n = float(cam_d.get("focal_y", fx_n * aspect))
        fx = fx_n * normalizer
        fy = fy_n * normalizer
        proj_type = str(cam_d.get("projection_type", "perspective")).lower()
        k1 = float(cam_d.get("k1", 0.0))
        k2 = float(cam_d.get("k2", 0.0))
        k3 = float(cam_d.get("k3", 0.0))
        p1 = float(cam_d.get("p1", 0.0))
        p2 = float(cam_d.get("p2", 0.0))

        if proj_type == "pinhole" or (
            proj_type == "perspective" and all(abs(v) < 1e-9 for v in (k1, k2, k3, p1, p2))
        ):
            intr: Intrinsics = PinholeIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, w=width, h=height)
        elif proj_type == "simple_radial":
            intr = SimpleRadialIntrinsics(focal=fx, cx=cx, cy=cy, k1=k1, width=width, height=height)
        elif proj_type == "fisheye":
            intr = FisheyeIntrinsics(
                fx=fx, fy=fy, cx=cx, cy=cy, k1=k1, k2=k2, width=width, height=height
            )
        else:
            intr = OpenCVIntrinsics(
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                k1=k1,
                k2=k2,
                p1=p1,
                p2=p2,
                width=width,
                height=height,
                k3=k3,
            )
        camera_models[cam_id] = intr

    shots_dict: dict[str, Any] = rec_data.get("shots", {})
    views: dict[str, View] = {}
    default_intr: Intrinsics = PinholeIntrinsics(
        fx=500.0, fy=500.0, cx=320.0, cy=320.0, w=640, h=640
    )
    for idx, (shot_name, shot_d) in enumerate(shots_dict.items()):
        cam_id = str(shot_d.get("camera", ""))
        intr_cand = camera_models.get(cam_id)
        if intr_cand is None:
            logger.warning(
                "Shot '%s' references missing camera '%s'; using fallback", shot_name, cam_id
            )
            intr = next(iter(camera_models.values()), default_intr)
        else:
            intr = intr_cand
        r_vec = np.asarray(shot_d.get("rotation", [0.0, 0.0, 0.0]), dtype=np.float64)
        t_vec = np.asarray(shot_d.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        views[shot_name] = View(
            name=shot_name,
            R=rodrigues_to_rotmat(r_vec),
            t=np.ascontiguousarray(t_vec, dtype=np.float64),
            intrinsics=intr,
            image_id=idx + 1,
        )

    points_dict: dict[str, Any] = rec_data.get("points", {})
    pts_list: list[list[float]] = []
    ids_list: list[int] = []
    for pt_key, pt_d in points_dict.items():
        pts_list.append([float(c) for c in pt_d.get("coordinates", [0.0, 0.0, 0.0])])
        try:
            ids_list.append(int(pt_key))
        except ValueError:
            ids_list.append(len(ids_list) + 1)

    points3d = (
        as_points3d(np.array(pts_list, dtype=np.float64))
        if pts_list
        else np.zeros((0, 3), dtype=np.float64)
    )
    point_ids = np.array(ids_list, dtype=np.int64) if ids_list else np.zeros(0, dtype=np.int64)
    return LoadedReconstruction(
        views=views,
        points3d=points3d,
        point_ids=point_ids,
        project_frame=load_project_frame(rec_file, ortho_path=ortho_path),
    )


def _camera_dict_and_key(intr: Intrinsics) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Serialize intrinsics into OpenSfM camera JSON and a deterministic deduplication key."""
    w, h = int(intr.width), int(intr.height)
    norm = float(max(w, h))
    cx = float(getattr(intr, "cx", w * 0.5))
    cy = float(getattr(intr, "cy", h * 0.5))
    fx = float(getattr(intr, "fx", norm))
    fy = float(getattr(intr, "fy", norm))
    common: dict[str, Any] = {
        "width": w,
        "height": h,
        "focal_x": fx / norm,
        "focal_y": fy / norm,
        "c_x": (cx - w * 0.5) / norm,
        "c_y": (cy - h * 0.5) / norm,
    }
    if isinstance(intr, OpenCVIntrinsics):
        cam_d: dict[str, Any] = {
            "projection_type": "brown",
            **common,
            "k1": float(intr.k1),
            "k2": float(intr.k2),
            "k3": float(intr.k3),
            "p1": float(intr.p1),
            "p2": float(intr.p2),
        }
    elif isinstance(intr, SimpleRadialIntrinsics):
        cam_d = {
            "projection_type": "simple_radial",
            "focal": fx / norm,
            **common,
            "k1": float(intr.k1),
            "k2": 0.0,
        }
    elif isinstance(intr, FisheyeIntrinsics):
        cam_d = {
            "projection_type": "fisheye",
            **common,
            "k1": float(intr.k1),
            "k2": float(intr.k2),
        }
    else:
        cam_d = {
            "projection_type": "perspective",
            "focal": fx / norm,
            **common,
            "k1": 0.0,
            "k2": 0.0,
        }
    key = tuple(
        sorted(
            (k, round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in cam_d.items()
        )
    )
    return key, cam_d


resolve_project_paths = resolve_odm_paths


def save_synthetic_reconstruction(
    output_dir: Path,
    views: list[View],
    points3d: Points3D,
    project_frame: ProjectFrame | None = None,
) -> Path:
    """Persist camera views, 3D tie points, and georeferencing for tests."""
    out_path = Path(output_dir)
    rec_file = out_path if out_path.suffix.lower() == ".json" else out_path / "reconstruction.json"
    target_dir = rec_file.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    cameras_out: dict[str, dict[str, Any]] = {}
    cam_id_map: dict[tuple[Any, ...], str] = {}
    for view in views:
        key, cam_d = _camera_dict_and_key(view.intrinsics)
        if key not in cam_id_map:
            cid = f"cam_{len(cam_id_map) + 1}"
            cam_id_map[key] = cid
            cameras_out[cid] = cam_d

    shots_out: dict[str, dict[str, Any]] = {}
    for view in views:
        key, _ = _camera_dict_and_key(view.intrinsics)
        cid = cam_id_map[key]
        r_vec = rotmat_to_rodrigues(view.R)
        shots_out[view.name] = {
            "camera": cid,
            "rotation": [float(v) for v in r_vec],
            "translation": [float(v) for v in view.t],
        }

    pts = as_points3d(points3d)
    points_out = {
        str(i + 1): {"coordinates": [float(c) for c in pts[i]], "color": [128, 128, 128]}
        for i in range(len(pts))
    }
    rec_file.write_text(
        json.dumps([{"cameras": cameras_out, "shots": shots_out, "points": points_out}], indent=2),
        encoding="utf-8",
    )

    if project_frame is not None and project_frame.epsg is not None:
        odm_root = target_dir.parent if target_dir.name in ("opensfm", "0") else target_dir
        georef_dir = odm_root / "odm_georeferencing"
        georef_dir.mkdir(parents=True, exist_ok=True)
        epsg = project_frame.epsg
        if 32601 <= epsg <= 32660:
            line1 = f"WGS84 UTM {epsg - 32600}N"
        elif 32701 <= epsg <= 32760:
            line1 = f"WGS84 UTM {epsg - 32700}S"
        else:
            line1 = f"EPSG:{epsg}"
        ox, oy, oz = project_frame.offset_xyz
        (georef_dir / "coords.txt").write_text(
            f"{line1}\n{ox:.6f} {oy:.6f} {oz:.6f}\n", encoding="utf-8"
        )
        if project_frame.proj4:
            (georef_dir / "proj.txt").write_text(f"{project_frame.proj4}\n", encoding="utf-8")

    return rec_file
