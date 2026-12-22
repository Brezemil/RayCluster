"""Configuration loader unifying .env environment defaults, YAML config, and CLI flags."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from raycluster._typed.yaml_cfg import load_env_file, read_yaml_dict

GTFormat = Literal["auto", "coco", "yolo", "labelme"]
PredFormat = Literal["auto", "coco", "yolo", "labelme", "csv"]
RaycastMode = Literal["robust", "center"]
MatchMode = Literal["distance", "iou"]


def _as_opt_path(val: Any) -> Path | None:
    if val is None or val == "":
        return None
    return Path(str(val))


def _as_float_tuple(val: Any, default: tuple[float, ...]) -> tuple[float, ...]:
    if val is None:
        return default
    if isinstance(val, str):
        parts = [p.strip() for p in val.split(",") if p.strip()]
        return tuple(float(p) for p in parts) if parts else default
    if isinstance(val, (list, tuple)):
        return tuple(float(v) for v in cast(list[Any] | tuple[Any, ...], val))
    return default


def _as_int_tuple(val: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if val is None:
        return default
    if isinstance(val, str):
        parts = [p.strip() for p in val.split(",") if p.strip()]
        return tuple(int(p) for p in parts) if parts else default
    if isinstance(val, (list, tuple)):
        return tuple(int(v) for v in cast(list[Any] | tuple[Any, ...], val))
    return default


def _as_xyz_offset(val: Any) -> tuple[float, float, float]:
    if val is None or val == "":
        return (0.0, 0.0, 0.0)
    if isinstance(val, str):
        parts = [p.strip() for p in val.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"mesh_offset_xyz must contain 3 values (ox,oy,oz), got '{val}'")
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    if isinstance(val, (list, tuple)):
        items = list(cast(list[Any] | tuple[Any, ...], val))
        if len(items) != 3:
            raise ValueError(f"mesh_offset_xyz must contain 3 values (ox,oy,oz), got {items!r}")
        return (float(items[0]), float(items[1]), float(items[2]))
    raise ValueError(f"Invalid mesh_offset_xyz value: {val!r}")


@dataclass(frozen=True, slots=True)
class RayClusterConfig:
    """Complete evaluation configuration across ODM input, dataset, predictions, and DBSCAN."""

    odm_dir: Path | None = None
    dataset_dir: Path | None = None
    preds_dir: Path | None = None
    output_dir: Path = Path("results")

    # Optional explicit ODM / Metashape overrides
    mesh_path: Path | None = None
    reconstruction_path: Path | None = None
    ortho_path: Path | None = None
    images_dir: Path | None = None
    crs: str | None = None
    mesh_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Optional split-specific prediction overrides
    pred_train: Path | None = None
    pred_val: Path | None = None
    pred_test: Path | None = None

    # Optional external GNSS/GeoJSON ground truth override
    gt_geojson: Path | None = None
    gt_format: GTFormat = "auto"
    pred_format: PredFormat = "auto"

    # Raycasting & matching modes
    raycast_mode: RaycastMode = "robust"
    match_mode: MatchMode = "distance"
    gt_cluster_eps_m: float = 1.5

    # DBSCAN & confidence hyperparameter grids (fitted on train + val)
    min_samples: tuple[int, ...] = (1, 2, 3)
    eps_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(round(0.5 * k, 2) for k in range(1, 11))
    )
    conf_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(round(0.10 + 0.05 * k, 2) for k in range(17))
    )
    match_threshold: float = 2.5
    match_threshold_grid: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
    std_conf: float = 0.25

    # Visualization / rendering controls
    max_snippets: int | None = None
    snippet_margin_m: float = 8.0
    heatmap_pixel_size_m: float = 0.5
    model_name: str = "model"

    def __post_init__(self) -> None:
        if len(self.mesh_offset_xyz) != 3 or not all(
            math.isfinite(v) for v in self.mesh_offset_xyz
        ):
            raise ValueError(
                f"mesh_offset_xyz must be 3 finite floats (ox, oy, oz), got {self.mesh_offset_xyz}"
            )
        if self.gt_cluster_eps_m <= 0.0:
            raise ValueError(f"gt_cluster_eps_m must be > 0, got {self.gt_cluster_eps_m}")
        if self.snippet_margin_m <= 0.0:
            raise ValueError(f"snippet_margin_m must be > 0, got {self.snippet_margin_m}")
        if self.heatmap_pixel_size_m <= 0.0:
            raise ValueError(f"heatmap_pixel_size_m must be > 0, got {self.heatmap_pixel_size_m}")
        if not self.min_samples or any(m < 1 for m in self.min_samples):
            raise ValueError(f"min_samples must contain integers >= 1, got {self.min_samples}")
        if not self.eps_grid or any(e <= 0.0 for e in self.eps_grid):
            raise ValueError(f"eps_grid must contain values > 0, got {self.eps_grid}")
        if not self.conf_grid or any(not (0.0 <= c <= 1.0) for c in self.conf_grid):
            raise ValueError(f"conf_grid values must lie in [0, 1], got {self.conf_grid}")
        if not (0.0 <= self.std_conf <= 1.0):
            raise ValueError(f"std_conf must lie in [0, 1], got {self.std_conf}")
        if self.match_mode == "iou":
            if not (0.0 < self.match_threshold <= 1.0):
                raise ValueError(
                    f"match_mode='iou' requires match_threshold in (0, 1], got {self.match_threshold}"
                )
            if not self.match_threshold_grid or any(
                not (0.0 < m <= 1.0) for m in self.match_threshold_grid
            ):
                raise ValueError(
                    f"match_mode='iou' requires match_threshold_grid values in (0, 1], got {self.match_threshold_grid}"
                )
        else:
            if self.match_threshold <= 0.0:
                raise ValueError(
                    f"match_mode='distance' requires match_threshold > 0, got {self.match_threshold}"
                )
            if not self.match_threshold_grid or any(m <= 0.0 for m in self.match_threshold_grid):
                raise ValueError(
                    f"match_mode='distance' requires match_threshold_grid values > 0, got {self.match_threshold_grid}"
                )


def load_config(
    config_path: Path | None = None,
    *,
    env_path: Path | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
) -> RayClusterConfig:
    """Resolve configuration with priority: CLI overrides > config.yaml > .env > defaults."""
    load_env_file(env_path)

    raw: dict[str, Any] = {}
    env_map = {
        "RAYCLUSTER_ODM_DIR": "odm_dir",
        "RAYCLUSTER_PROJECT_DIR": "odm_dir",
        "RAYCLUSTER_DATASET_DIR": "dataset_dir",
        "RAYCLUSTER_PREDS_DIR": "preds_dir",
        "RAYCLUSTER_OUTPUT_DIR": "output_dir",
    }
    for env_key, cfg_key in env_map.items():
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            raw[cfg_key] = env_val

    target_yaml: Path | None = config_path
    if target_yaml is None and (Path.cwd() / "config.yaml").is_file():
        target_yaml = Path.cwd() / "config.yaml"
    if target_yaml is not None and target_yaml.is_file():
        yaml_data = read_yaml_dict(target_yaml)
        for k, v in yaml_data.items():
            if v is not None:
                raw[k] = v

    if cli_overrides:
        for k, v in cli_overrides.items():
            if v is not None:
                raw[k] = v

    defaults = RayClusterConfig()
    match_mode = raw.get("match_mode", defaults.match_mode)
    default_mt = 0.3 if match_mode == "iou" else defaults.match_threshold
    default_mt_grid = (
        (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
        if match_mode == "iou"
        else defaults.match_threshold_grid
    )
    return RayClusterConfig(
        odm_dir=_as_opt_path(raw.get("odm_dir") or raw.get("project_dir")),
        dataset_dir=_as_opt_path(raw.get("dataset_dir")),
        preds_dir=_as_opt_path(raw.get("preds_dir")),
        output_dir=_as_opt_path(raw.get("output_dir")) or defaults.output_dir,
        mesh_path=_as_opt_path(raw.get("mesh_path")),
        reconstruction_path=_as_opt_path(raw.get("reconstruction_path")),
        ortho_path=_as_opt_path(raw.get("ortho_path")),
        images_dir=_as_opt_path(raw.get("images_dir")),
        crs=(str(raw["crs"]).strip() if raw.get("crs") not in (None, "") else None),
        mesh_offset_xyz=_as_xyz_offset(raw.get("mesh_offset_xyz")),
        pred_train=_as_opt_path(raw.get("pred_train")),
        pred_val=_as_opt_path(raw.get("pred_val")),
        pred_test=_as_opt_path(raw.get("pred_test")),
        gt_geojson=_as_opt_path(raw.get("gt_geojson")),
        gt_format=raw.get("gt_format", defaults.gt_format),
        pred_format=raw.get("pred_format", defaults.pred_format),
        raycast_mode=raw.get("raycast_mode", defaults.raycast_mode),
        match_mode=match_mode,
        gt_cluster_eps_m=float(raw.get("gt_cluster_eps_m", defaults.gt_cluster_eps_m)),
        min_samples=_as_int_tuple(raw.get("min_samples"), defaults.min_samples),
        eps_grid=_as_float_tuple(raw.get("eps_grid"), defaults.eps_grid),
        conf_grid=_as_float_tuple(raw.get("conf_grid"), defaults.conf_grid),
        match_threshold=float(raw.get("match_threshold", default_mt)),
        match_threshold_grid=_as_float_tuple(raw.get("match_threshold_grid"), default_mt_grid),
        std_conf=float(raw.get("std_conf", defaults.std_conf)),
        max_snippets=(int(raw["max_snippets"]) if raw.get("max_snippets") is not None else None),
        snippet_margin_m=float(raw.get("snippet_margin_m", defaults.snippet_margin_m)),
        heatmap_pixel_size_m=float(raw.get("heatmap_pixel_size_m", defaults.heatmap_pixel_size_m)),
        model_name=str(raw.get("model_name", defaults.model_name)),
    )
