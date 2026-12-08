# RayCluster Agent & Contributor Guidelines

`RayCluster` is a standalone, strictly typed geospatial **3D raycasting + DBSCAN spatial clustering and 2D-vs-3D evaluation suite** for **OpenDroneMap (ODM)** reconstructions and **`RayLabel`** datasets. Keep changes minimal, deterministic, strictly typed, and faithful to the repository's adapter boundaries.

---

## 1. Repository Layout & Untyped Adapter Boundary

```text
raycluster/
├── __init__.py            # Site-packages isolation guard (PYTHONNOUSERSITE) + __version__
├── __main__.py            # `python -m raycluster` entrypoint
├── types.py               # Exact NumPy aliases & runtime array shape validators
├── metrics.py             # Shared compute_prf, compute_error_stats (mean/med/RMSE), mean_and_sample_std
├── camera.py              # Pure-NumPy intrinsics (Pinhole, SimpleRadial, OpenCV/Brown, Fisheye) & poses
├── geometry.py            # Pure-NumPy ring densification, point-in-ring, shoelace, pairwise distances, diamond_ring
├── config.py              # CLI > config.yaml > .env > defaults + __post_init__ scientific domain validation
├── io.py                  # ODM + RayLabel GT (COCO, YOLO, Labelme, footprints) & offline prediction loaders
├── raycaster.py           # Tile-to-camera raycasting onto MeshScene (`RayLabel` p60+2.5*sigma cutoff vs `center`)
├── eval2d.py              # 2D slice P/R/F1 sweep, AP@30/40/50/75, mAP@50:95, and c*_2d calibration
├── clustering.py          # Per-class UTM DBSCAN, Distance/3D-IoU matching, GeoJSON & CSV exporters
├── pipeline.py            # Orchestrator: Step 1 (train+val grid) -> Step 2 (test) -> Step 3 visuals/compare
├── cli.py                 # Typer + Rich CLI (`evaluate`, `compare`)
└── _typed/                # STRICT ISOLATION ZONE for untyped third-party libraries
    ├── o3d.py             # Open3D Embree RaycastingScene (midpoint-centered Float32 mesh)
    ├── odm.py             # ODM path resolver, OpenSfM parser, cached pyproj ProjectFrame transformers
    ├── raster.py          # GDAL GeoTIFF backdrop, boundless crops, polygonize, heatmap rasterizer
    ├── shapes.py          # Shapely polygon repair, area, IoU, union, Labelme AI-mask decoder
    ├── cluster_ops.py     # scikit-learn DBSCAN & (m - 1)-NN Kneedle elbow finder
    ├── yaml_cfg.py        # python-dotenv + PyYAML loaders
    └── viz.py             # Headless Matplotlib Agg (300 DPI) plots, maps, and dual-panel snippets
```

---

## 2. Hard Invariants

1. **Isolate Untyped Third-Party Libraries**:
   - `open3d`, `osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`, `shapely`, `sklearn`, `matplotlib`, `pyproj`, `yaml`, and `dotenv` **MUST ONLY** be imported inside `raycluster/_typed/`. Direct `scipy` imports are avoided (pair-distances use pure NumPy in `geometry.py`).
   - Core `raycluster/*.py` and `tests/*.py` must contain **zero `# type: ignore` comments** and pass `pyright --strict` cleanly.
   - Always type dynamic `json.loads` / `read_yaml_dict` payloads explicitly with `Any` and `cast(...)` before `isinstance(..., dict | list)` narrowing, and use typed collection literals (`set[str]()`) rather than bare `set()` in conditional expressions so `Unknown` never leaks in strict mode.
2. **Coordinate, Distortion, Class Index & Config Invariants**:
   - `YOLO` class IDs must follow `data.yaml` / `export_summary.json` ordering rather than alphabetical sorting.
   - COCO prediction arrays (`[{"image_id", "category_id", ...}]`) must resolve `image_id` via `coco_id_to_filename` and auto-detect `0`-based vs `1`-based category IDs when `instances_*.json` is absent.
   - `Open3D` `RaycastingScene` requires subtracting mesh midpoint `offset` in float64 **before** casting vertices and ray origins to float32 (`o3d.py`); never pass raw `~500000, ~5600000` UTM coordinates into float32 BVH buffers.
   - `pyproj.Transformer` instances in `odm.py` are cached via `functools.lru_cache`; never synthesize lossy `.to_proj4()` strings when `proj.txt` is absent.
   - `GDAL` `load_ortho_backdrop` returns extent `(xmin, xmax, ymin, ymax)` matching Matplotlib `origin="upper"`.
   - `RayClusterConfig.__post_init__` enforces valid metric/probability bounds fail-fast at construction time (`match_threshold`, grids, positive radii).
   - `RayCluster`'s raycaster maintains `RayLabel` parity: 1:1 offset mapping on black-padded edge tiles (`u_cam = x0 + u_tile`, unless canvas dimensions differ), interior-anchored one-sided lower-percentile foreground depth filtering (`P60 + 2.5 * sigma_t`), and reverse line-of-sight occlusion checking when projecting GNSS points onto split tiles.
3. **Leakage-Free Split Separation & Provenance**:
   - Hyperparameters (`min_samples`, `eps_m`, `conf_threshold`) and `c*_2d` are fit strictly on `train` / `val` (Step 1) and frozen for `test` (Step 2).
   - Never evaluate a calibration split as "active" when its prediction file does not exist (to avoid synthetic all-FN calibration failure), and always filter flat shared directories (`preds_dir/*.txt`, `preds_dir/predictions.json`) by each split's known tile stems in `io.py`.
   - Keep `raycluster_version`, `timestamp_utc`, `hyperparameter_grids`, `raycast_telemetry`, and `rmse_error_m` populated in `metrics.json`.
4. **Windows & Offline Environment Discipline**:
   - Never add `opencv` to `pixi.toml` (prevents Qt/GDAL DLL collisions on Windows; binary masks polygonize via `gdal.Polygonize`). `pixi.toml` sets `[activation.env] PYTHONNOUSERSITE = "1"` so local tools stay isolated.
   - Keep `RayCluster` offline-first without PyTorch, CUDA, Ultralytics, Lightly, or external `RayLabel` imports.
   - Never modify files inside external reference repositories (`RayLabel`, `_trainer_*`) or commit personal paths, `.env`, `config.yaml`, datasets, meshes, or outputs.

---

## 3. Verification Workflow

Run commands exclusively via `pixi` with [pixi.toml](file:///C:/Users/emilb/Documents/GitHub/RayCluster/pixi.toml):

```powershell
pixi run check
```

Every PR / commit must pass:
- `ruff check . && ruff format --check .`
- `pyright` (strict mode: 0 errors across `raycluster/` and `tests/`)
- `pytest -q` (synthetic multi-format closed-loop geometric tests + optional real-ODM smoke test when `odm_data_helenenschacht` is present on disk).

If `README.md` or CLI options change, keep docstrings, `.env.example`, and `config.example.yaml` synchronized, and verify no MathJax syntax issues (use standalone `$$...$$` blocks surrounded by blank lines; never place LaTeX inside headings or Markdown table cells).
