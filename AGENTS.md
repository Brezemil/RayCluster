# RayCluster Agent & Contributor Guidelines

`RayCluster` is a standalone, strictly typed geospatial **3D raycasting + DBSCAN spatial clustering and 2D-vs-3D evaluation suite** for **OpenDroneMap (ODM)** reconstructions and **`RayLabel`** datasets. Keep changes minimal, deterministic, strictly typed, and faithful to the repository's adapter boundaries.

---

## 1. Repository Layout & Untyped Adapter Boundary

```text
raycluster/
├── __init__.py            # Site-packages isolation guard (PYTHONNOUSERSITE)
├── __main__.py            # `python -m raycluster` entrypoint
├── types.py               # Exact NumPy aliases & runtime array shape validators
├── camera.py              # Pure-NumPy intrinsics (Pinhole, SimpleRadial, OpenCV/Brown, Fisheye) & poses
├── geometry.py            # Pure-NumPy ring densification, point-in-ring, shoelace area
├── config.py              # Precedence resolver: CLI > config.yaml > .env > defaults
├── io.py                  # ODM + RayLabel GT (COCO, YOLO, Labelme, footprints) & offline prediction loaders
├── raycaster.py           # Tile-to-camera raycasting onto MeshScene (`robust` MAD median vs `center`)
├── eval2d.py              # 2D slice P/R/F1 sweep, AP@30/40/50/75, mAP@50:95, and c*_2d calibration
├── clustering.py          # Per-class UTM DBSCAN, Distance/3D-IoU matching, GeoJSON & CSV exporters
├── pipeline.py            # Orchestrator: Step 1 (train+val grid) -> Step 2 (test) -> Step 3 visuals/compare
├── cli.py                 # Typer + Rich CLI (`evaluate`, `compare`)
└── _typed/                # STRICT ISOLATION ZONE for untyped third-party libraries
    ├── o3d.py             # Open3D Embree RaycastingScene (midpoint-centered Float32 mesh)
    ├── odm.py             # ODM path resolver, OpenSfM reconstruction parser, ProjectFrame (pyproj)
    ├── raster.py          # GDAL GeoTIFF backdrop, boundless crops, polygonize, heatmap rasterizer
    ├── shapes.py          # Shapely polygon repair, area, IoU, union, Labelme AI-mask decoder
    ├── cluster_ops.py     # scikit-learn DBSCAN & SciPy cdist / k-NN elbow finder
    ├── yaml_cfg.py        # python-dotenv + PyYAML loaders
    └── viz.py             # Headless Matplotlib Agg (300 DPI) plots, maps, and dual-panel snippets
```

---

## 2. Hard Invariants

1. **Isolate Untyped Third-Party Libraries**:
   - `open3d`, `osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`, `shapely`, `sklearn`, `scipy`, `matplotlib`, `pyproj`, `yaml`, and `dotenv` **MUST ONLY** be imported inside `raycluster/_typed/`.
   - Core `raycluster/*.py` and `tests/*.py` must contain **zero `# type: ignore` comments** and pass `pyright --strict` cleanly.
   - Always type dynamic `json.loads` / `read_yaml_dict` payloads explicitly with `Any` and `cast(...)` before `isinstance(..., dict | list)` narrowing so `Unknown` never leaks in strict mode.
2. **Preserve Class Index & Coordinate Conventions**:
   - `YOLO` class IDs must follow `data.yaml` / `export_summary.json` ordering rather than alphabetical sorting.
   - COCO prediction arrays (`[{"image_id", "category_id", ...}]`) must resolve `image_id` via `coco_id_to_filename` and auto-detect `0`-based vs `1`-based category IDs when `instances_*.json` is absent.
   - `Open3D` `RaycastingScene` requires subtracting mesh midpoint `offset` in float64 **before** casting vertices and ray origins to float32 (`o3d.py`); never pass raw `~500000, ~5600000` UTM coordinates into float32 BVH buffers.
   - `GDAL` `load_ortho_backdrop` returns extent `(xmin, xmax, ymin, ymax)` matching Matplotlib `origin="upper"`.
3. **Leakage-Free Split Separation**:
   - Hyperparameters (`min_samples`, `eps_m`, `conf_threshold`) and `c*_2d` are fit strictly on `train` / `val` (Step 1) and frozen for `test` (Step 2).
   - Never evaluate a calibration split as "active" when its prediction file does not exist (to avoid synthetic all-FN calibration failure), and always filter flat shared directories (`preds_dir/*.txt`, `preds_dir/predictions.json`) by each split's known tile stems in `io.py`.
4. **Windows & Offline Environment Discipline**:
   - Never add `opencv` to `pixi.toml` (prevents Qt/GDAL DLL collisions on Windows; binary masks polygonize via `gdal.Polygonize`).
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
