# RayCluster Agent & Contributor Guidelines

`RayCluster` is a standalone, strictly typed geospatial 3D clustering and 2D-vs-3D evaluation suite for **OpenDroneMap (ODM)** reconstructions and **`RayLabel`** exported datasets.

---

## 1. Architecture & Untyped Adapter Boundary

```
raycluster/
├── __init__.py            # Site-packages isolation guard (PYTHONNOUSERSITE)
├── __main__.py            # `python -m raycluster` entrypoint
├── types.py               # Exact NumPy aliases & runtime shape helpers
├── camera.py              # Pure-NumPy intrinsics (Pinhole, SimpleRadial, OpenCV/Brown, Fisheye) & poses
├── geometry.py            # Pure-NumPy ring densification, point-in-ring, shoelace area
├── config.py              # .env -> YAML -> CLI configuration resolution
├── io.py                  # ODM + RayLabel GT (COCO, YOLO, Labelme, footprints) & prediction loaders
├── raycaster.py           # Tile-to-camera raycasting onto MeshScene (`robust` MAD median vs `center`)
├── eval2d.py              # 2D slice P/R/F1 sweep, AP@30/40/50/75, mAP@50:95, and c*_2d calibration
├── clustering.py          # Per-class UTM DBSCAN, bipartite Distance/IoU matching, GeoJSON/CSV exports
├── pipeline.py            # Step 1 (train+val grid) -> Step 2 (test eval) -> Step 3 plots/maps/compare
├── cli.py                 # Typer + Rich CLI (`evaluate`, `compare`)
└── _typed/                # STRICT ISOLATION ZONE for untyped third-party libraries
    ├── o3d.py             # Open3D Embree RaycastingScene (midpoint-centered Float32 mesh)
    ├── odm.py             # ODM path discovery, OpenSfM reconstruction parser, ProjectFrame (pyproj)
    ├── raster.py          # GDAL GeoTIFF backdrop, boundless crops, polygonize, heatmap rasterization
    ├── shapes.py          # Shapely polygon repair, area, IoU, union, Labelme mask decoding
    ├── cluster_ops.py     # scikit-learn DBSCAN & SciPy cdist / k-NN elbow helpers
    ├── yaml_cfg.py        # python-dotenv + PyYAML loaders
    └── viz.py             # Headless Matplotlib Agg (300 DPI) plots, maps, and dual-panel snippets
```

### Mandatory Coding Rules

1. **Isolate Untyped Third-Party Imports**: `open3d`, `osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`, `shapely`, `sklearn`, `scipy`, `matplotlib`, and `yaml` MUST ONLY be imported inside `raycluster/_typed/`.
2. **Zero `# type: ignore` Outside `_typed/`**: Core `raycluster/*.py` and `tests/*.py` must pass `pyright --strict` with zero suppressions. Keep all `json.loads` / `dict` / `list` parsing explicitly typed via `Any` and `cast` to prevent `Unknown` leakage.
3. **Standalone & Offline-First**: Never depend on PyTorch, CUDA, Ultralytics, Lightly, or an external `RayLabel` installation at runtime. Predictions are evaluated from pre-computed files (COCO JSON, YOLO `.txt`, Labelme `.json`, CSV).
4. **No Cross-Split Test Leakage**: Hyperparameters (`min_samples`, `eps_m`, `conf_threshold`) and `c*_2d` are calibrated strictly on `train` / `val` (Step 1) and frozen before evaluating `test` (Step 2).
5. **No Side Effects on Reference Repositories**: Do not modify files in `RayLabel` or any external dataset directory from `RayCluster`.

---

## 2. Environment, Env Keys & Verification Gate

- Always use `pixi` with [pixi.toml](file:///C:/Users/emilb/Documents/GitHub/RayCluster/pixi.toml) (no bare `python` / `pip`).
- Note that `opencv` is intentionally absent from `pixi.toml` to prevent Windows Qt/GDAL DLL collisions; binary mask polygonization uses `gdal.Polygonize` via [raster.py](file:///C:/Users/emilb/Documents/GitHub/RayCluster/raycluster/_typed/raster.py).
- Store optional local workspace paths or keys in `.env` (gitignored, modeled on `.env.example`) loaded via [config.py](file:///C:/Users/emilb/Documents/GitHub/RayCluster/raycluster/config.py). Never hardcode user-specific paths or credentials in committed files.
- Before considering any edit complete, run:

```powershell
pixi run check
```

which executes `ruff check .`, `ruff format --check .`, `pyright` (strict), and `pytest -q`.
