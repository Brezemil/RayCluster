# RayCluster — Agent & Contributor Guidelines

`RayCluster` is a standalone, strictly typed geospatial **3D raycasting, DBSCAN spatial clustering, and 2D-vs-3D evaluation suite** serving as the downstream counterpart to `RayLabel` for **OpenDroneMap (ODM)** and **Agisoft Metashape** reconstructions. Keep changes minimal, deterministic, strictly typed, and faithful to the repository's adapter boundaries and companion invariants.

---

## 1. Git Branching, CI & Commit Conventions

- Never commit directly to `main`. Branch off `main` (or stack on the preceding active feature/fix branch) using `feat/<name>`, `fix/<name>`, `refactor/<scope>`, or `docs/<scope>`.
- Write atomic semantic commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`).
- Do not push branches to a remote repository unless the user explicitly asks to push or prepare a PR.
- `.github/workflows/ci.yml` triggers only on `workflow_dispatch` and `release: [published]` so pushes and PRs on private repositories do not burn GitHub Actions runner quota. Always run `pixi run check` locally before every commit.
- Never modify files inside sibling or external reference repositories (`RayLabel`, `_trainer_*`) unless the user explicitly authorizes cross-repo edits, and never commit personal filesystem paths, `.env`, `config.yaml`, datasets, meshes, or outputs.

---

## 2. Companion Ecosystem & Cross-Repository Geometric Parity (RayLabel <-> RayCluster)

`RayLabel` and `RayCluster` form a decoupled two-stage workflow sharing strict OpenDroneMap (ODM) and dataset contracts with zero Python import coupling between repositories:

- **`RayLabel` (Upstream):** Annotates raw UAV views, propagates shapes in 3D via Open3D Embree raycasting, and exports leakage-free sliced/full-frame datasets (`COCO`, `YOLO`, `Labelme`, `footprints.geojson`, `export_summary.json`).
- **`RayCluster` (Downstream):** Ingests any external detector or segmentor predictions alongside `RayLabel` exports and ODM assets, raycasts predictions in 3D, calibrates DBSCAN (`train + val`), and runs frozen `test` 2D-vs-3D evaluation.

All changes across either repository must preserve these **five shared parity invariants**:

1. **ODM/Metashape Dual-Frame, `float64` `.obj` & `Float32` Embree Centering (`_typed/odm.py`, `_typed/metashape.py`, `_typed/o3d.py`):**
   - Select the OpenSfM sub-reconstruction with maximum shots, resolve `0/reconstruction.json` fallbacks cleanly, compute `fy` via `focal * w * (aspect_ratio or 1.0)` when `focal_y` is absent, match `UTM (?:zone )?(\d+)\s*([NS])` (plus `ETRS89`/`NAD83` northern-hemisphere guards), honor explicit `0 0 0` `coords.txt` offsets without stale `georef.json` fallbacks, and deduplicate cameras on full intrinsic tuples.
   - For Agisoft Metashape `.xml` exports, prefer `adjusted` over `initial` calibration, map `cx`/`cy` from image center, set `fx = f + b1`, swap tangential `p1`/`p2` into OpenCV convention, support `k4` and skew `b2`, skip disabled/unaligned cameras, select active/largest component, extract EPSG robustly from WKT1 ensemble strings, and support projected ECEF-to-CRS Jacobian poses, geographic-to-ortho fallback, `--crs`, local chunks, and `--mesh-offset`.
   - Load `.obj` meshes directly in `float64` (`_load_obj_float64`) because Open3D's OBJ reader truncates raw UTM vertices to `float32`. Subtract `float64` mesh bounding-box midpoint `0.5 * (vmin + vmax)` **before** casting vertices and ray origins to `Float32` Open3D Embree BVH buffers; never feed raw UTM coordinates (`~500000`, `~5600000`) into `Float32` Embree rays. Unit-normalize ray directions and translate intersections to UTM in `float64` via `ProjectFrame(crs_wkt, epsg, offset_xyz)`.
2. **4-Model Analytical Camera & Distortion Math (`camera.py`):**
   - Maintain identical implementations of `PinholeIntrinsics`, `SimpleRadialIntrinsics`, `OpenCVIntrinsics` (Brown-Conrady `k1, k2, k3, p1, p2` plus optional Metashape `k4, b2`), `FisheyeIntrinsics` (`k1, k2`), Rodrigues conversions (`rodrigues_to_rotmat`, `rotmat_to_rodrigues`), monotonic polynomial derivative fold-over bounds (`_monotonic_radial_limit`, `_monotonic_fisheye_theta_limit`), `enforce_fov_domain: bool = True`, and 25-iteration damped Newton-Raphson undistortion.
3. **Interior-Anchored One-Sided Foreground Depth Filter:**
   - Sample an inset `5x5` interior core + centroid + `10 px` densified perimeter ring (`raycast_polygon_to_utm` in `RayLabel`; `_raycast_robust` in `RayCluster`). When at least 3 interior rays hit, apply the one-sided cutoff `t_fg = P25(t_int)`, `sigma_t = max(0.25, 1.4826 * mad(t_int <= P60), 0.02 * t_fg)`, `t_cutoff = P60(t_int) + 2.5 * sigma_t` to reject canopy-gap background terrain spillover while retaining elevated foreground centroids via coordinate-wise median. Never project sky/horizon misses onto a synthetic flat plane.
4. **Slice Export & 1:1 Padded-Tile Provenance:**
   - Emit and consume deterministic `{stem}_s{slice_size}_x{x0}_y{y0}` stems, canonical `data.yaml` class ID order (never alphabetical), `footprints.geojson` (`slice_footprint`, `object_3d`), and `export_summary.json`. Zero-pad edge remainder pixels in `--boundary-mode pad` at exact `1:1` pixel scale (`u_cam = x0 + u_tile`, applying scaling only if external detector dimensions differ from `(out_w, out_h)`).
5. **Strict `_typed/` Adapter Isolation & Qt/GDAL DLL Hygiene:**
   - Keep zero `# type: ignore` comments and zero untyped third-party imports anywhere outside `<pkg>/_typed/`. Guard against roaming user site-packages (`PYTHONNOUSERSITE` / `<pkg>/__init__.py`).
   - Never add `opencv` on Windows (conda-forge `opencv` pulls `qt6-main`, colliding with PyPI `PySide6` / GDAL DLLs): `RayLabel` extracts mask contours via `skimage.measure.find_contours`; `RayCluster` polygonizes binary masks via `gdal.Polygonize`.

---

## 3. Repository Layout & Architecture Invariants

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
    ├── o3d.py             # Open3D Embree RaycastingScene (float64 .obj loader + midpoint-centered Float32 mesh)
    ├── odm.py             # ODM/Metashape path resolver, OpenSfM parser, dispatch, cached pyproj ProjectFrame
    ├── metashape.py       # Agisoft Metashape XML camera/calibration parser & synthetic XML writer
    ├── raster.py          # GDAL GeoTIFF backdrop, boundless crops, polygonize, heatmap rasterizer
    ├── shapes.py          # Shapely polygon repair, area, IoU, union, Labelme AI-mask decoder
    ├── cluster_ops.py     # scikit-learn DBSCAN & (m - 1)-NN Kneedle elbow finder
    ├── yaml_cfg.py        # python-dotenv + PyYAML loaders
    └── viz.py             # Headless Matplotlib Agg (300 DPI) plots, maps, and dual-panel snippets
```

- **Mission Scope (Offline Evaluation Engine):** Keep `RayCluster` offline-first and GPU-free without PyTorch, CUDA, Ultralytics, Lightly, or external `RayLabel` Python imports. Expose strictly `evaluate` and `compare` via `raycluster.cli`.
- **Typing Discipline (`pyright --strict`):** Always type dynamic `json.loads` / `read_yaml_dict` payloads explicitly with `Any` and `cast(...)` before `isinstance(..., dict | list)` narrowing, and use typed collection literals (`set[str]()`) rather than bare `set()` in conditional expressions so `Unknown` never leaks in strict mode.
- **Format & CRS Fidelity (`io.py`, `_typed/odm.py`, `_typed/raster.py`):**
  - `YOLO` class IDs must follow `data.yaml` / `export_summary.json` ordering rather than alphabetical sorting.
  - COCO prediction arrays (`[{"image_id", "category_id", ...}]`) must resolve `image_id` via `coco_id_to_filename` and auto-detect `0`-based vs `1`-based category IDs when `instances_*.json` is absent.
  - Cache `pyproj.Transformer` instances in `_typed/odm.py` via `functools.lru_cache`; never synthesize lossy `.to_proj4()` strings when `proj.txt` is absent.
  - Keep `load_ortho_backdrop` returning extent `(xmin, xmax, ymin, ymax)` matching Matplotlib `origin="upper"`.
- **Config Validation & Raycasting (`config.py`, `raycaster.py`):**
  - `RayClusterConfig.__post_init__` enforces valid metric/probability bounds fail-fast at construction time (`match_threshold`, grids, positive radii) with precedence `CLI > config.yaml > .env > defaults`.
  - Support `--raycast-mode robust` (default, matching `RayLabel`'s interior-anchored `P60 + 2.5 * sigma_t` cutoff and 1:1 padded-tile mapping) and `--raycast-mode center` (baseline ablation), plus reverse line-of-sight occlusion checking in `project_gt_point_to_split_tiles`.
- **Leakage-Free Calibration & Provenance (`eval2d.py`, `clustering.py`, `pipeline.py`):**
  - Fit `(min_samples, eps_m, conf_threshold)`, `(m - 1)`-NN Kneedle elbow diagnostics, and `c*_2d` strictly on `train` / `val` (Step 1) and freeze parameters for `test` (Step 2).
  - Never evaluate a calibration split as "active" when its prediction file does not exist (avoiding synthetic all-FN calibration failure), and always filter flat shared directories (`preds_dir/*.txt`, `preds_dir/predictions.json`) by each split's known tile stems in `io.py`.
  - Keep `raycluster_version`, `timestamp_utc`, `hyperparameter_grids`, `raycast_telemetry`, and `rmse_error_m` populated in `metrics.json`.
- **Single-Source Documentation & MathJax:** Keep repository docs consolidated in [README.md](README.md) and [AGENTS.md](AGENTS.md) (plus archival `LICENSE`, `CITATION.cff`, `.env.example`, `config.example.yaml`, `.github/workflows/ci.yml`). Write equations in standalone `$$...$$` blocks surrounded by blank lines; never place LaTeX math inside headings or table cells, or multiple subscripted inline math expressions on one line.

---

## 4. Code Quality & Pre-Commit Validation

Before committing or marking any task complete:

1. **Adapter & Hygiene Audit:** Confirm zero `# type: ignore` comments and zero untyped third-party imports (`open3d`, `osgeo.gdal`, `osgeo.ogr`, `osgeo.osr`, `shapely`, `sklearn`, `matplotlib`, `pyproj`, `yaml`, `dotenv`, `scipy`) exist anywhere in `raycluster/` or `tests/` outside `raycluster/_typed/`, and verify no hardcoded personal paths exist in docs or non-guarded test defaults.
2. **Full Local Gate (`pixi run check` with [pixi.toml](pixi.toml)):**
   - `pixi run lint-check` (`ruff check . && ruff format --check .`) — zero errors permitted.
   - `pixi run typecheck` (`pyright` strict across `raycluster/` and `tests/`) — zero errors or warnings permitted.
   - `pixi run test` (`pytest -q`) — 100% passing suite required (synthetic multi-format closed-loop geometric tests, parity regression tests, plus optional real-ODM smoke test when `odm_data_helenenschacht` is present on disk).
3. If `README.md` or CLI options change, keep docstrings, `.env.example`, and `config.example.yaml` synchronized.

---

## 5. Fallacies Audit & Invariant Register (C1–C10)

Every logical, geometric, calibration, I/O, or environment invariant below is covered by automated regression tests and must be preserved across future edits.

| ID | Subsystem | Location | Status |
| :--- | :--- | :--- | :--- |
| **C1** | Analytical 4-Model Distortion, Monotonic Limits & Damped Newton Undistortion | `raycluster/camera.py` | Remediated |
| **C2** | `float64` Midpoint-Centered `Float32` Embree Mesh & Cached `ProjectFrame` | `raycluster/_typed/o3d.py`, `raycluster/_typed/odm.py` | Remediated |
| **C3** | `5x5` Interior-Anchored `P60 + 2.5*sigma_t` Cutoff (Oblique Background Rejection) | `raycluster/raycaster.py` | Remediated |
| **C4** | `1:1` Padded Edge Tile Offset Mapping (`u_cam = x0 + u_tile`, `pad` Mode Parity) | `raycluster/raycaster.py`, `raycluster/io.py` | Remediated |
| **C5** | Reverse Line-of-Sight Occlusion Check on GNSS `FN` Tile Projection | `raycluster/raycaster.py` | Remediated |
| **C6** | Canonical `data.yaml` Class Order & `0`/`1`-Based COCO Category ID Auto-Detection | `raycluster/io.py` | Remediated |
| **C7** | Leakage-Free Step 1 (`train + val`) Calibration, Missing-Split Guard & Flat-Dir Filter | `raycluster/pipeline.py`, `raycluster/io.py`, `raycluster/clustering.py` | Remediated |
| **C8** | `(m - 1)`-NN Kneedle Elbow, Deterministic Greedy Assignment & Dual Distance/IoU Matching | `raycluster/_typed/cluster_ops.py`, `raycluster/clustering.py` | Remediated |
| **C9** | Complete `metrics.json` Provenance, `rmse_error_m`, & Multi-Run `ddof=1` Sample SD | `raycluster/pipeline.py`, `raycluster/metrics.py` | Remediated |
| **C10** | `_typed/` Isolation, `PYTHONNOUSERSITE`, & Zero Windows `opencv` / `gdal.Polygonize` | `raycluster/__init__.py`, `raycluster/_typed/raster.py`, `pixi.toml` | Remediated |
