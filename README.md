# RayCluster

> **Geospatial 3D raycasting, DBSCAN spatial clustering, and 2D-vs-3D evaluation suite for OpenDroneMap (ODM) reconstructions and `RayLabel` datasets.**

In tiled drone photogrammetry workflows, a single physical object frequently spans multiple overlapping flight lines, camera viewpoints, and slice borders — causing standard 2D image-space metrics to double-count duplicates and over-penalize boundary noise. **RayCluster** projects offline 2D predictions from **any object detector or segmentor** onto your ODM 3D surface mesh, consolidates detections in metric UTM coordinates with DBSCAN, calibrates hyperparameters strictly on `train + val`, and produces an impartial **2D slice vs. 3D object** evaluation on `test` complete with publication plots, orthophoto maps, GIS exports, and verification snippets.

---

## Key Capabilities

- **Model-Agnostic Offline Ingestion**: Works out of the box with pre-computed outputs from YOLO (`bbox`, `seg`, 8-coord `OBB`), RT-DETR, Lightly / Mask R-CNN, Labelme, or CSV tables — no GPU, PyTorch, or Ultralytics runtime dependencies required.
- **Full `RayLabel` & ODM Parity**: Directly reads `RayLabel` exports (`COCO`, `YOLO` + `data.yaml`, `Labelme`, `footprints.geojson`, `export_summary.json`) alongside ODM `opensfm/reconstruction.json`, `odm_meshing/odm_mesh.ply`, `odm_orthophoto/odm_orthophoto.tif`, and `odm_georeferencing/coords.txt` / `proj.txt`.
- **Leakage-Free Two-Stage Calibration**: Jointly grid-searches DBSCAN `(min_samples, eps_m, conf_threshold)` and 2D `c*` strictly on `train + val`, then freezes parameters before evaluating `test`.
- **Distortion-Aware & Single-Ray Modes**: Supports multi-ray perimeter + interior grid casting with MAD foreground depth filtering (`robust`, default) or fast single center-ray casting (`center`).
- **Dual 3D Matching Criteria**: Evaluates `test` clusters against 3D ground truth by either horizontal Euclidean centroid distance (`--match-mode distance`) or 3D footprint Intersection-over-Union (`--match-mode iou`), plus adaptable threshold sensitivity sweeps.
- **Publication-Ready Visual & GIS Outputs**: Generates comparison charts, grid-search heatmaps, k-NN elbow plots, PR/F1 curves, orthophoto cluster maps, GDAL GeoTIFF heatmaps, QGIS GeoJSONs, UTM/WGS84 coordinate tables, dual-panel `TP`/`FP`/`FN` snippets, and multi-model `mean +/- std` comparisons.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Step 0: Inputs<br/>ODM Project + RayLabel Dataset<br/>+ Offline Model Predictions"] --> B["Tile-to-Camera Mapping<br/>(TileOrigin x0,y0 + Intrinsics)"]
    B --> C["Open3D Embree Raycaster<br/>(Robust MAD Median or Center)"]
    C --> D["Step 1: Train+Val Calibration<br/>(Grid Search ms 1..3 x eps x conf,<br/>2D c* Calibration, k-NN Elbow)"]
    D --> E["Step 2: Frozen Test Evaluation<br/>(2D AP/mAP vs 3D Opt / 2D-c* / Std,<br/>Distance or 3D IoU Matching)"]
    E --> F["Step 3: Plots, GIS & Snippets<br/>(QGIS GeoJSON, CSV, GeoTIFF,<br/>01..06 Visuals, TP/FP/FN Crops)"]
```

---

## Mathematical Formulation

### 1. Tile-to-Camera Back-Projection

Each cropped slice coordinate `(u_tile, v_tile)` with crop origin `(x0, y0)` maps to continuous full-frame parent ODM camera pixels:

$$
u_{\mathrm{cam}} = x_0 + u_{\mathrm{tile}} \cdot \frac{w_{\mathrm{read}}}{w_{\mathrm{out}}}, \qquad v_{\mathrm{cam}} = y_0 + v_{\mathrm{tile}} \cdot \frac{h_{\mathrm{read}}}{h_{\mathrm{out}}}
$$

Using the parent view's calibrated lens distortion model (`perspective`, `simple_radial`, `brown`, or `fisheye`) and pose `(R, t)`, `TileRaycaster` traces rays against an origin-centered Embree triangle mesh. In `robust` mode, outliers behind foreground relief are filtered via Median Absolute Deviation (`MAD`) around the median ray depth before aggregating the median 3D centroid and repairing/unioning projected UTM polygons.

### 2. Per-Class Spatial Clustering, Assignment & Batch Aggregation

Predictions passing `confidence >= c` are clustered independently per class in projected UTM coordinates using `DBSCAN(eps_m, min_samples)`. Each cluster aggregates overlapping views into a mean centroid and unified footprint polygon, then matches 1-to-1 greedily per class against 3D ground truth by either Euclidean centroid distance (`d <= match_threshold`) or 3D footprint overlap (`IoU >= match_threshold`). Model precision, recall, F1 score, and multi-seed sample standard deviation follow:

$$
F_1 = \frac{2 \cdot \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}, \qquad s = \sqrt{\frac{1}{N - 1} \sum_{i=1}^{N} (x_i - \bar{x})^2}
$$

---

## Installation & Configuration

`RayCluster` manages its environment via [`pixi`](https://pixi.sh/) with `conda-forge` binaries (`open3d`, `gdal`, `libgdal-core`, `pyproj`, `shapely`, `scikit-learn`, `scipy`, `matplotlib-base`, `typer`, `rich`). On Windows, `opencv` is intentionally omitted to avoid Qt/GDAL DLL conflicts; raster masks are polygonized cleanly via `gdal.Polygonize`.

```powershell
git clone <your-raycluster-url> RayCluster
cd RayCluster
pixi install
pixi run check
```

### Configuration Precedence (`.env`, `config.yaml`, CLI)

Create optional `.env` and/or `config.yaml` files from the committed templates ([.env.example](file:///C:/Users/emilb/Documents/GitHub/RayCluster/.env.example) and [config.example.yaml](file:///C:/Users/emilb/Documents/GitHub/RayCluster/config.example.yaml); both `.env` and `config.yaml` are gitignored):

**CLI Flags > `config.yaml` > `.env` > Built-in Defaults**

| `.env` Key | Maps to Config Field | Purpose |
| :--- | :--- | :--- |
| `RAYCLUSTER_ODM_DIR` | `odm_dir` | Default OpenDroneMap workspace path |
| `RAYCLUSTER_DATASET_DIR` | `dataset_dir` | Default `RayLabel` dataset root path |
| `RAYCLUSTER_PREDS_DIR` | `preds_dir` | Default offline predictions root |
| `RAYCLUSTER_OUTPUT_DIR` | `output_dir` | Default output artifact folder |
| `RAYCLUSTER_API_KEY` | — | Optional external service key (reserved) |

---

## Input Compatibility Matrix

| Input Category | Supported Formats & Layouts | Notes & Auto-Detection |
| :--- | :--- | :--- |
| **ODM Project (`--odm-dir`)** | `opensfm/reconstruction.json` (or `reconstruction.json`, `sparse/0/reconstruction.json`), `odm_meshing/odm_mesh.ply` (or `odm_25dmesh.ply`), `odm_orthophoto/odm_orthophoto.tif`, `odm_georeferencing/coords.txt` / `proj.txt` | Supports individual overrides via `--mesh-path`, `--reconstruction-path`, `--ortho-path`, `--images-dir`. |
| **`RayLabel` Dataset (`--dataset-dir`)** | **COCO** (`annotations/instances_*.json`), **YOLO** (`labels/*/*.txt` + `data.yaml`), **Labelme** (`images/*/*.json` with `polygon`, `rectangle`, base64 `mask`), `footprints.geojson` (`object_3d`), `export_summary.json`, `slice_metadata.json` | Preserves canonical `data.yaml` class IDs; maps COCO integer `image_id` -> `file_name`; groups multi-tile unlinked GT boxes with `DBSCAN(gt_cluster_eps_m, min_samples=1)` unless `link_id` or `footprints.geojson` provides 3D IDs. |
| **Offline Predictions (`--preds-dir`)** | **COCO JSON** results array `[{"image_id", "category_id", "bbox", "score"}]` or dict; **YOLO `.txt`** (`4`-col bbox, `5`-col bbox+conf, `8`/`9`-col OBB polygon, `>=6` seg polygon); **Labelme `.json`**; **CSV** | Accepts split-scoped folders (`labels/{train,val,test}`, `predictions_{split}.json`), explicit `--pred-train`/`--pred-val`/`--pred-test`, OR **flat shared dirs/files** (`preds_dir/*.txt`, `preds_dir/labels/*.txt`, `preds_dir/predictions.json`) automatically filtered per split without leakage. Auto-detects `0`- vs `1`-based COCO `category_id`. |
| **External GNSS GT (`--gt-geojson`)** | GeoJSON `Point` or `Polygon` features (WGS84 lon/lat or projected UTM meters) | Automatically converts WGS84 into project UTM, attaches matching tile raycasts, and projects missed `FN` points onto overlapping native tiles for snippets. |

---

## CLI Usage

### 1. Single-Model Evaluation (`raycluster evaluate`)

```powershell
pixi run raycluster evaluate `
  --odm-dir path/to/odm_project `
  --dataset-dir path/to/raylabel_export `
  --preds-dir path/to/predictions `
  --output-dir results/yolo12s_run `
  --model-name "YOLO12s"
```

Example with 3D footprint IoU matching and external GNSS test ground truth:

```powershell
pixi run raycluster evaluate `
  --config config.yaml `
  --preds-dir path/to/flat_yolo_labels `
  --pred-format yolo `
  --gt-geojson path/to/field_gnss.geojson `
  --match-mode iou `
  --match-threshold 0.30 `
  --raycast-mode robust
```

| CLI Flag | Default | Description |
| :--- | :--- | :--- |
| `--odm-dir` | `None` | Root OpenDroneMap project folder |
| `--dataset-dir` | `None` | Root `RayLabel` exported dataset folder |
| `--preds-dir` | `None` | Predictions root folder or shared flat directory |
| `--output-dir`, `-o` | `results` | Destination directory for all evaluation artifacts |
| `--config`, `-c` | `config.yaml` (if present) | Optional YAML configuration file |
| `--env-file` | `.env` (if present) | Optional `.env` environment file |
| `--pred-train`, `--pred-val`, `--pred-test` | `None` | Explicit prediction file/folder overrides per split |
| `--gt-geojson` | `None` | External field GNSS Point/Polygon GeoJSON override |
| `--gt-format` | `auto` | Force GT parser: `auto`, `coco`, `yolo`, `labelme` |
| `--pred-format` | `auto` | Force prediction parser: `auto`, `coco`, `yolo`, `labelme`, `csv` |
| `--raycast-mode` | `robust` | `robust` (multi-ray MAD median) or `center` (single center ray) |
| `--match-mode` | `distance` | 3D assignment mode: `distance` (meters) or `iou` (3D footprint IoU) |
| `--match-threshold` | `2.5` (`distance`) / `0.3` (`iou`) | Primary 3D match threshold |
| `--gt-cluster-eps` | `1.5` | DBSCAN radius (m) grouping unlinked 2D GT detections into 3D objects |
| `--min-samples` | `1,2,3` | Comma-separated `min_samples` candidates evaluated on `train+val` |
| `--eps-grid` | `0.5..5.0` (0.5 step) | Comma-separated DBSCAN `eps` values in meters |
| `--conf-grid` | `0.10..0.90` (0.05 step) | Comma-separated confidence threshold grid |
| `--match-threshold-grid` | `1.0,1.5,2.0,2.5,3.0,4.0,5.0` | Adaptable match thresholds for sensitivity heatmaps & curves |
| `--std-conf` | `0.25` | Fixed confidence baseline benchmarked against `2D c*` and `3D (eps*, conf*)` |
| `--max-snippets` | `None` (all) | Cap number of generated `TP`/`FP`/`FN` dual-panel snippets |
| `--snippet-margin` | `8.0` | Half-width UTM crop margin in meters per snippet |
| `--heatmap-pixel-size` | `0.5` | Pixel size (m) of exported GeoTIFF overlap heatmap |
| `--model-name` | `model` | Label shown on charts and summary tables |

### 2. Multi-Model & Multi-Seed Comparison (`raycluster compare`)

Aggregates multiple evaluated `metrics.json` directories with `mean +/- std` (`ddof=1`):

```powershell
pixi run raycluster compare `
  --output-dir comparison_results `
  --run "YOLO12s=results/yolo12s_s0" `
  --run "YOLO12s=results/yolo12s_s1" `
  --run "RTDETR=results/rtdetr_s0" `
  --run "RTDETR=results/rtdetr_s1"
```

---

## Generated Output Structure

```text
results/
├── metrics.json                              # Complete Step 1 calibration + Step 2 2D & 3D telemetry
├── grid_search_results.csv                   # Full (min_samples, eps_m, conf) train+val grid table
├── per_class_metrics.csv                     # Side-by-side 2D AP/F1 vs 3D Precision/Recall/F1/Error per class
├── exports/
│   ├── test_clusters_points.geojson          # WGS84 Point layer (TP/FP predictions + TP/FN GT) for QGIS
│   ├── test_clusters_polygons.geojson        # WGS84 footprint Polygon layer for QGIS
│   ├── test_cluster_coordinates.csv          # Tabular UTM Easting/Northing + WGS84 Lon/Lat coordinate list
│   └── detection_density_heatmap.tif         # Georeferenced Int32 GeoTIFF overlap count raster
├── plots/
│   ├── 01_2d_vs_3d_comparison.png            # 2D (c*, std) vs 3D (Opt, 2D-c*, Std) bars + AP/error summary
│   ├── 02_grid_search_heatmaps.png           # (eps x conf) F1 per min_samples + (eps x match_threshold)
│   ├── 03_sensitivity_and_elbow.png          # Unsupervised k-NN elbow + eps & match-threshold sensitivity
│   └── 04_f1_and_pr_curves.png               # 2D vs 3D (ms 1..3) F1-vs-Confidence & PR operating curves
├── maps/
│   ├── 05_test_cluster_map.png               # Full orthophoto UTM map with TP/FP/FN polygons, IDs, scale bar
│   └── 06_test_heatmap_overlay.png           # Detection footprint overlap heatmap overlaid on orthophoto
└── snippets/
    ├── TP/<cluster_id>.png                   # Orthophoto crop (eps/match circles, rays, sightlines) + <=4 tiles
    ├── FP/<cluster_id>.png
    └── FN/<gt_id>.png
```

---

## Development & Verification

```powershell
pixi run check       # Runs ruff check, ruff format --check, pyright (strict), and pytest -q
pixi run lint        # Auto-fixes lints and formats with Ruff
pixi run typecheck   # Strict Pyright across raycluster/ and tests/
pixi run test        # Headless pytest suite
```

See [AGENTS.md](file:///C:/Users/emilb/Documents/GitHub/RayCluster/AGENTS.md) for architecture invariants and the untyped third-party adapter boundary rules.
