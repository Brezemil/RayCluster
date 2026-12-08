# RayCluster

Standalone, strictly typed geospatial **3D raycasting + DBSCAN spatial clustering & 2D-vs-3D evaluation** pipeline built for **OpenDroneMap (ODM)** reconstructions and **`RayLabel`** exported datasets.

---

## Overview

In tiled drone photogrammetry workflows, a single physical ground feature often appears near tile borders or across overlapping flight lines and oblique camera views, inflating raw 2D slice false-positive and duplicate counts. `RayCluster` projects offline 2D detections back through calibrated OpenSfM camera models onto the ODM 3D triangle mesh, clusters multi-view intersections in projected UTM metric space with DBSCAN, calibrates hyperparameters strictly on `train + val`, and delivers an apples-to-apples **2D slice vs. 3D clustered** benchmark on `test` alongside GIS exports, diagnostic plots, and verification snippets.

```mermaid
flowchart LR
    A["ODM Project<br/>(reconstruction.json, odm_mesh.ply,<br/>odm_orthophoto.tif, coords.txt)"] --> C["TileRaycaster<br/>(Robust MAD Multi-Ray or Center)"]
    B["RayLabel Dataset + Predictions<br/>(COCO JSON, YOLO txt, Labelme JSON,<br/>CSV, footprints.geojson)"] --> C
    C --> D["UTM 3D Raycasts<br/>(Centroids + Repaired Polygons)"]
    D --> E["Step 1: Train+Val Calibration<br/>(Grid Search eps x conf x min_samples,<br/>2D c* Calibration, k-NN Elbow)"]
    E --> F["Step 2: Frozen Test Evaluation<br/>(2D AP/mAP vs 3D Opt / 2D-c* / Std,<br/>Distance or 3D IoU Matching)"]
    F --> G["Step 3: Exports & Visuals<br/>(QGIS GeoJSON, CSV, GeoTIFF Heatmap,<br/>Plots, Full Maps, TP/FP/FN Snippets)"]
```

---

## Mathematical Formulation

### 1. Tile-to-Camera Back-Projection & Robust Raycasting

Every slice pixel coordinate $(u_{\text{tile}}, v_{\text{tile}})$ inside a `RayLabel` tile cropped at $(x_0, y_0)$ maps into full parent ODM camera coordinates $(u_{\text{cam}}, v_{\text{cam}})$:

$$
u_{\text{cam}} = x_0 + u_{\text{tile}} \cdot \frac{w_{\text{read}}}{w_{\text{out}}}, \qquad v_{\text{cam}} = y_0 + v_{\text{tile}} \cdot \frac{h_{\text{read}}}{h_{\text{out}}}
$$

Using the parent camera's calibrated distortion model (`perspective`, `simple_radial`, `brown`, or `fisheye`) and pose $(R, \mathbf{t})$, `TileRaycaster` traces a densified boundary ring plus interior grid through an Open3D Embree BVH scene (`robust` mode, filtering far background misses by Median Absolute Deviation around median depth) or casts a single center ray (`center` mode).

### 2. Per-Class Spatial Clustering & Bipartite Matching

Filtered predictions (`conf >= c`) are clustered independently per class in UTM Easting/Northing meters via `DBSCAN(eps_m, min_samples)`. Clusters are matched 1-to-1 greedily per class against 3D ground truth objects either by horizontal Euclidean distance (`--match-mode distance`, `d <= match_threshold`) or by 3D footprint Intersection-over-Union (`--match-mode iou`, `IoU >= match_threshold`):

$$
F_1 = \frac{2 \cdot \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}, \qquad s = \sqrt{\frac{1}{N - 1} \sum_{i=1}^{N} (x_i - \bar{x})^2}
$$

---

## Installation & Quick Start

`RayCluster` uses [`pixi`](https://pixi.sh/) with `conda-forge` geospatial binaries (`open3d`, `gdal`, `pyproj`, `shapely`, `scikit-learn`, `scipy`, `matplotlib-base`, `typer`, `rich`) and intentionally omits `opencv` on Windows to avoid Qt/GDAL DLL conflicts.

```powershell
git clone <your-raycluster-url> RayCluster
cd RayCluster
pixi install
pixi run check
```

### Configuration & `.env` Keys

Copy `.env.example` to `.env` or `config.example.yaml` to `config.yaml` (both gitignored). Configuration priority follows:

**CLI flags > `config.yaml` > `.env` > built-in defaults**

Available `.env` variables:

- `RAYCLUSTER_ODM_DIR` — Default OpenDroneMap project path
- `RAYCLUSTER_DATASET_DIR` — Default `RayLabel` dataset path
- `RAYCLUSTER_PREDS_DIR` — Default predictions folder
- `RAYCLUSTER_OUTPUT_DIR` — Default output artifact directory
- `RAYCLUSTER_API_KEY` — Optional external service key (reserved)

---

## Supported Formats

| Source | Supported Formats & Layout | Auto-Detection Details |
| :--- | :--- | :--- |
| **ODM Project (`--odm-dir`)** | `opensfm/reconstruction.json`, `odm_meshing/odm_mesh.ply` (or `odm_25dmesh.ply`), `odm_orthophoto/odm_orthophoto.tif`, `odm_georeferencing/coords.txt` / `proj.txt` | All four paths can also be overridden individually (`--mesh-path`, `--reconstruction-path`, `--ortho-path`, `--images-dir`). |
| **Dataset Ground Truth (`--dataset-dir`)** | `RayLabel` COCO (`annotations/instances_*.json` + `tile`/`source_image`), YOLO (`labels/*/*.txt` + `data.yaml`, bbox or polygon segmentation), Labelme (`images/*/*.json` with `polygon`, `rectangle`, or base64 `mask`), `footprints.geojson` (`object_3d`), `export_summary.json`, `slice_metadata.json` | Preserves canonical `data.yaml` / category ID order; groups multi-tile unlinked GT detections with `DBSCAN(gt_cluster_eps_m, min_samples=1)` unless `link_id` or `footprints.geojson` / `--gt-geojson` provides 3D GT directly. |
| **Offline Predictions (`--preds-dir` / `--pred-*`)** | COCO prediction results array `[{"image_id", "category_id", "bbox", "score"}]` & COCO dict, YOLO `.txt` (4-col bbox, 5-col bbox+conf, even/odd polygon+conf), Labelme `.json`, CSV (`tile_filename`/`filename`, `class_name`, `confidence`, `xmin/ymin/xmax/ymax` or `xc/yc/w/h` or `polygon`) | Supports root `--preds-dir` containing `train`/`val`/`test` artifacts or explicit `--pred-train`, `--pred-val`, and `--pred-test` overrides. |

---

## CLI Reference

### 1. Single-Model Evaluation (`raycluster evaluate`)

```powershell
pixi run raycluster evaluate `
  --odm-dir path/to/odm_project `
  --dataset-dir path/to/raylabel_export `
  --preds-dir path/to/predictions `
  --output-dir results/run_yolo12s `
  --model-name "YOLO12s"
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--odm-dir` | `None` | Root OpenDroneMap project directory |
| `--dataset-dir` | `None` | Root `RayLabel` exported dataset directory |
| `--preds-dir` | `None` | Predictions root folder (auto-discovers split files) |
| `--output-dir`, `-o` | `results` | Destination directory for outputs, plots, maps, and snippets |
| `--config`, `-c` | `config.yaml` (if present) | Path to YAML configuration file |
| `--env-file` | `.env` (if present) | Path to `.env` environment file |
| `--pred-train`, `--pred-val`, `--pred-test` | `None` | Explicit split-specific prediction file or directory overrides |
| `--gt-geojson` | `None` | Optional external GNSS/QGIS Point or Polygon GeoJSON GT (WGS84 or UTM) |
| `--gt-format` | `auto` | Force GT parser: `auto`, `coco`, `yolo`, or `labelme` |
| `--pred-format` | `auto` | Force prediction parser: `auto`, `coco`, `yolo`, `labelme`, or `csv` |
| `--raycast-mode` | `robust` | `robust` (distortion-aware multi-ray + MAD median) or `center` (single center ray) |
| `--match-mode` | `distance` | 3D assignment criterion: `distance` (meters) or `iou` (3D footprint IoU) |
| `--match-threshold` | `2.5` (`distance`) / `0.3` (`iou`) | Primary matching acceptance cutoff |
| `--gt-cluster-eps` | `1.5` | DBSCAN radius (m) grouping unlinked multi-tile 2D GT detections into 3D GT |
| `--min-samples` | `1,2,3` | Comma-separated DBSCAN `min_samples` candidates tested on `train+val` |
| `--eps-grid` | `0.5..5.0` (0.5 step) | Comma-separated DBSCAN `eps` values in meters |
| `--conf-grid` | `0.10..0.90` (0.05 step) | Comma-separated confidence thresholds |
| `--match-threshold-grid` | `1.0,1.5,2.0,2.5,3.0,4.0,5.0` | Adaptable match thresholds evaluated for sensitivity heatmaps & curves |
| `--std-conf` | `0.25` | Standard fixed confidence baseline compared against `2D c*` and `3D (eps*, conf*)` |
| `--max-snippets` | `None` (all) | Maximum number of dual-panel verification snippets generated |
| `--snippet-margin` | `8.0` | Half-width UTM crop margin in meters around each snippet |
| `--heatmap-pixel-size` | `0.5` | GeoTIFF heatmap spatial resolution in meters/pixel |
| `--model-name` | `model` | Label used in charts and reports |

### 2. Multi-Model / Multi-Seed Comparison (`raycluster compare`)

Aggregates multiple evaluated `output_dir/metrics.json` directories by model group with `mean +/- std` (`ddof=1`):

```powershell
pixi run raycluster compare `
  --output-dir comparison_results `
  --run "YOLO12s=results/yolo12s_seed0" `
  --run "YOLO12s=results/yolo12s_seed1" `
  --run "RTDETR=results/rtdetr_seed0" `
  --run "RTDETR=results/rtdetr_seed1"
```

Alternatively pass `--batch-yaml batch.yaml` mapping model group names to lists of run directories.

---

## Output Tree

```text
results/
├── metrics.json                              # Full Step 1 + Step 2 2D & 3D telemetry (all operating points)
├── grid_search_results.csv                   # Complete (min_samples, eps_m, conf) train+val sweep table
├── per_class_metrics.csv                     # Per-class 2D AP / F1 vs 3D Precision / Recall / F1 / Error
├── exports/
│   ├── test_clusters_points.geojson          # WGS84 Point features (TP/FP Pred + TP/FN GT) for QGIS
│   ├── test_clusters_polygons.geojson        # WGS84 Footprint Polygon features for QGIS
│   ├── test_cluster_coordinates.csv          # Tabular UTM Easting/Northing + WGS84 Lon/Lat coordinate list
│   └── detection_density_heatmap.tif         # Georeferenced Int32 GeoTIFF detection overlap density raster
├── plots/
│   ├── 01_2d_vs_3d_comparison.png            # 2D vs 3D (Opt, 2D-c*, Std) grouped comparison + summary panel
│   ├── 02_grid_search_heatmaps.png           # eps x conf heatmaps per min_samples + eps x match_threshold
│   ├── 03_sensitivity_and_elbow.png          # k-NN distance elbow + eps & match-threshold sensitivity curves
│   └── 04_f1_and_pr_curves.png               # F1-vs-Confidence calibration & Precision-Recall curves
├── maps/
│   ├── 05_test_cluster_map.png               # Full orthophoto UTM map with TP/FP/FN polygons, IDs, scale bar
│   └── 06_test_heatmap_overlay.png           # Detection footprint density heatmap overlaid on orthophoto
└── snippets/
    ├── TP/<cluster_id>.png                   # Orthophoto crop (eps/match circles, rays, sightlines) + <=4 tiles
    ├── FP/<cluster_id>.png
    └── FN/<gt_id>.png
```

---

## Development & Verification

Run the unified quality gate before committing changes:

```powershell
pixi run check
```

Individual tasks:

- `pixi run lint` — Auto-fix and format with Ruff
- `pixi run lint-check` — Verify Ruff lint and formatting without edits
- `pixi run typecheck` — Run strict `pyright` across `raycluster/` and `tests/`
- `pixi run test` — Run headless `pytest -q` suite
