# RayCluster

[![CI](https://github.com/Brezemil/RayCluster/actions/workflows/ci.yml/badge.svg)](https://github.com/Brezemil/RayCluster/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Type Checked: Pyright Strict](https://img.shields.io/badge/pyright-strict-green.svg)](https://github.com/microsoft/pyright)

**Turn overlapping 2D drone detections into deduplicated 3D object metrics, maps, and QGIS exports.**

In tiled UAV surveys, one physical object often appears across many overlapping photos and slice edges — so 2D metrics double-count duplicates and penalize border noise. **RayCluster** projects offline 2D predictions from **any detector or segmentor** onto an **OpenDroneMap (ODM)** or **Agisoft Metashape** 3D mesh, clusters sightings in UTM space with DBSCAN, tunes hyperparameters strictly on `train + val`, and runs a frozen **2D vs. 3D** evaluation on `test` — with no GPU, PyTorch, or Ultralytics required.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Inputs<br/>ODM or Metashape Project<br/>+ RayLabel Dataset + Predictions"] --> B["3D Raycasting<br/>Tile-to-Camera Embree Cast<br/>(robust or center mode)"]
    B --> C["Step 1: Calibrate<br/>train + val Grid Search<br/>(ms, eps, conf, 2D c*)"]
    C --> D["Step 2: Evaluate<br/>Frozen test Split<br/>(2D AP/mAP vs 3D P/R/F1/RMSE)"]
    D --> E["Outputs<br/>Plots, Maps, GeoJSON,<br/>GeoTIFF & TP/FP/FN Snippets"]
```

---

## Quickstart

```bash
git clone https://github.com/Brezemil/RayCluster.git
cd RayCluster
pixi install
pixi run check
```

Evaluate a single model against an **ODM** or **Agisoft Metashape** project (`--project-dir` and `--odm-dir` are aliases):

```bash
pixi run raycluster evaluate \
  --project-dir path/to/odm_or_metashape_project \
  --dataset-dir path/to/raylabel_export \
  --preds-dir path/to/predictions \
  --output-dir results/yolo12s_run \
  --model-name "YOLO12s"
```

Or pass Metashape files directly without `--project-dir`:

```bash
pixi run raycluster evaluate \
  --reconstruction-path path/to/cameras_33n.xml \
  --mesh-path path/to/model.obj \
  --dataset-dir path/to/raylabel_export \
  --preds-dir path/to/predictions \
  --match-mode iou --match-threshold 0.30
```

Aggregate multiple models or random seeds (`mean +/- std`, `ddof=1`):

```bash
pixi run raycluster compare \
  --output-dir comparison_results \
  --run "YOLO12s=results/yolo12s_s0" \
  --run "YOLO12s=results/yolo12s_s1" \
  --run "RTDETR=results/rtdetr_s0"
```

---

## Supported Inputs

| Input | Supported Formats | Key Behavior |
| :--- | :--- | :--- |
| **ODM / Metashape Project** | **ODM:** `opensfm/reconstruction.json`, `odm_mesh.ply` (or `odm_25dmesh.ply`), `coords.txt`/`proj.txt`, `odm_orthophoto.tif`. **Metashape:** unique `*.xml`, `*.obj`/`*.ply`, optional `*.tif` | `.obj` parsed in `float64`; full Brown-Conrady (`k1`–`k4`, `b1`/`b2`, swapped `p1`/`p2`) and fisheye parity; supports `--crs` and `--mesh-offset`. |
| **`RayLabel` Dataset (`--dataset-dir`)** | COCO (`instances_*.json`), YOLO (`labels/*/*.txt` + `data.yaml`), Labelme (polygon, rect, base64 mask), `footprints.geojson`, `export_summary.json` | Keeps canonical `data.yaml` class order; groups unlinked multi-tile GT via `DBSCAN(gt_cluster_eps_m, min_samples=1)`. |
| **Offline Predictions (`--preds-dir`)** | COCO JSON results array/dict, YOLO `.txt` (bbox, bbox+conf, OBB, seg), Labelme `.json`, CSV | Supports split folders, explicit `--pred-{train,val,test}`, or flat shared dirs filtered per split. Auto-detects `0`- vs `1`-based COCO IDs. |
| **External GNSS GT (`--gt-geojson`)** | GeoJSON `Point` or `Polygon` (WGS84 or projected UTM) | Converts WGS84 to project UTM and back-projects missed `FN` points onto tiles for inspection snippets. |

---

## How Calibration & Matching Work

- **Two raycasting modes (`--raycast-mode`):** `robust` (default, matching `RayLabel`) samples an inset 5×5 interior core plus a 10 px perimeter ring and rejects background terrain spillover with a one-sided foreground depth cutoff; `center` casts a single center ray as a baseline ablation.
- **Leakage-free tuning:** Step 1 grid-searches `(min_samples, eps_m, conf_threshold)`, `(m - 1)`-NN Kneedle elbow, and 2D `c*` strictly on available `train`/`val` splits (never treating missing splits as all-FN), then freezes them for Step 2 `test`.
- **Dual 3D matching (`--match-mode`):** Matches predicted clusters 1-to-1 greedily per class against 3D ground truth by horizontal centroid distance (`distance`, default `2.5 m`) or 3D footprint overlap (`iou`, default `0.30`).
- **Deterministic provenance:** Stable sort keys make runs bit-identical, and every `metrics.json` archives package version, UTC timestamp, `reconstruction_backend`, grids, EPSG, RMSE, and per-split raycast miss telemetry.

$$
F_1 = \frac{2 \cdot \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}, \qquad \mathrm{RMSE} = \sqrt{\frac{1}{M} \sum_{i=1}^{M} d_i^2}
$$

---

## Configuration & Outputs

Precedence is **CLI Flags > `config.yaml` > `.env` > Built-in Defaults**. Templates are provided in [.env.example](.env.example) and [config.example.yaml](config.example.yaml) (both local files are gitignored). Run `pixi run raycluster evaluate --help` for the full flag list (including `--eps-grid`, `--conf-grid`, `--min-samples`, `--std-conf`, `--max-snippets`, `--crs`, and `--mesh-offset`).

```text
results/
├── metrics.json                         # Provenance, calibration, 2D/3D metrics & RMSE
├── grid_search_results.csv              # Full train+val (min_samples, eps_m, conf) table
├── per_class_metrics.csv                # Side-by-side 2D AP/F1 vs 3D P/R/F1/RMSE
├── exports/
│   ├── test_clusters_{points,polygons}.geojson  # WGS84 QGIS layers (TP/FP/FN)
│   ├── test_cluster_coordinates.csv             # UTM Easting/Northing + WGS84 Lon/Lat
│   └── detection_density_heatmap.tif            # Int32 GeoTIFF overlap count raster
├── plots/01..04_*.png                   # 2D vs 3D bars, heatmaps, elbow/sensitivity, PR/F1
├── maps/05..06_*.png                    # Full orthophoto cluster map & heatmap overlay
└── snippets/{TP,FP,FN}/*.png            # Dual-panel orthophoto crop + contributing tiles
```

---

## Development & Citation

```bash
pixi run check    # ruff check, ruff format --check, pyright (strict), pytest -q
```

`pixi run test` runs an end-to-end synthetic ODM + `RayLabel` closed-loop benchmark (plus Metashape, distortion, padding, and GIS export tests) with no external data required. See [AGENTS.md](AGENTS.md) for architecture invariants and `_typed/` isolation rules.

Released under the [MIT License](LICENSE). If you use RayCluster in research, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{brezovsky2026raycluster,
  author  = {Brezovsky, Emil},
  title   = {RayCluster: Geospatial 3D Raycasting, DBSCAN Spatial Clustering, and 2D-vs-3D Evaluation Suite},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Brezemil/RayCluster},
  license = {MIT}
}
```
