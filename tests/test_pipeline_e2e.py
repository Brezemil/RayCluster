"""End-to-end pipeline, CLI (evaluate & compare), plots/maps/snippets, and real ODM smoke test."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from raycluster.cli import app
from raycluster.config import load_config
from raycluster.pipeline import run_evaluation_pipeline
from tests.synthetic_survey import build_synthetic_survey, write_synthetic_predictions


def test_full_pipeline_cli_and_outputs(tmp_path: Path) -> None:
    bundle = build_synthetic_survey(tmp_path / "e2e", gt_format="coco")
    preds_dir = write_synthetic_predictions(bundle, tmp_path / "preds_coco", pred_format="coco")
    out_dir_a = tmp_path / "run_a"
    out_dir_b = tmp_path / "run_b"

    # Config via YAML + CLI override + .env
    env_file = tmp_path / ".env"
    env_file.write_text(f"RAYCLUSTER_ODM_DIR={bundle.odm_dir}\n", encoding="utf-8")
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        f"dataset_dir: '{bundle.dataset_dir}'\nmin_samples: [1, 2, 3]\neps_grid: [1.0, 2.0, 3.0]\nconf_grid: [0.15, 0.25, 0.50, 0.70]\nmatch_threshold_grid: [1.0, 2.5, 4.0]\n",
        encoding="utf-8",
    )

    runner = CliRunner()
    res_eval = runner.invoke(
        app,
        [
            "evaluate",
            "--config",
            str(cfg_yaml),
            "--env-file",
            str(env_file),
            "--preds-dir",
            str(preds_dir),
            "--output-dir",
            str(out_dir_a),
            "--model-name",
            "TestNet-A",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output

    # Verify all required artifacts exist & are non-empty
    expected_files = [
        out_dir_a / "metrics.json",
        out_dir_a / "grid_search_results.csv",
        out_dir_a / "per_class_metrics.csv",
        out_dir_a / "exports" / "test_clusters_points.geojson",
        out_dir_a / "exports" / "test_clusters_polygons.geojson",
        out_dir_a / "exports" / "test_cluster_coordinates.csv",
        out_dir_a / "exports" / "detection_density_heatmap.tif",
        out_dir_a / "plots" / "01_2d_vs_3d_comparison.png",
        out_dir_a / "plots" / "02_grid_search_heatmaps.png",
        out_dir_a / "plots" / "03_sensitivity_and_elbow.png",
        out_dir_a / "plots" / "04_f1_and_pr_curves.png",
        out_dir_a / "maps" / "05_test_cluster_map.png",
        out_dir_a / "maps" / "06_test_heatmap_overlay.png",
    ]
    for fp in expected_files:
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing artifact: {fp}"

    # Verify TP, FP, FN verification snippets created under snippets/{TP,FP,FN}/
    assert len(list((out_dir_a / "snippets" / "TP").glob("*.png"))) == 2
    assert len(list((out_dir_a / "snippets" / "FP").glob("*.png"))) == 1
    assert len(list((out_dir_a / "snippets" / "FN").glob("*.png"))) == 1

    # Verify metrics & coordinate CSV contents
    metrics = json.loads((out_dir_a / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epsg"] == 32632
    assert metrics["step2_test_3d"]["opt"]["tp"] == 2
    assert metrics["step2_test_3d"]["opt"]["fp"] == 1
    assert metrics["step2_test_3d"]["opt"]["fn"] == 1
    assert metrics["step2_test_3d"]["opt"]["f1"] == pytest.approx(2.0 * 2.0 / 6.0, abs=1e-4)

    with (out_dir_a / "exports" / "test_cluster_coordinates.csv").open("r", encoding="utf-8") as f:
        coord_rows = list(csv.DictReader(f))
    assert len(coord_rows) == 3  # 2 TP + 1 FP predicted clusters

    # Second run using Labelme predictions + center raycast + iou matching for compare test
    preds_lm = write_synthetic_predictions(bundle, tmp_path / "preds_lm", pred_format="labelme")
    cfg_b = load_config(
        cli_overrides={
            "odm_dir": bundle.odm_dir,
            "dataset_dir": bundle.dataset_dir,
            "preds_dir": preds_lm,
            "output_dir": out_dir_b,
            "raycast_mode": "center",
            "match_mode": "iou",
            "match_threshold": 0.15,
            "eps_grid": [1.5, 2.5],
            "conf_grid": [0.25, 0.50],
            "match_threshold_grid": [0.1, 0.2],
            "max_snippets": 2,
            "model_name": "TestNet-B",
        }
    )
    art_b = run_evaluation_pipeline(cfg_b)
    assert len(art_b.snippet_paths) == 2

    # Test CLI compare command with multiple runs -> sample std (ddof=1)
    cmp_dir = tmp_path / "cmp_out"
    res_cmp = runner.invoke(
        app,
        [
            "compare",
            "--output-dir",
            str(cmp_dir),
            "--run",
            f"ModelGroup={out_dir_a}",
            "--run",
            f"ModelGroup={out_dir_b}",
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert (cmp_dir / "comparison_chart.png").is_file()
    cmp_rows = json.loads((cmp_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    assert len(cmp_rows) == 1 and cmp_rows[0]["n_runs"] == 2
    f1_a = float(metrics["step2_test_3d"]["opt"]["f1"])
    f1_b = float(
        json.loads((out_dir_b / "metrics.json").read_text(encoding="utf-8"))["step2_test_3d"][
            "opt"
        ]["f1"]
    )
    expected_std = float(np.std([f1_a, f1_b], ddof=1))
    assert cmp_rows[0]["test_3d_f1_std"] == pytest.approx(expected_std, abs=1e-5)


REAL_ODM_DIR = Path(r"C:\Users\emilb\Documents\GitHub\__data\odm_data_helenenschacht")


@pytest.mark.skipif(
    not REAL_ODM_DIR.is_dir(), reason="Real ODM benchmark dataset not present on disk."
)
def test_real_odm_helenenschacht_loader() -> None:
    from raycluster._typed.o3d import MeshScene
    from raycluster._typed.odm import load_reconstruction, resolve_odm_paths

    paths = resolve_odm_paths(REAL_ODM_DIR)
    assert paths.reconstruction_path.is_file()
    assert paths.mesh_path.is_file()
    recon = load_reconstruction(paths.reconstruction_path, ortho_path=paths.ortho_path)
    scene = MeshScene(paths.mesh_path)
    assert len(recon.views) > 0
    assert recon.project_frame.epsg is not None
    # Cast center ray from first camera view and verify finite terrain hit
    first_view = next(iter(recon.views.values()))
    center_px = np.array([[first_view.width * 0.5, first_view.height * 0.5]], dtype=np.float64)
    origins, dirs = first_view.pixel_rays(center_px)
    depths = scene.cast_rays(origins, dirs)
    assert bool(np.isfinite(depths[0]) and depths[0] > 0.0)
