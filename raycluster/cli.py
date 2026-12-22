"""Modern Typer CLI for RayCluster single-model evaluation and multi-model comparison."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.table import Table

from raycluster._typed.yaml_cfg import read_yaml_dict
from raycluster.config import GTFormat, MatchMode, PredFormat, RaycastMode, load_config
from raycluster.pipeline import EvaluationArtifacts, run_batch_comparison, run_evaluation_pipeline

app = typer.Typer(
    name="raycluster",
    help="Geospatial 3D raycasting + DBSCAN spatial clustering & 2D-vs-3D evaluation for ODM & RayLabel.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _parse_float_csv(raw: str | None) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_int_csv(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _print_summary(art: EvaluationArtifacts) -> None:
    table = Table(title="RayCluster Evaluation Summary (2D Slice vs 3D DBSCAN)")
    table.add_column("Operating Point", style="bold cyan")
    table.add_column("Conf", justify="right")
    table.add_column("eps / ms", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1 Score", justify="right", style="bold green")
    table.add_column("Mean Err (m)", justify="right")

    p2d_c = art.eval_2d_test.best_point
    table.add_row(
        f"2D Slice (c*={art.eval_2d_test.c_star_2d:.2f})",
        f"{p2d_c.conf_threshold:.2f}",
        "—",
        f"{p2d_c.precision:.3f}",
        f"{p2d_c.recall:.3f}",
        f"{p2d_c.f1:.3f}",
        f"AP50={art.eval_2d_test.ap_50:.3f}",
    )
    for row in (art.test_std, art.test_c_star_2d, art.test_opt):
        err_s = f"{row.mean_error_m:.2f}" if math.isfinite(row.mean_error_m) else "—"
        table.add_row(
            row.label,
            f"{row.conf_threshold:.2f}",
            f"{row.eps_m:.2f}m / ms={row.min_samples}",
            f"{row.precision:.3f}",
            f"{row.recall:.3f}",
            f"{row.f1:.3f}",
            err_s,
        )
    console.print(table)
    console.print(f"[bold]Outputs written to:[/bold] {art.output_dir}")


@app.command()
def evaluate(
    odm_dir: Annotated[
        Path | None,
        typer.Option(
            "--project-dir",
            "--odm-dir",
            help="Root OpenDroneMap or Agisoft Metashape project folder.",
        ),
    ] = None,
    dataset_dir: Annotated[
        Path | None, typer.Option("--dataset-dir", help="Root RayLabel export directory.")
    ] = None,
    preds_dir: Annotated[
        Path | None,
        typer.Option(
            "--preds-dir",
            help="Predictions root (train/val/test JSON, YOLO txt, Labelme JSON, CSV).",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            "-o",
            help="Directory for evaluation metrics, plots, maps, GeoJSON, and snippets.",
        ),
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Optional YAML configuration file.")
    ] = None,
    env_file: Annotated[
        Path | None, typer.Option("--env-file", help="Optional .env file path.")
    ] = None,
    mesh_path: Annotated[
        Path | None,
        typer.Option("--mesh-path", help="Override surface mesh .obj/.ply path."),
    ] = None,
    reconstruction_path: Annotated[
        Path | None,
        typer.Option(
            "--reconstruction-path",
            help="Override OpenSfM reconstruction.json or Agisoft Metashape .xml path.",
        ),
    ] = None,
    ortho_path: Annotated[
        Path | None, typer.Option("--ortho-path", help="Override odm_orthophoto.tif path.")
    ] = None,
    images_dir: Annotated[
        Path | None, typer.Option("--images-dir", help="Override raw images directory.")
    ] = None,
    crs: Annotated[
        str | None,
        typer.Option(
            "--crs",
            help="Optional explicit projected CRS override (e.g., EPSG:32633) for Metashape XML exports.",
        ),
    ] = None,
    mesh_offset: Annotated[
        str | None,
        typer.Option(
            "--mesh-offset",
            help="Optional mesh shift offset 'ox,oy,oz' in meters (e.g., Metashape Shift X/Y/Z).",
        ),
    ] = None,
    pred_train: Annotated[
        Path | None,
        typer.Option("--pred-train", help="Explicit prediction file/dir for train split."),
    ] = None,
    pred_val: Annotated[
        Path | None, typer.Option("--pred-val", help="Explicit prediction file/dir for val split.")
    ] = None,
    pred_test: Annotated[
        Path | None,
        typer.Option("--pred-test", help="Explicit prediction file/dir for test split."),
    ] = None,
    gt_geojson: Annotated[
        Path | None,
        typer.Option(
            "--gt-geojson", help="Optional external GeoJSON GNSS ground truth points/polygons."
        ),
    ] = None,
    gt_format: Annotated[
        GTFormat | None,
        typer.Option("--gt-format", help="GT label format (auto, coco, yolo, labelme)."),
    ] = None,
    pred_format: Annotated[
        PredFormat | None,
        typer.Option("--pred-format", help="Prediction format (auto, coco, yolo, labelme, csv)."),
    ] = None,
    raycast_mode: Annotated[
        RaycastMode | None,
        typer.Option(
            "--raycast-mode", help="Raycast strategy: robust (multi-ray MAD median) or center."
        ),
    ] = None,
    match_mode: Annotated[
        MatchMode | None,
        typer.Option("--match-mode", help="3D cluster matching mode: distance or iou."),
    ] = None,
    match_threshold: Annotated[
        float | None,
        typer.Option(
            "--match-threshold", help="Max match distance in meters or minimum 3D footprint IoU."
        ),
    ] = None,
    gt_cluster_eps: Annotated[
        float | None,
        typer.Option(
            "--gt-cluster-eps", help="DBSCAN eps (m) grouping unlinked multi-tile 2D GT detections."
        ),
    ] = None,
    min_samples: Annotated[
        str | None,
        typer.Option(
            "--min-samples", help="Comma-separated DBSCAN min_samples candidates (e.g. 1,2,3)."
        ),
    ] = None,
    eps_grid: Annotated[
        str | None,
        typer.Option(
            "--eps-grid",
            help="Comma-separated DBSCAN eps values in meters (e.g. 0.5,1.0,1.5,2.0,2.5,3.0).",
        ),
    ] = None,
    conf_grid: Annotated[
        str | None, typer.Option("--conf-grid", help="Comma-separated confidence thresholds.")
    ] = None,
    match_threshold_grid: Annotated[
        str | None,
        typer.Option(
            "--match-threshold-grid", help="Comma-separated match thresholds for sensitivity plots."
        ),
    ] = None,
    std_conf: Annotated[
        float | None,
        typer.Option("--std-conf", help="Baseline fixed confidence threshold (default 0.25)."),
    ] = None,
    max_snippets: Annotated[
        int | None,
        typer.Option(
            "--max-snippets",
            help="Cap total orthophoto+slice verification snippets (default: all).",
        ),
    ] = None,
    snippet_margin: Annotated[
        float | None,
        typer.Option("--snippet-margin", help="Half-width margin in meters around each snippet."),
    ] = None,
    heatmap_pixel_size: Annotated[
        float | None,
        typer.Option(
            "--heatmap-pixel-size", help="GeoTIFF heatmap resolution in meters per pixel."
        ),
    ] = None,
    model_name: Annotated[
        str | None,
        typer.Option("--model-name", help="Human-readable label for charts and reports."),
    ] = None,
) -> None:
    """Calibrate DBSCAN/confidence on train+val, evaluate on test, and export plots/maps/snippets."""
    overrides: dict[str, object] = {
        "odm_dir": odm_dir,
        "dataset_dir": dataset_dir,
        "preds_dir": preds_dir,
        "output_dir": output_dir,
        "mesh_path": mesh_path,
        "reconstruction_path": reconstruction_path,
        "ortho_path": ortho_path,
        "images_dir": images_dir,
        "crs": crs,
        "mesh_offset_xyz": mesh_offset,
        "pred_train": pred_train,
        "pred_val": pred_val,
        "pred_test": pred_test,
        "gt_geojson": gt_geojson,
        "gt_format": gt_format,
        "pred_format": pred_format,
        "raycast_mode": raycast_mode,
        "match_mode": match_mode,
        "match_threshold": match_threshold,
        "gt_cluster_eps_m": gt_cluster_eps,
        "min_samples": _parse_int_csv(min_samples),
        "eps_grid": _parse_float_csv(eps_grid),
        "conf_grid": _parse_float_csv(conf_grid),
        "match_threshold_grid": _parse_float_csv(match_threshold_grid),
        "std_conf": std_conf,
        "max_snippets": max_snippets,
        "snippet_margin_m": snippet_margin,
        "heatmap_pixel_size_m": heatmap_pixel_size,
        "model_name": model_name,
    }
    cfg = load_config(config, env_path=env_file, cli_overrides=overrides)
    art = run_evaluation_pipeline(cfg)
    _print_summary(art)


@app.command()
def compare(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output folder for comparison tables and chart."),
    ] = Path("comparison_results"),
    batch_yaml: Annotated[
        Path | None,
        typer.Option(
            "--batch-yaml",
            help="YAML file mapping group names to lists of RayCluster output directories.",
        ),
    ] = None,
    runs: Annotated[
        list[str] | None,
        typer.Option(
            "--run", "-r", help="Model run spec in `group=path/to/output_dir` form (repeatable)."
        ),
    ] = None,
) -> None:
    """Aggregate multiple evaluated RayCluster runs (`mean +/- std`, ddof=1) across models/seeds."""
    grouped: dict[str, list[Path]] = {}
    if batch_yaml is not None and batch_yaml.is_file():
        payload = read_yaml_dict(batch_yaml)
        groups_obj: Any = payload.get("groups", payload)
        if isinstance(groups_obj, dict):
            for grp_raw, paths_raw in cast(dict[Any, Any], groups_obj).items():
                if isinstance(paths_raw, list):
                    grouped[str(grp_raw)] = [Path(str(p)) for p in cast(list[Any], paths_raw)]

    for spec in runs or []:
        if "=" in spec:
            grp, path_str = spec.split("=", 1)
        else:
            p = Path(spec)
            grp, path_str = p.name, spec
        grouped.setdefault(grp.strip(), []).append(Path(path_str.strip()))

    if not grouped:
        raise typer.BadParameter("Provide --batch-yaml or one or more --run group=dir flags.")

    csv_path = run_batch_comparison(grouped, output_dir)
    console.print(f"[bold green]Comparison summary written:[/bold green] {csv_path}")
