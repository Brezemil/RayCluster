# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Matplotlib headless visualization suite: plots, cluster/heatmap maps, and dual-panel snippets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image

from raycluster._typed.raster import load_ortho_backdrop, read_ortho_crop_utm
from raycluster.clustering import (
    PredictedCluster3D,
    Split3DEvalResult,
    TrainValGridSearchResult,
)
from raycluster.config import MatchMode
from raycluster.eval2d import Eval2DSummary
from raycluster.io import DatasetSplitData, Detection2D
from raycluster.raycaster import GTCluster3D
from raycluster.types import Int32Array, Points2D, UInt8Image

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "#f7f8fa",
        "savefig.dpi": 300,
    }
)


def _save_fig(fig: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _nice_scale_length(span_m: float) -> float:
    raw = max(span_m * 0.22, 0.5)
    for cand in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 500.0):
        if raw <= cand * 1.35:
            return cand
    return 500.0


def _add_scale_bar_and_north(
    ax: Any,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> None:
    span_x = max(xmax - xmin, 1.0)
    span_y = max(ymax - ymin, 1.0)
    bar_len = _nice_scale_length(span_x)
    bx0 = xmin + 0.04 * span_x
    by0 = ymin + 0.05 * span_y
    ax.plot(
        [bx0, bx0 + bar_len],
        [by0, by0],
        color="white",
        linewidth=5.0,
        solid_capstyle="butt",
        zorder=25,
    )
    ax.plot(
        [bx0, bx0 + bar_len],
        [by0, by0],
        color="#111111",
        linewidth=2.8,
        solid_capstyle="butt",
        zorder=26,
    )
    lbl = f"{bar_len:.1f} m" if bar_len < 1.0 else f"{int(bar_len)} m"
    ax.text(
        bx0 + 0.5 * bar_len,
        by0 + 0.018 * span_y,
        lbl,
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#111111",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "alpha": 0.85,
            "edgecolor": "none",
        },
        zorder=27,
    )

    # North arrow at top-right
    nx = xmax - 0.06 * span_x
    ny_bot = ymax - 0.14 * span_y
    ny_top = ymax - 0.05 * span_y
    ax.annotate(
        "N",
        xy=(nx, ny_top),
        xytext=(nx, ny_bot),
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#111111",
        bbox={
            "boxstyle": "circle,pad=0.15",
            "facecolor": "white",
            "alpha": 0.85,
            "edgecolor": "none",
        },
        arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": "#111111"},
        zorder=27,
    )


def _draw_polygon_outline(
    ax: Any,
    ring: Points2D,
    *,
    edgecolor: str,
    facecolor: str,
    alpha: float = 0.25,
    linewidth: float = 1.6,
    linestyle: str = "-",
    zorder: int = 8,
) -> None:
    if len(ring) < 3:
        return
    patch = MplPolygon(
        ring,
        closed=True,
        edgecolor=edgecolor,
        facecolor=facecolor,
        alpha=alpha,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    closed = np.vstack([ring, ring[0:1]])
    ax.plot(
        closed[:, 0],
        closed[:, 1],
        color=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder + 1,
    )


def _load_tile_rgb(img_path: Path | None) -> UInt8Image | None:
    if img_path is None or not img_path.is_file():
        return None
    try:
        with Image.open(img_path) as im:
            return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
    except Exception:
        return None


def plot_2d_vs_3d_comparison(
    eval_2d_test: Eval2DSummary,
    res_opt: Split3DEvalResult,
    res_c_star_2d: Split3DEvalResult,
    res_std: Split3DEvalResult,
    out_path: Path,
    *,
    title_prefix: str = "",
) -> Path:
    """Compare 2D slice metrics against 3D DBSCAN operating points on test split."""
    fig, (ax_bar, ax_info) = plt.subplots(
        1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [2.2, 1.1]}
    )

    labels = [
        f"2D Slice (c*={eval_2d_test.c_star_2d:.2f})",
        f"2D Slice (c={eval_2d_test.std_point.conf_threshold:.2f})",
        f"3D Std (c={res_std.conf_threshold:.2f})",
        f"3D 2D-c* (c={res_c_star_2d.conf_threshold:.2f})",
        f"3D Opt (eps={res_opt.eps_m:.1f}, c={res_opt.conf_threshold:.2f})",
    ]
    precs = [
        eval_2d_test.best_point.precision,
        eval_2d_test.std_point.precision,
        res_std.precision,
        res_c_star_2d.precision,
        res_opt.precision,
    ]
    recs = [
        eval_2d_test.best_point.recall,
        eval_2d_test.std_point.recall,
        res_std.recall,
        res_c_star_2d.recall,
        res_opt.recall,
    ]
    f1s = [
        eval_2d_test.best_point.f1,
        eval_2d_test.std_point.f1,
        res_std.f1,
        res_c_star_2d.f1,
        res_opt.f1,
    ]

    x = np.arange(len(labels), dtype=np.float64)
    w = 0.25
    b1 = ax_bar.bar(x - w, precs, width=w, label="Precision", color="#3b82f6")
    b2 = ax_bar.bar(x, recs, width=w, label="Recall", color="#10b981")
    b3 = ax_bar.bar(x + w, f1s, width=w, label="F1 Score", color="#f59e0b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = float(bar.get_height())
            ax_bar.text(
                bar.get_x() + bar.get_width() * 0.5,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax_bar.set_ylim(0.0, 1.13)
    ax_bar.set_ylabel("Score")
    ax_bar.set_title(f"{title_prefix}2D Slice vs 3D Spatial Cluster Performance (Test)".strip())
    ax_bar.grid(axis="y", linestyle="--", alpha=0.45)
    ax_bar.legend(loc="upper left", framealpha=0.9)

    ax_info.axis("off")
    err_str = f"{res_opt.mean_error_m:.2f} m" if math.isfinite(res_opt.mean_error_m) else "N/A"
    med_str = f"{res_opt.median_error_m:.2f} m" if math.isfinite(res_opt.median_error_m) else "N/A"
    rmse_str = f"{res_opt.rmse_error_m:.2f} m" if math.isfinite(res_opt.rmse_error_m) else "N/A"
    summary_lines = [
        "Test Summary Metrics",
        "---------------------------------",
        f"2D AP@30     : {eval_2d_test.ap_30:.3f}",
        f"2D AP@40     : {eval_2d_test.ap_40:.3f}",
        f"2D AP@50     : {eval_2d_test.ap_50:.3f}",
        f"2D AP@75     : {eval_2d_test.ap_75:.3f}",
        f"2D mAP@50:95 : {eval_2d_test.map_50_95:.3f}",
        "",
        "3D Optimal Point (Test)",
        "---------------------------------",
        f"min_samples  : {res_opt.min_samples}",
        f"eps / conf   : {res_opt.eps_m:.2f} m / {res_opt.conf_threshold:.2f}",
        f"Clusters / GT: {res_opt.n_clusters} / {res_opt.n_gt}",
        f"TP / FP / FN : {res_opt.tp} / {res_opt.fp} / {res_opt.fn}",
        f"3D Mean Err  : {err_str}",
        f"3D Med Err   : {med_str}",
        f"3D RMSE Err  : {rmse_str}",
        f"3D Mean IoU  : {res_opt.mean_iou_3d:.3f}",
    ]
    ax_info.text(
        0.05,
        0.95,
        "\n".join(summary_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
    )
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_grid_search_heatmaps(
    grid_res: TrainValGridSearchResult,
    eps_grid: tuple[float, ...],
    conf_grid: tuple[float, ...],
    match_threshold_grid: tuple[float, ...],
    match_mode: MatchMode,
    out_path: Path,
) -> Path:
    """Plot `(eps x conf)` F1 heatmaps per `min_samples` plus `(eps x match_threshold)` heatmap."""
    ms_list = sorted(grid_res.best_by_min_samples.keys())
    n_ms = max(1, len(ms_list))
    fig = plt.figure(figsize=(4.8 * n_ms, 8.6))
    gs = fig.add_gridspec(2, n_ms, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    eps_sorted = sorted(eps_grid)
    conf_sorted = sorted(conf_grid)

    for col, ms in enumerate(ms_list):
        ax = fig.add_subplot(gs[0, col])
        mat = np.zeros((len(eps_sorted), len(conf_sorted)), dtype=np.float64)
        cell_map = {
            (c.eps_m, c.conf_threshold): c.f1 for c in grid_res.cells if c.min_samples == ms
        }
        for i, eps in enumerate(eps_sorted):
            for j, conf in enumerate(conf_sorted):
                mat[i, j] = cell_map.get((eps, conf), 0.0)

        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        b = grid_res.best_by_min_samples[ms]
        bi = eps_sorted.index(b.eps_m) if b.eps_m in eps_sorted else 0
        bj = conf_sorted.index(b.conf_threshold) if b.conf_threshold in conf_sorted else 0
        ax.scatter([bj], [bi], marker="*", s=190, color="#fbbf24", edgecolor="#111111", zorder=10)
        ax.set_xticks(range(0, len(conf_sorted), max(1, len(conf_sorted) // 6)))
        ax.set_xticklabels(
            [
                f"{conf_sorted[k]:.2f}"
                for k in range(0, len(conf_sorted), max(1, len(conf_sorted) // 6))
            ]
        )
        ax.set_yticks(range(len(eps_sorted)))
        ax.set_yticklabels([f"{e:.1f}" for e in eps_sorted])
        ax.set_xlabel("Confidence Threshold")
        if col == 0:
            ax.set_ylabel("DBSCAN eps (m)")
        ax.set_title(
            f"min_samples={ms}\nBest F1={b.f1:.3f} (eps={b.eps_m:.1f}m, c={b.conf_threshold:.2f})"
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="F1")

    # Bottom spanning panel: eps x match_threshold sensitivity
    ax_mt = fig.add_subplot(gs[1, :])
    mt_sorted = sorted(match_threshold_grid)
    mat_mt = np.zeros((len(eps_sorted), len(mt_sorted)), dtype=np.float64)
    for i, eps in enumerate(eps_sorted):
        for j, mt in enumerate(mt_sorted):
            mat_mt[i, j] = grid_res.match_threshold_sensitivity.get((eps, mt), {}).get("f1", 0.0)

    im_mt = ax_mt.imshow(mat_mt, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    for i in range(len(eps_sorted)):
        for j in range(len(mt_sorted)):
            v = mat_mt[i, j]
            ax_mt.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if v > 0.6 else "white",
            )
    ax_mt.set_xticks(range(len(mt_sorted)))
    ax_mt.set_xticklabels([f"{m:.2f}" for m in mt_sorted])
    ax_mt.set_yticks(range(len(eps_sorted)))
    ax_mt.set_yticklabels([f"{e:.1f}" for e in eps_sorted])
    mt_unit = "3D IoU" if match_mode == "iou" else "Distance (m)"
    ax_mt.set_xlabel(f"Match Threshold ({mt_unit})")
    ax_mt.set_ylabel("DBSCAN eps (m)")
    ax_mt.set_title(
        f"Train+Val Sensitivity: eps vs Match Threshold (min_samples={grid_res.best_min_samples}, conf={grid_res.best_conf:.2f})"
    )
    fig.colorbar(im_mt, ax=ax_mt, fraction=0.025, pad=0.02, label="F1")
    return _save_fig(fig, out_path)


def plot_sensitivity_and_elbow(
    grid_res: TrainValGridSearchResult,
    eps_grid: tuple[float, ...],
    test_mt_curve: list[dict[str, float]],
    match_mode: MatchMode,
    out_path: Path,
) -> Path:
    """Plot 3-panel spatial diagnostics: k-NN elbow, eps sensitivity, match-threshold sensitivity."""
    fig, (ax_knn, ax_eps, ax_mt) = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: k-NN elbow
    dists = grid_res.knn_sorted_dists
    if len(dists) > 0:
        ax_knn.plot(
            np.arange(len(dists)), dists, color="#2563eb", linewidth=1.8, label="k-NN Distance"
        )
        ax_knn.axhline(
            grid_res.knn_elbow_eps_m,
            color="#dc2626",
            linestyle="--",
            label=f"Elbow eps={grid_res.knn_elbow_eps_m:.2f} m",
        )
        ax_knn.axhline(
            grid_res.best_eps_m,
            color="#16a34a",
            linestyle=":",
            linewidth=2.0,
            label=f"Fitted eps*={grid_res.best_eps_m:.2f} m",
        )
        ax_knn.legend(fontsize=8)
    ax_knn.set_xlabel("Sorted Train+Val Raycast Index")
    ax_knn.set_ylabel("k-NN Distance (m)")
    ax_knn.set_title("Unsupervised k-NN Distance Elbow")
    ax_knn.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: F1 vs eps_m per min_samples at best_conf
    eps_sorted = sorted(eps_grid)
    colors = ["#2563eb", "#16a34a", "#ea580c", "#9333ea"]
    for idx, ms in enumerate(sorted(grid_res.best_by_min_samples.keys())):
        y_f1 = []
        for eps in eps_sorted:
            match = [
                c
                for c in grid_res.cells
                if c.min_samples == ms
                and abs(c.eps_m - eps) < 1e-9
                and abs(c.conf_threshold - grid_res.best_conf) < 1e-9
            ]
            y_f1.append(match[0].f1 if match else 0.0)
        ax_eps.plot(
            eps_sorted,
            y_f1,
            marker="o",
            linewidth=1.8,
            color=colors[idx % len(colors)],
            label=f"min_samples={ms}",
        )
    ax_eps.axvline(
        grid_res.best_eps_m,
        color="#dc2626",
        linestyle="--",
        label=f"Best eps*={grid_res.best_eps_m:.1f}m",
    )
    ax_eps.set_xlabel("DBSCAN eps (m)")
    ax_eps.set_ylabel("Train+Val F1 Score")
    ax_eps.set_ylim(0.0, 1.05)
    ax_eps.set_title(f"DBSCAN Radius Sensitivity (conf={grid_res.best_conf:.2f})")
    ax_eps.grid(True, linestyle="--", alpha=0.4)
    ax_eps.legend(fontsize=8)

    # Panel 3: Test & Train+Val sensitivity to match_threshold
    if test_mt_curve:
        mts = [d["match_threshold"] for d in test_mt_curve]
        ax_mt.plot(
            mts, [d["f1"] for d in test_mt_curve], marker="s", color="#111827", label="Test F1"
        )
        ax_mt.plot(
            mts,
            [d["precision"] for d in test_mt_curve],
            marker="^",
            linestyle="--",
            color="#3b82f6",
            label="Test Precision",
        )
        ax_mt.plot(
            mts,
            [d["recall"] for d in test_mt_curve],
            marker="v",
            linestyle="--",
            color="#10b981",
            label="Test Recall",
        )
        # Also plot train+val F1 at best_eps_m
        tv_f1 = [
            grid_res.match_threshold_sensitivity.get((grid_res.best_eps_m, m), {}).get(
                "f1", math.nan
            )
            for m in mts
        ]
        if any(math.isfinite(v) for v in tv_f1):
            ax_mt.plot(mts, tv_f1, marker="o", linestyle=":", color="#f59e0b", label="Train+Val F1")
    mt_lbl = "Match IoU Threshold" if match_mode == "iou" else "Match Distance Threshold (m)"
    ax_mt.set_xlabel(mt_lbl)
    ax_mt.set_ylabel("Score")
    ax_mt.set_ylim(0.0, 1.05)
    ax_mt.set_title("Match-Threshold Adaptability Curve")
    ax_mt.grid(True, linestyle="--", alpha=0.4)
    ax_mt.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_f1_and_pr_curves(
    eval_2d_cal: Eval2DSummary,
    eval_2d_test: Eval2DSummary,
    grid_res: TrainValGridSearchResult,
    std_conf: float,
    out_path: Path,
) -> Path:
    """Plot F1-vs-Confidence calibration curves and Precision-Recall curves for 2D vs 3D."""
    fig, (ax_f1, ax_pr) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Left: F1 vs confidence
    c_2d_cal = [p.conf_threshold for p in eval_2d_cal.sweep]
    f_2d_cal = [p.f1 for p in eval_2d_cal.sweep]
    c_2d_tst = [p.conf_threshold for p in eval_2d_test.sweep]
    f_2d_tst = [p.f1 for p in eval_2d_test.sweep]

    ax_f1.plot(
        c_2d_cal,
        f_2d_cal,
        "--",
        color="#64748b",
        linewidth=1.6,
        label=f"2D Train+Val (c*={eval_2d_cal.c_star_2d:.2f})",
    )
    ax_f1.plot(c_2d_tst, f_2d_tst, "-", color="#0f172a", linewidth=2.0, label="2D Test")

    palette = ["#2563eb", "#16a34a", "#ea580c", "#9333ea"]
    for idx, (ms, pts) in enumerate(sorted(grid_res.f1_conf_curves_by_min_samples.items())):
        ax_f1.plot(
            [p["conf"] for p in pts],
            [p["f1"] for p in pts],
            marker=".",
            linewidth=1.9,
            color=palette[idx % len(palette)],
            label=f"3D Train+Val ms={ms} (eps={grid_res.best_by_min_samples[ms].eps_m:.1f}m)",
        )
    ax_f1.axvline(
        grid_res.best_conf,
        color="#16a34a",
        linestyle="--",
        label=f"3D Opt c*={grid_res.best_conf:.2f}",
    )
    ax_f1.axvline(std_conf, color="#dc2626", linestyle=":", label=f"Std c={std_conf:.2f}")
    ax_f1.set_xlabel("Confidence Threshold")
    ax_f1.set_ylabel("F1 Score")
    ax_f1.set_ylim(0.0, 1.05)
    ax_f1.set_title("F1 vs Confidence Calibration Curve")
    ax_f1.grid(True, linestyle="--", alpha=0.4)
    ax_f1.legend(fontsize=8)

    # Right: Precision-Recall
    ax_pr.plot(
        [p.recall for p in eval_2d_test.sweep],
        [p.precision for p in eval_2d_test.sweep],
        "-o",
        markersize=3.5,
        color="#0f172a",
        label="2D Test PR",
    )
    for idx, (ms, pts) in enumerate(sorted(grid_res.f1_conf_curves_by_min_samples.items())):
        ax_pr.plot(
            [p["recall"] for p in pts],
            [p["precision"] for p in pts],
            "-^",
            markersize=4.0,
            color=palette[idx % len(palette)],
            label=f"3D Train+Val ms={ms}",
        )
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.05)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.set_title("Precision-Recall Operating Curve (Confidence Sweep)")
    ax_pr.grid(True, linestyle="--", alpha=0.4)
    ax_pr.legend(fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_full_cluster_map(
    result: Split3DEvalResult,
    gt_clusters: list[GTCluster3D],
    ortho_path: Path | None,
    out_path: Path,
) -> Path:
    """Plot full-survey UTM map with orthophoto backdrop, TP/FP/FN polygons, IDs, and match lines."""
    fig, ax = plt.subplots(figsize=(11.0, 9.0))
    backdrop = load_ortho_backdrop(ortho_path, max_dim=2048)

    xs: list[float] = [c.centroid_utm[0] for c in result.all_clusters] + [
        g.centroid_utm[0] for g in gt_clusters
    ]
    ys: list[float] = [c.centroid_utm[1] for c in result.all_clusters] + [
        g.centroid_utm[1] for g in gt_clusters
    ]

    if backdrop is not None:
        rgb, (xmin, xmax, ymin, ymax) = backdrop
        ax.imshow(rgb, extent=(xmin, xmax, ymin, ymax), origin="upper", zorder=1)
    else:
        if xs and ys:
            pad = 10.0
            xmin, xmax = min(xs) - pad, max(xs) + pad
            ymin, ymax = min(ys) - pad, max(ys) + pad
        else:
            xmin, xmax, ymin, ymax = 0.0, 50.0, 0.0, 50.0
        ax.set_facecolor("#e2e8f0")

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Match lines + footprints
    for m in result.matches:
        if m.gt.footprint_utm is not None:
            _draw_polygon_outline(
                ax,
                m.gt.footprint_utm,
                edgecolor="#22c55e",
                facecolor="#22c55e",
                alpha=0.22,
                linewidth=1.6,
                zorder=6,
            )
        _draw_polygon_outline(
            ax,
            m.pred.footprint_utm,
            edgecolor="#38bdf8",
            facecolor="#38bdf8",
            alpha=0.20,
            linewidth=1.6,
            zorder=7,
        )
        ax.plot(
            [m.gt.centroid_utm[0], m.pred.centroid_utm[0]],
            [m.gt.centroid_utm[1], m.pred.centroid_utm[1]],
            color="#fef08a",
            linewidth=1.5,
            zorder=11,
        )
        ax.scatter(
            [m.gt.centroid_utm[0]],
            [m.gt.centroid_utm[1]],
            marker="*",
            s=110,
            color="#22c55e",
            edgecolor="black",
            zorder=12,
        )
        ax.scatter(
            [m.pred.centroid_utm[0]],
            [m.pred.centroid_utm[1]],
            marker="o",
            s=55,
            color="#38bdf8",
            edgecolor="black",
            zorder=13,
        )
        ax.text(
            m.pred.centroid_utm[0],
            m.pred.centroid_utm[1],
            f" {m.pred.cluster_id.split('_')[-1]} ({m.pred.n_detections})",
            fontsize=7.5,
            color="white",
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "#0284c7",
                "alpha": 0.78,
                "edgecolor": "none",
            },
            zorder=14,
        )

    for fp in result.fp_clusters:
        _draw_polygon_outline(
            ax,
            fp.footprint_utm,
            edgecolor="#ef4444",
            facecolor="#ef4444",
            alpha=0.24,
            linewidth=1.8,
            zorder=9,
        )
        ax.scatter(
            [fp.centroid_utm[0]],
            [fp.centroid_utm[1]],
            marker="^",
            s=75,
            color="#ef4444",
            edgecolor="black",
            zorder=14,
        )
        ax.text(
            fp.centroid_utm[0],
            fp.centroid_utm[1],
            f" FP {fp.cluster_id.split('_')[-1]}",
            fontsize=7.5,
            color="white",
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "#dc2626",
                "alpha": 0.80,
                "edgecolor": "none",
            },
            zorder=15,
        )

    for fn in result.fn_gts:
        if fn.footprint_utm is not None:
            _draw_polygon_outline(
                ax,
                fn.footprint_utm,
                edgecolor="#a855f7",
                facecolor="#a855f7",
                alpha=0.20,
                linewidth=1.8,
                linestyle="--",
                zorder=9,
            )
        ax.scatter(
            [fn.centroid_utm[0]],
            [fn.centroid_utm[1]],
            marker="X",
            s=95,
            color="#a855f7",
            edgecolor="white",
            zorder=15,
        )

    handles = [
        mpatches.Patch(color="#22c55e", label=f"TP GT ({result.tp})"),
        mpatches.Patch(color="#38bdf8", label=f"TP Pred ({result.tp})"),
        mpatches.Patch(color="#ef4444", label=f"FP Pred ({result.fp})"),
        mpatches.Patch(color="#a855f7", label=f"FN Missed GT ({result.fn})"),
    ]
    ax.legend(handles=handles, loc="upper left", framealpha=0.9, fontsize=8.5)
    _add_scale_bar_and_north(ax, xmin, xmax, ymin, ymax)

    err_txt = f"{result.mean_error_m:.2f}m" if math.isfinite(result.mean_error_m) else "N/A"
    ax.set_xlabel("UTM Easting (m)")
    ax.set_ylabel("UTM Northing (m)")
    ax.set_title(
        f"Test Spatial Cluster Map ({result.label}) — F1={result.f1:.3f} | P={result.precision:.3f} R={result.recall:.3f} | Err={err_txt}"
    )
    return _save_fig(fig, out_path)


def plot_heatmap_overlay(
    heat: Int32Array,
    heat_bounds_utm: tuple[float, float, float, float],
    gt_clusters: list[GTCluster3D],
    ortho_path: Path | None,
    out_path: Path,
) -> Path:
    """Plot detection footprint overlap density heatmap over orthophoto and GT markers."""
    minx, miny, maxx, maxy = heat_bounds_utm
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    backdrop = load_ortho_backdrop(ortho_path, max_dim=2048)
    if backdrop is not None:
        rgb, (b_xmin, b_xmax, b_ymin, b_ymax) = backdrop
        ax.imshow(rgb, extent=(b_xmin, b_xmax, b_ymin, b_ymax), origin="upper", zorder=1)
        ax.set_xlim(min(minx, b_xmin), max(maxx, b_xmax))
        ax.set_ylim(min(miny, b_ymin), max(maxy, b_ymax))
    else:
        ax.set_facecolor("#e2e8f0")
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)

    masked_heat = np.ma.masked_where(heat <= 0, heat.astype(np.float64))
    im = ax.imshow(
        masked_heat,
        extent=(minx, maxx, miny, maxy),
        origin="upper",
        cmap="YlOrRd",
        alpha=0.72,
        zorder=5,
    )
    if gt_clusters:
        ax.scatter(
            [g.centroid_utm[0] for g in gt_clusters],
            [g.centroid_utm[1] for g in gt_clusters],
            marker="*",
            s=85,
            color="#22c55e",
            edgecolor="black",
            label=f"3D GT ({len(gt_clusters)})",
            zorder=10,
        )
        ax.legend(loc="upper left", framealpha=0.9)

    fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03, label="Overlapping 3D Detection Count")
    cur_xmin, cur_xmax = ax.get_xlim()
    cur_ymin, cur_ymax = ax.get_ylim()
    _add_scale_bar_and_north(ax, float(cur_xmin), float(cur_xmax), float(cur_ymin), float(cur_ymax))
    ax.set_xlabel("UTM Easting (m)")
    ax.set_ylabel("UTM Northing (m)")
    ax.set_title("3D Raycasted Detection Footprint Density Heatmap")
    return _save_fig(fig, out_path)


def _draw_tile_crop_panel(
    ax: Any,
    tile_filename: str,
    focus_dets: list[Detection2D],
    split_data: DatasetSplitData,
    all_pred_dets: list[Detection2D],
    focus_point_px: tuple[float, float] | None = None,
) -> None:
    """Render one cropped native UAV tile panel with GT (green) & Pred (orange/red) overlays."""
    img_path = split_data.image_paths.get(tile_filename) or split_data.image_paths.get(
        Path(tile_filename).stem
    )
    rgb = _load_tile_rgb(img_path)
    origin = split_data.tile_origins.get(tile_filename) or split_data.tile_origins.get(
        Path(tile_filename).stem
    )
    tile_w = (
        focus_dets[0].tile_width if focus_dets else (origin.out_w if origin is not None else 1024)
    )
    tile_h = (
        focus_dets[0].tile_height if focus_dets else (origin.out_h if origin is not None else 1024)
    )
    if rgb is not None:
        tile_h, tile_w = rgb.shape[:2]
        ax.imshow(rgb, zorder=1)
    else:
        ax.set_facecolor("#1e293b")
        ax.set_xlim(0, tile_w)
        ax.set_ylim(tile_h, 0)

    # All GT & Pred annotations on the same tile
    tile_stem = Path(tile_filename).stem
    gt_on_tile = [g for g in split_data.gt_detections if g.tile_stem == tile_stem]
    pr_on_tile = [p for p in all_pred_dets if p.tile_stem == tile_stem]

    for g in gt_on_tile:
        _draw_polygon_outline(
            ax,
            g.ring_tile_px,
            edgecolor="#22c55e",
            facecolor="#22c55e",
            alpha=0.18,
            linewidth=1.8,
            zorder=5,
        )
    for p in pr_on_tile:
        _draw_polygon_outline(
            ax,
            p.ring_tile_px,
            edgecolor="#f59e0b",
            facecolor="#f59e0b",
            alpha=0.14,
            linewidth=1.3,
            zorder=6,
        )

    focus_rings = [d.ring_tile_px for d in focus_dets]
    for d in focus_dets:
        _draw_polygon_outline(
            ax,
            d.ring_tile_px,
            edgecolor="#f97316",
            facecolor="#f97316",
            alpha=0.28,
            linewidth=2.4,
            zorder=8,
        )
        bx0, by0, _, _ = d.bbox_xyxy_tile
        ax.text(
            bx0,
            max(0.0, by0 - 4.0),
            f"{d.class_name} {d.confidence:.2f}",
            fontsize=7.5,
            color="white",
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "#ea580c",
                "alpha": 0.85,
                "edgecolor": "none",
            },
            zorder=10,
        )

    # Zoom cleanly around focus detections or projected GNSS point inside tile
    if focus_rings:
        pts = np.vstack(focus_rings)
        x0, y0 = np.min(pts, axis=0)
        x1, y1 = np.max(pts, axis=0)
        pad = max(60.0, max(float(x1 - x0), float(y1 - y0)) * 1.4)
        ax.set_xlim(max(0.0, float(x0) - pad), min(float(tile_w), float(x1) + pad))
        ax.set_ylim(min(float(tile_h), float(y1) + pad), max(0.0, float(y0) - pad))
    elif focus_point_px is not None:
        ux, uy = focus_point_px
        ax.scatter(
            [ux],
            [uy],
            marker="*",
            s=140,
            color="#22c55e",
            edgecolor="black",
            zorder=11,
        )
        pad = 90.0
        ax.set_xlim(max(0.0, ux - pad), min(float(tile_w), ux + pad))
        ax.set_ylim(min(float(tile_h), uy + pad), max(0.0, uy - pad))

    ax.set_title(tile_filename, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_cluster_snippet(
    *,
    status: str,
    pred_cluster: PredictedCluster3D | None,
    gt_cluster: GTCluster3D | None,
    distance_m: float | None,
    iou_3d: float | None,
    eps_m: float,
    match_threshold: float,
    match_mode: MatchMode,
    ortho_path: Path | None,
    split_data: DatasetSplitData,
    all_pred_dets: list[Detection2D],
    margin_m: float,
    out_path: Path,
    fallback_tile_points: list[tuple[str, float, float]] | None = None,
) -> Path:
    """Render dual-panel verification snippet: cropped ODM orthophoto + up to 4 contributing tiles."""
    fig = plt.figure(figsize=(14.0, 7.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.16)
    ax_map = fig.add_subplot(outer[0, 0])

    # Determine UTM crop center & radius
    if pred_cluster is not None:
        cx, cy = pred_cluster.centroid_utm[0], pred_cluster.centroid_utm[1]
    elif gt_cluster is not None:
        cx, cy = gt_cluster.centroid_utm[0], gt_cluster.centroid_utm[1]
    else:
        cx, cy = 0.0, 0.0

    half_span = max(margin_m, eps_m * 2.2)
    if gt_cluster is not None and pred_cluster is not None:
        dist_sep = math.hypot(gt_cluster.centroid_utm[0] - cx, gt_cluster.centroid_utm[1] - cy)
        half_span = max(half_span, dist_sep + 3.5)

    minx, maxx = cx - half_span, cx + half_span
    miny, maxy = cy - half_span, cy + half_span

    crop = read_ortho_crop_utm(ortho_path, minx, miny, maxx, maxy, max_dim=1024)
    if crop is not None:
        ax_map.imshow(crop, extent=(minx, maxx, miny, maxy), origin="upper", zorder=1)
    else:
        ax_map.set_facecolor("#e2e8f0")
    ax_map.set_xlim(minx, maxx)
    ax_map.set_ylim(miny, maxy)

    if pred_cluster is not None:
        # DBSCAN eps circle + footprint + member rays + sightlines
        ax_map.add_patch(
            Circle(
                (cx, cy),
                eps_m,
                fill=False,
                edgecolor="#38bdf8",
                linestyle="--",
                linewidth=1.5,
                label=f"DBSCAN eps={eps_m:.1f}m",
                zorder=5,
            )
        )
        _draw_polygon_outline(
            ax_map,
            pred_cluster.footprint_utm,
            edgecolor="#0284c7" if status == "TP" else "#ef4444",
            facecolor="#38bdf8" if status == "TP" else "#ef4444",
            alpha=0.22,
            linewidth=1.8,
            zorder=7,
        )
        for mem in pred_cluster.members:
            if len(mem.ray_hits_utm) > 0:
                ax_map.scatter(
                    mem.ray_hits_utm[:, 0],
                    mem.ray_hits_utm[:, 1],
                    s=10,
                    color="#fbbf24",
                    alpha=0.75,
                    zorder=9,
                )
            # Sightline stub pointing toward camera nadir direction (capped at 3.5 m)
            dx_cam = mem.camera_center_utm[0] - mem.centroid_utm[0]
            dy_cam = mem.camera_center_utm[1] - mem.centroid_utm[1]
            norm_cam = math.hypot(dx_cam, dy_cam)
            if norm_cam > 1e-3:
                step = min(3.5, norm_cam) / norm_cam
                ax_map.plot(
                    [mem.centroid_utm[0], mem.centroid_utm[0] + dx_cam * step],
                    [mem.centroid_utm[1], mem.centroid_utm[1] + dy_cam * step],
                    color="#f97316",
                    linestyle=":",
                    linewidth=1.1,
                    alpha=0.85,
                    zorder=8,
                )
        ax_map.scatter(
            [cx],
            [cy],
            marker="o" if status == "TP" else "^",
            s=115,
            color="#38bdf8" if status == "TP" else "#ef4444",
            edgecolor="black",
            label=f"Pred ({pred_cluster.n_detections} dets, c={pred_cluster.mean_conf:.2f})",
            zorder=15,
        )

    if gt_cluster is not None:
        gx, gy = gt_cluster.centroid_utm[0], gt_cluster.centroid_utm[1]
        if match_mode == "distance":
            ax_map.add_patch(
                Circle(
                    (gx, gy),
                    match_threshold,
                    fill=False,
                    edgecolor="#22c55e",
                    linestyle="-.",
                    linewidth=1.4,
                    label=f"Match Radius={match_threshold:.1f}m",
                    zorder=6,
                )
            )
        if gt_cluster.footprint_utm is not None:
            _draw_polygon_outline(
                ax_map,
                gt_cluster.footprint_utm,
                edgecolor="#22c55e",
                facecolor="#22c55e",
                alpha=0.22,
                linewidth=1.8,
                zorder=8,
            )
        ax_map.scatter(
            [gx],
            [gy],
            marker="*",
            s=165,
            color="#22c55e",
            edgecolor="black",
            label=f"GT ({gt_cluster.class_name})",
            zorder=16,
        )
        if pred_cluster is not None:
            ax_map.plot([gx, cx], [gy, cy], color="#fef08a", linewidth=2.0, zorder=14)

    _add_scale_bar_and_north(ax_map, minx, maxx, miny, maxy)
    ax_map.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax_map.set_xlabel("UTM Easting (m)")
    ax_map.set_ylabel("UTM Northing (m)")

    info_parts = [f"Status: {status}"]
    if pred_cluster is not None:
        info_parts.append(pred_cluster.cluster_id)
    if gt_cluster is not None:
        info_parts.append(f"GT={gt_cluster.gt_id}")
    if distance_m is not None:
        info_parts.append(f"Err={distance_m:.2f}m")
    if iou_3d is not None:
        info_parts.append(f"IoU={iou_3d:.2f}")
    ax_map.set_title(" | ".join(info_parts), fontsize=10, fontweight="bold")

    # Right column: up to 4 contributing native tile crops
    slice_grid = outer[0, 1].subgridspec(2, 2, wspace=0.12, hspace=0.22)
    by_tile: dict[str, list[Detection2D]] = {}
    if pred_cluster is not None:
        for mem in pred_cluster.members:
            by_tile.setdefault(mem.detection.tile_filename, []).append(mem.detection)
    elif gt_cluster is not None:
        for mem in gt_cluster.member_raycasts:
            by_tile.setdefault(mem.detection.tile_filename, []).append(mem.detection)

    chosen_tiles = sorted(by_tile.keys(), key=lambda t: (-len(by_tile[t]), t))[:4]
    pt_by_tile: dict[str, tuple[float, float]] = {}
    if not chosen_tiles and fallback_tile_points:
        for tname, u_px, v_px in fallback_tile_points[:4]:
            chosen_tiles.append(tname)
            pt_by_tile[tname] = (u_px, v_px)

    for slot in range(4):
        ax_tile = fig.add_subplot(slice_grid[slot // 2, slot % 2])
        if slot < len(chosen_tiles):
            tname = chosen_tiles[slot]
            _draw_tile_crop_panel(
                ax_tile,
                tname,
                by_tile.get(tname, []),
                split_data,
                all_pred_dets,
                focus_point_px=pt_by_tile.get(tname),
            )
        else:
            ax_tile.axis("off")

    return _save_fig(fig, out_path)


def plot_batch_comparison(
    rows: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Compare aggregated model metrics (`mean +/- std`, `ddof=1`) across multiple models/runs."""
    if not rows:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        ax.text(0.5, 0.5, "No models to compare", ha="center", va="center")
        ax.axis("off")
        return _save_fig(fig, out_path)

    models = [str(r["model_group"]) for r in rows]
    metrics = [
        ("test_2d_map50_mean", "test_2d_map50_std", "2D AP@50", "#64748b"),
        ("test_2d_f1_mean", "test_2d_f1_std", "2D F1 (c*)", "#3b82f6"),
        ("test_3d_precision_mean", "test_3d_precision_std", "3D Precision", "#10b981"),
        ("test_3d_recall_mean", "test_3d_recall_std", "3D Recall", "#f59e0b"),
        ("test_3d_f1_mean", "test_3d_f1_std", "3D F1 (Opt)", "#ef4444"),
    ]

    fig, (ax_m, ax_err) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    x = np.arange(len(models), dtype=np.float64)
    w = 0.15
    for idx, (m_key, s_key, lbl, color) in enumerate(metrics):
        vals = [float(r.get(m_key, 0.0)) for r in rows]
        errs = [float(r.get(s_key, 0.0)) for r in rows]
        ax_m.bar(
            x + (idx - 2) * w,
            vals,
            width=w,
            yerr=errs,
            capsize=3,
            color=color,
            label=lbl,
        )

    ax_m.set_xticks(x)
    ax_m.set_xticklabels(models, rotation=15, ha="right")
    ax_m.set_ylim(0.0, 1.12)
    ax_m.set_ylabel("Score (mean +/- std)")
    ax_m.set_title("Multi-Model 2D vs 3D Benchmark Comparison")
    ax_m.grid(axis="y", linestyle="--", alpha=0.45)
    ax_m.legend(fontsize=8, ncol=2)

    err_means = [float(r.get("test_3d_mean_error_m_mean", 0.0)) for r in rows]
    err_stds = [float(r.get("test_3d_mean_error_m_std", 0.0)) for r in rows]
    ax_err.bar(x, err_means, yerr=err_stds, capsize=4, color="#8b5cf6")
    ax_err.set_xticks(x)
    ax_err.set_xticklabels(models, rotation=15, ha="right")
    ax_err.set_ylabel("3D Localization Error (m)")
    ax_err.set_title("Mean Euclidean Error")
    ax_err.grid(axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    return _save_fig(fig, out_path)
