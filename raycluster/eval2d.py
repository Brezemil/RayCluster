"""2D slice-level object detection evaluation (P/R/F1 sweep, AP@30/40/50/75, mAP@50:95, c*)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycluster._typed.shapes import polygon_iou
from raycluster.io import Detection2D


@dataclass(frozen=True, slots=True)
class Eval2DPoint:
    """Micro-averaged 2D detection metrics at a single confidence threshold."""

    conf_threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class PerClass2DMetrics:
    """Per-class 2D metrics at a chosen confidence threshold alongside AP summary."""

    class_name: str
    gt_count: int
    pred_count: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ap_30: float
    ap_40: float
    ap_50: float
    ap_75: float
    map_50_95: float


@dataclass(frozen=True, slots=True)
class Eval2DSummary:
    """Complete 2D evaluation report across a split and confidence threshold sweep."""

    split: str
    iou_threshold: float
    c_star_2d: float
    best_point: Eval2DPoint
    std_point: Eval2DPoint
    sweep: tuple[Eval2DPoint, ...]
    per_class_at_c_star: dict[str, PerClass2DMetrics]
    ap_30: float
    ap_40: float
    ap_50: float
    ap_75: float
    map_50_95: float


def _bbox_iou_fast(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def _detection_iou(gt: Detection2D, pred: Detection2D) -> float:
    if _bbox_iou_fast(gt.bbox_xyxy_tile, pred.bbox_xyxy_tile) <= 0.0:
        return 0.0
    return polygon_iou(gt.ring_tile_px, pred.ring_tile_px)


def _match_2d_counts(
    gt_dets: list[Detection2D],
    pred_dets: list[Detection2D],
    *,
    conf_threshold: float,
    iou_threshold: float,
) -> tuple[int, int, int, dict[str, tuple[int, int, int, int, int]]]:
    """Greedy confidence-descending matching grouped per ``(tile_stem, class_name)``."""
    filtered = [p for p in pred_dets if p.confidence >= conf_threshold]
    gt_groups: dict[tuple[str, str], list[Detection2D]] = {}
    pred_groups: dict[tuple[str, str], list[Detection2D]] = {}
    all_classes: set[str] = set()

    for g in gt_dets:
        all_classes.add(g.class_name)
        gt_groups.setdefault((g.tile_stem, g.class_name), []).append(g)
    for p in filtered:
        all_classes.add(p.class_name)
        pred_groups.setdefault((p.tile_stem, p.class_name), []).append(p)

    per_cls_counts: dict[str, list[int]] = {c: [0, 0, 0, 0, 0] for c in all_classes}
    keys = set(gt_groups.keys()) | set(pred_groups.keys())

    for key in keys:
        cls_name = key[1]
        gts = gt_groups.get(key, [])
        preds = sorted(pred_groups.get(key, []), key=lambda d: d.confidence, reverse=True)
        counts = per_cls_counts[cls_name]
        counts[3] += len(gts)
        counts[4] += len(preds)
        used = [False] * len(gts)
        for pr in preds:
            best_idx = -1
            best_iou = iou_threshold
            for i, gt in enumerate(gts):
                if used[i]:
                    continue
                iou = _detection_iou(gt, pr)
                if iou >= best_iou:
                    best_iou = iou
                    best_idx = i
            if best_idx >= 0:
                used[best_idx] = True
                counts[0] += 1  # TP
            else:
                counts[1] += 1  # FP
        counts[2] += sum(1 for u in used if not u)  # FN

    total_tp = sum(v[0] for v in per_cls_counts.values())
    total_fp = sum(v[1] for v in per_cls_counts.values())
    total_fn = sum(v[2] for v in per_cls_counts.values())
    frozen = {c: (v[0], v[1], v[2], v[3], v[4]) for c, v in sorted(per_cls_counts.items())}
    return total_tp, total_fp, total_fn, frozen


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def _compute_class_ap(
    gt_cls: list[Detection2D],
    pred_cls: list[Detection2D],
    iou_threshold: float,
) -> float:
    """Compute exact continuous all-point interpolated Average Precision for one class."""
    n_gt = len(gt_cls)
    if n_gt == 0:
        return 1.0 if not pred_cls else 0.0
    if not pred_cls:
        return 0.0

    gt_by_tile: dict[str, list[Detection2D]] = {}
    for g in gt_cls:
        gt_by_tile.setdefault(g.tile_stem, []).append(g)
    used_by_tile: dict[str, list[bool]] = {k: [False] * len(v) for k, v in gt_by_tile.items()}

    ordered = sorted(pred_cls, key=lambda d: d.confidence, reverse=True)
    tp_flags = np.zeros(len(ordered), dtype=np.float64)
    fp_flags = np.zeros(len(ordered), dtype=np.float64)

    for idx, pr in enumerate(ordered):
        gts = gt_by_tile.get(pr.tile_stem)
        if not gts:
            fp_flags[idx] = 1.0
            continue
        used = used_by_tile[pr.tile_stem]
        best_i = -1
        best_iou = iou_threshold
        for i, gt in enumerate(gts):
            if used[i]:
                continue
            iou = _detection_iou(gt, pr)
            if iou >= best_iou:
                best_iou = iou
                best_i = i
        if best_i >= 0:
            used[best_i] = True
            tp_flags[idx] = 1.0
        else:
            fp_flags[idx] = 1.0

    tp_cum = np.cumsum(tp_flags)
    fp_cum = np.cumsum(fp_flags)
    recalls = tp_cum / float(n_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))
    return ap


def evaluate_2d_split(
    split: str,
    gt_dets: list[Detection2D],
    pred_dets: list[Detection2D],
    *,
    conf_grid: tuple[float, ...],
    iou_threshold: float = 0.50,
    std_conf: float = 0.25,
    override_c_star: float | None = None,
) -> Eval2DSummary:
    """Evaluate 2D detections across ``conf_grid``, computing APs and selecting ``c_star_2d``."""
    sweep: list[Eval2DPoint] = []
    for conf in conf_grid:
        tp, fp, fn, _ = _match_2d_counts(
            gt_dets, pred_dets, conf_threshold=conf, iou_threshold=iou_threshold
        )
        p, r, f1 = _prf(tp, fp, fn)
        sweep.append(
            Eval2DPoint(
                conf_threshold=float(conf),
                tp=tp,
                fp=fp,
                fn=fn,
                precision=p,
                recall=r,
                f1=f1,
            )
        )

    if not sweep:
        zero_pt = Eval2DPoint(std_conf, 0, 0, len(gt_dets), 0.0, 0.0, 0.0)
        sweep = [zero_pt]

    if override_c_star is not None:
        c_star = float(override_c_star)
        tp_s, fp_s, fn_s, cls_counts = _match_2d_counts(
            gt_dets, pred_dets, conf_threshold=c_star, iou_threshold=iou_threshold
        )
        ps, rs, f1s = _prf(tp_s, fp_s, fn_s)
        best_pt = Eval2DPoint(c_star, tp_s, fp_s, fn_s, ps, rs, f1s)
    else:
        best_pt = max(
            sweep,
            key=lambda pt: (
                round(pt.f1, 12),
                round(pt.precision, 12),
                -abs(pt.conf_threshold - std_conf),
            ),
        )
        c_star = best_pt.conf_threshold
        _, _, _, cls_counts = _match_2d_counts(
            gt_dets, pred_dets, conf_threshold=c_star, iou_threshold=iou_threshold
        )

    tp_std, fp_std, fn_std, _ = _match_2d_counts(
        gt_dets, pred_dets, conf_threshold=std_conf, iou_threshold=iou_threshold
    )
    p_std, r_std, f1_std = _prf(tp_std, fp_std, fn_std)
    std_pt = Eval2DPoint(std_conf, tp_std, fp_std, fn_std, p_std, r_std, f1_std)

    # Per-class AP calculations (over all unthresholded predictions, as standard in COCO/YOLO)
    coco_ious = tuple(float(v) for v in np.round(np.linspace(0.50, 0.95, 10), 2))
    gt_by_cls: dict[str, list[Detection2D]] = {}
    pred_by_cls: dict[str, list[Detection2D]] = {}
    for g in gt_dets:
        gt_by_cls.setdefault(g.class_name, []).append(g)
    for p in pred_dets:
        pred_by_cls.setdefault(p.class_name, []).append(p)

    all_classes = sorted(set(gt_by_cls.keys()) | set(pred_by_cls.keys()) | set(cls_counts.keys()))
    per_class: dict[str, PerClass2DMetrics] = {}
    for cls_name in all_classes:
        g_list = gt_by_cls.get(cls_name, [])
        p_list = pred_by_cls.get(cls_name, [])
        ap30 = _compute_class_ap(g_list, p_list, 0.30)
        ap40 = _compute_class_ap(g_list, p_list, 0.40)
        ap50 = _compute_class_ap(g_list, p_list, 0.50)
        ap75 = _compute_class_ap(g_list, p_list, 0.75)
        ap_coco = float(np.mean([_compute_class_ap(g_list, p_list, thr) for thr in coco_ious]))
        ctp, cfp, cfn, cgt, cpred = cls_counts.get(cls_name, (0, 0, len(g_list), len(g_list), 0))
        cp, cr, cf1 = _prf(ctp, cfp, cfn)
        per_class[cls_name] = PerClass2DMetrics(
            class_name=cls_name,
            gt_count=cgt,
            pred_count=cpred,
            tp=ctp,
            fp=cfp,
            fn=cfn,
            precision=cp,
            recall=cr,
            f1=cf1,
            ap_30=ap30,
            ap_40=ap40,
            ap_50=ap50,
            ap_75=ap75,
            map_50_95=ap_coco,
        )

    gt_classes = [c for c in per_class.values() if c.gt_count > 0]
    macro_src = gt_classes if gt_classes else list(per_class.values())
    if macro_src:
        m_ap30 = float(np.mean([c.ap_30 for c in macro_src]))
        m_ap40 = float(np.mean([c.ap_40 for c in macro_src]))
        m_ap50 = float(np.mean([c.ap_50 for c in macro_src]))
        m_ap75 = float(np.mean([c.ap_75 for c in macro_src]))
        m_coco = float(np.mean([c.map_50_95 for c in macro_src]))
    else:
        m_ap30 = m_ap40 = m_ap50 = m_ap75 = m_coco = 0.0

    return Eval2DSummary(
        split=split,
        iou_threshold=iou_threshold,
        c_star_2d=c_star,
        best_point=best_pt,
        std_point=std_pt,
        sweep=tuple(sweep),
        per_class_at_c_star=per_class,
        ap_30=m_ap30,
        ap_40=m_ap40,
        ap_50=m_ap50,
        ap_75=m_ap75,
        map_50_95=m_coco,
    )
