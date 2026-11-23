"""ตัวเลขวัดผล (Acceptance Criteria ข้อ 6)"""
from __future__ import annotations

import numpy as np


def count_metrics(gt, pred) -> dict:
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    err = pred - gt
    return {
        "n_images": int(len(gt)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),                 # + = นับเกิน, - = นับขาด
        "exact_acc": float(np.mean(err == 0)),
    }


def match_points(gt_pts, pred_pts, radius: float) -> tuple[int, int, int]:
    """จับคู่แบบ greedy ตามระยะใกล้สุด ภายในรัศมี radius พิกเซล -> (TP, FP, FN)"""
    if not gt_pts or not pred_pts:
        return 0, len(pred_pts), len(gt_pts)
    g, p = np.asarray(gt_pts, float), np.asarray(pred_pts, float)
    d = np.linalg.norm(g[:, None, :] - p[None, :, :], axis=2)
    used_g, used_p, tp = set(), set(), 0
    for idx in np.argsort(d, axis=None):
        i, j = np.unravel_index(idx, d.shape)
        if d[i, j] > radius:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i); used_p.add(j); tp += 1
    return tp, len(p) - tp, len(g) - tp


def prf(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": prec, "recall": rec, "F1": f1}
