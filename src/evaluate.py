"""รันระบบบนชุด dev หรือ test แล้วบันทึกตัวเลข + ภาพกรณีที่ผิดมากที่สุด

    python -m src.evaluate --split dev          # ใช้ระหว่างปรับพารามิเตอร์
    python -m src.evaluate --split test         # รันครั้งสุดท้าย ตัวเลขนี้ใส่รายงาน/โพสเตอร์

ห้ามปรับพารามิเตอร์โดยดูผล test (rubric ค. / หัก 10 คะแนนถ้าข้อมูลรั่ว)
"""
from __future__ import annotations

import argparse
import json

import cv2
import pandas as pd

from . import data, metrics, pipeline

RESULTS = data.ROOT / "results"


def evaluate(split: str, params: pipeline.Params, radius: float = 15, worst_k: int = 5,
             save: bool = True) -> dict:
    gt = data.load_gt()
    gt = gt[gt["split"] == split]
    if gt.empty:
        raise SystemExit(f"ไม่มีภาพใน split '{split}'")

    rows, tp = [], [0, 0, 0]
    have_pts = True
    for r in gt.itertuples():
        img = data.load_image(r.image)
        res = pipeline.run(img, params)
        gt_pts = data.load_points(r.image)
        row = {"image": r.image, "gt": r.count, "pred": res.count,
               "abs_err": abs(res.count - r.count),
               "condition": getattr(r, "condition", "")}
        if gt_pts is None:
            have_pts = False
        else:
            t = metrics.match_points(gt_pts, res.points, radius)
            tp = [a + b for a, b in zip(tp, t)]
            row.update(TP=t[0], FP=t[1], FN=t[2])
        rows.append(row)

    df = pd.DataFrame(rows)
    out = {"split": split, "params": params.to_dict(),
           "count": metrics.count_metrics(df["gt"], df["pred"])}
    if have_pts:
        out["detection"] = {"radius_px": radius, **metrics.prf(*tp)}
    if "condition" in df and df["condition"].astype(str).str.len().any():
        out["by_condition"] = {
            c: metrics.count_metrics(g["gt"], g["pred"]) for c, g in df.groupby("condition")
        }

    if save:
        RESULTS.mkdir(exist_ok=True)
        df.to_csv(RESULTS / f"{split}_predictions.csv", index=False)
        (RESULTS / f"{split}_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
        # ภาพที่ผิดมากที่สุด -> วัตถุดิบสำหรับหัวข้อ "กรณีที่ล้มเหลว"
        fail_dir = RESULTS / "failures" / split
        fail_dir.mkdir(parents=True, exist_ok=True)
        for r in df.sort_values("abs_err", ascending=False).head(worst_k).itertuples():
            if r.abs_err == 0:
                break
            img = data.load_image(r.image)
            vis = pipeline.draw(img, pipeline.run(img, params), data.load_points(r.image))
            cv2.imwrite(str(fail_dir / f"err{r.abs_err}_{r.image}"), vis)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--radius", type=float, default=15, help="รัศมีจับคู่จุด (พิกเซล)")
    ap.add_argument("--worst", type=int, default=5)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.split, pipeline.Params(), a.radius, a.worst),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
