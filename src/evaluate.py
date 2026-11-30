"""วัดผลบน dev หรือ test และเปรียบเทียบสองวิธี (มุมของเราแบบ C)

    python -m src.evaluate --split dev                 # ใช้ระหว่างปรับพารามิเตอร์
    python -m src.evaluate --split test                # ครั้งสุดท้าย -> ตัวเลขที่รายงาน
    python -m src.evaluate --split test --method hough # วิธีเดียว

ห้ามปรับพารามิเตอร์โดยดูผล test (หัก 10 คะแนนถ้าข้อมูลรั่วโดยไม่ระบุ)
หมายเหตุ: ถ้าหาตำแหน่งกระดาษไม่ได้ ทุกข้อในแผ่นนั้นนับว่า "ผิด" (ไม่ตัดทิ้ง)
"""
from __future__ import annotations

import argparse
import json
import shutil

import cv2
import pandas as pd

from . import data, metrics, pipeline, sheet

RESULTS = data.ROOT / "results"


def evaluate(split: str, method: str, params: pipeline.Params, save: bool = True,
             worst_k: int = 5) -> dict:
    gt = data.load_gt()
    gt = gt[gt["split"] == split]
    if gt.empty:
        raise SystemExit(f"ไม่มีภาพใน split '{split}' — ใส่เฉลยใน data/ground_truth.csv ก่อน")

    rows = []
    for r in gt.itertuples():
        res = pipeline.run(data.load_image(r.image), method, params)
        pred = res.answers if res.ok else ["?"] * sheet.N_Q   # "?" ไม่ตรงกับเฉลยใดๆ
        cmp_ = metrics.compare(r.answers, [a if a != "?" else "" for a in pred])
        if not res.ok:   # แผ่นที่หาไม่เจอ: ทุกข้อผิด
            cmp_["q_correct"] = 0
        rows.append({"image": r.image, "condition": r.condition, "ok": res.ok, "error": res.error,
                     "pred": data.format_answers(pred) if res.ok else "", **cmp_})

    df = pd.DataFrame(rows)
    out = {"split": split, "method": method, "params": params.to_dict(),
           "overall": metrics.summarise(rows)}
    if df["condition"].astype(bool).any():
        out["by_condition"] = {c: metrics.summarise(g.to_dict("records"))
                               for c, g in df.groupby("condition")}

    if save:
        RESULTS.mkdir(exist_ok=True)
        df.to_csv(RESULTS / f"{split}_{method}_predictions.csv", index=False)
        (RESULTS / f"{split}_{method}_metrics.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False))
        _save_failures(df, gt, split, method, params, worst_k)
    return out


def _save_failures(df, gt, split, method, params, k):
    """เก็บภาพแผ่นที่ผิดมากสุด -> วัตถุดิบหัวข้อ 'กรณีที่ล้มเหลว'"""
    d = RESULTS / "failures" / f"{split}_{method}"
    shutil.rmtree(d, ignore_errors=True)   # ล้างผลรอบก่อน ไม่ให้ภาพเก่าปนกับรอบนี้
    d.mkdir(parents=True)
    df = df.assign(wrong=df["q_total"] - df["q_correct"])
    gtmap = dict(zip(gt["image"], gt["answers"]))
    for r in df.sort_values("wrong", ascending=False).head(k).itertuples():
        if r.wrong == 0:
            break
        img = data.load_image(r.image)
        res = pipeline.run(img, method, params, keep_stages=True)
        if res.ok:
            vis = pipeline.draw_warped(res.stages["2_warped"], res, gtmap[r.image])
        else:   # หาไม่เจอ: บันทึกภาพขั้นที่พัง
            vis = res.stages.get("H2_hough", res.stages.get("M1_threshold", img))
        cv2.imwrite(str(d / f"wrong{r.wrong:02d}_{r.image.rsplit('.', 1)[0]}.png"), vis)


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    keys = ["locate_fail_rate", "question_acc", "sheet_perfect_rate",
            "bubble_precision", "bubble_recall", "bubble_F1"]
    return pd.DataFrame({m: {k: r["overall"][k] for k in keys} for m, r in results.items()}).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--method", choices=[*pipeline.METHODS, "both"], default="both")
    a = ap.parse_args()
    methods = pipeline.METHODS if a.method == "both" else (a.method,)
    results = {m: evaluate(a.split, m, pipeline.Params()) for m in methods}
    table = comparison_table(results)
    print(f"\n=== {a.split} ===")
    print(table.round(4).to_string())
    for m, r in results.items():
        if "by_condition" in r:
            print(f"\n[{m}] question_acc by condition:")
            for c, s in r["by_condition"].items():
                print(f"  {c:12s} {s['question_acc']:.4f}  (locate fail {s['locate_fail_rate']:.2f})")
    table.to_csv(RESULTS / f"{a.split}_comparison.csv")


if __name__ == "__main__":
    main()
