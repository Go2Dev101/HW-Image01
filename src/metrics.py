"""ตัวเลขวัดผลสำหรับ OMR

* ระดับช่อง (bubble): ช่องที่ฝน = positive -> precision / recall / F1
    - precision ต่ำ = ระบบเห็นรอยลบ/เงาเป็นการฝน
    - recall ต่ำ    = ระบบพลาดช่องที่ฝนจาง
* ระดับข้อ (question): อ่านชุดคำตอบของข้อนั้นถูกทั้งหมดหรือไม่ -> accuracy
  (นี่คือตัวเลขที่ "ผู้ใช้" สนใจ เพราะข้อที่อ่านผิดคือคะแนนนักเรียนที่ผิด)
* ระดับแผ่น: อ่านถูกครบทุกข้อ / หาตำแหน่งกระดาษไม่ได้
"""
from __future__ import annotations

from . import sheet


def compare(gt: list[str], pred: list[str]) -> dict:
    tp = fp = fn = correct = 0
    for g, p in zip(gt, pred):
        for ch in sheet.CHOICES:
            tp += (ch in g) and (ch in p)
            fp += (ch not in g) and (ch in p)
            fn += (ch in g) and (ch not in p)
        correct += g == p
    return {"TP": tp, "FP": fp, "FN": fn, "q_correct": correct, "q_total": len(gt)}


def summarise(rows: list[dict]) -> dict:
    """rows: ผลต่อภาพ (จาก compare + key 'ok')"""
    n = len(rows)
    tp = sum(r["TP"] for r in rows)
    fp = sum(r["FP"] for r in rows)
    fn = sum(r["FN"] for r in rows)
    qc = sum(r["q_correct"] for r in rows)
    qt = sum(r["q_total"] for r in rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n_sheets": n,
        "locate_fail_rate": sum(not r["ok"] for r in rows) / n if n else 0.0,
        "question_acc": qc / qt if qt else 0.0,
        "sheet_perfect_rate": sum(r["q_correct"] == r["q_total"] for r in rows) / n if n else 0.0,
        "bubble_precision": prec,
        "bubble_recall": rec,
        "bubble_F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }
