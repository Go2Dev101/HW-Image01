"""โหลดชุดข้อมูลและเฉลย

data/ground_truth.csv คอลัมน์:
    image      ชื่อไฟล์ใน data/images/
    sheet      รหัสแผ่น (S01, S02, ...) — แผ่นเดียวกันถ่ายหลายสภาพ
    split      dev หรือ test (แบ่งตามแผ่น)
    condition  สภาพการถ่าย เช่น flat / tilt / shadow / dim
    answers    คำตอบจริง 30 ข้อ คั่นด้วย |   ว่าง = "-"   ฝนหลายช่อง = "AC"
               ตัวอย่าง: A|C|-|BD|E|...
"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from . import sheet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMAGES = DATA / "images"
GT_CSV = DATA / "ground_truth.csv"


def parse_answers(s: str) -> list[str]:
    parts = [("" if a.strip() == "-" else "".join(sorted(a.strip().upper()))) for a in str(s).split("|")]
    if len(parts) != sheet.N_Q:
        raise ValueError(f"คำตอบต้องมี {sheet.N_Q} ข้อ แต่มี {len(parts)}: {s[:40]}...")
    bad = set("".join(parts)) - set(sheet.CHOICES)
    if bad:
        raise ValueError(f"ตัวเลือกไม่ถูกต้อง {bad}")
    return parts


def format_answers(ans: list[str]) -> str:
    return "|".join(a or "-" for a in ans)


def load_gt() -> pd.DataFrame:
    df = pd.read_csv(GT_CSV, dtype=str).fillna("")
    missing = {"image", "split", "answers"} - set(df.columns)
    if missing:
        raise ValueError(f"ground_truth.csv ขาดคอลัมน์ {missing}")
    bad = set(df["split"]) - {"dev", "test"}
    if bad:
        raise ValueError(f"split ต้องเป็น dev หรือ test เท่านั้น เจอ {bad}")
    # แผ่นเดียวกันถ่ายหลายสภาพแสง -> ต้องแบ่ง dev/test "ตามแผ่น" ไม่ใช่ตามภาพ
    # ไม่งั้นรูปแบบคำตอบเดียวกันอยู่ทั้งสองชุด = ข้อมูลรั่ว
    if "sheet" in df and df["sheet"].astype(bool).all():
        leak = set(df.loc[df["split"] == "dev", "sheet"]) & set(df.loc[df["split"] == "test", "sheet"])
        if leak:
            raise ValueError(f"แผ่น {sorted(leak)} อยู่ทั้ง dev และ test — แบ่งตามแผ่น")
    df["answers"] = df["answers"].map(parse_answers)
    if "condition" not in df:
        df["condition"] = ""
    return df


def load_image(name: str):
    img = cv2.imread(str(IMAGES / name))
    if img is None:
        raise FileNotFoundError(IMAGES / name)
    return img
