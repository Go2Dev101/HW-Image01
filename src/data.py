"""โหลดชุดข้อมูล เฉลย และการแบ่ง dev/test"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMAGES = DATA / "images"
GT_CSV = DATA / "ground_truth.csv"
ANN_DIR = DATA / "annotations"


def load_gt() -> pd.DataFrame:
    """ground_truth.csv: image,count,split,condition"""
    df = pd.read_csv(GT_CSV)
    missing = {"image", "count", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"ground_truth.csv ขาดคอลัมน์ {missing}")
    bad = set(df["split"]) - {"dev", "test"}
    if bad:
        raise ValueError(f"split ต้องเป็น dev หรือ test เท่านั้น เจอ {bad}")
    return df


def load_image(name: str):
    img = cv2.imread(str(IMAGES / name))
    if img is None:
        raise FileNotFoundError(IMAGES / name)
    return img


def load_points(name: str):
    """เฉลยระดับวัตถุ (ไม่บังคับ): data/annotations/<ชื่อภาพ>.csv คอลัมน์ x,y"""
    f = ANN_DIR / (Path(name).stem + ".csv")
    if not f.exists():
        return None
    return list(pd.read_csv(f)[["x", "y"]].itertuples(index=False, name=None))
