"""Image-processing pipeline (แกนหลักของโครงงาน).

แทนที่ตัวอย่างด้านล่างด้วย pipeline ของโจทย์ที่เลือก
ทุกขั้นควรมีคอมเมนต์หนึ่งบรรทัดว่า "ทำไมเลือกวิธีนี้ ไม่เลือกวิธีอื่น"
(ใช้ตรงๆ ในรายงานหัวข้อ 3 และโพสเตอร์ช่อง 3)

ห้ามใช้โมเดล deep learning สำเร็จรูปเป็นแกนหลัก (Acceptance Criteria ข้อ 4)
ถ้าจะใช้เป็น baseline ให้เขียนแยกไว้ใน baseline.py
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np


@dataclass
class Params:
    """พารามิเตอร์ทั้งหมดอยู่ที่เดียว เพื่อให้ sweep.py ปรับและบันทึกได้"""
    blur_ksize: int = 5          # median blur: ลด noise แต่รักษาขอบ
    min_area: int = 50           # ตัด component ที่เล็กกว่านี้ (noise)
    morph_ksize: int = 3         # opening เพื่อแยกวัตถุที่ติดกันเล็กน้อย

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    count: int
    points: list[tuple[float, float]] = field(default_factory=list)  # จุดศูนย์กลางวัตถุ (x, y)
    stages: dict[str, np.ndarray] = field(default_factory=dict)       # ภาพแต่ละขั้น สำหรับโพสเตอร์


def run(img_bgr: np.ndarray, p: Params | None = None, keep_stages: bool = False) -> Result:
    """ตัวอย่าง pipeline: grey -> median blur -> Otsu -> opening -> connected components"""
    p = p or Params()
    stages: dict[str, np.ndarray] = {}

    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Median แทน Gaussian: ลบ salt-and-pepper ได้ดีกว่าและไม่เบลอขอบมาก
    blur = cv2.medianBlur(grey, p.blur_ksize | 1)
    # Otsu: ไม่ต้องตั้ง threshold เองเมื่อแสงเปลี่ยนระหว่างภาพ
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.morph_ksize, p.morph_ksize))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

    n, _, stats, centroids = cv2.connectedComponentsWithStats(opened)
    points = [
        (float(cx), float(cy))
        for i, (cx, cy) in enumerate(centroids)
        if i > 0 and stats[i, cv2.CC_STAT_AREA] >= p.min_area
    ]

    if keep_stages:
        stages = {"1_grey": grey, "2_blur": blur, "3_threshold": mask, "4_opening": opened}
    return Result(count=len(points), points=points, stages=stages)


def draw(img_bgr: np.ndarray, res: Result, gt_points=None) -> np.ndarray:
    """วาดผลลัพธ์: เขียว = ระบบตอบ, แดง = เฉลย (ถ้ามี)"""
    out = img_bgr.copy()
    for x, y in gt_points or []:
        cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    for x, y in res.points:
        cv2.circle(out, (int(x), int(y)), 8, (0, 200, 0), 2)
    cv2.putText(out, f"pred={res.count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
    return out
