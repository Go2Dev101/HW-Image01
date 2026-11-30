"""สร้าง "ภาพถ่ายจำลอง" ของกระดาษคำตอบ สำหรับทดสอบว่าโค้ดทำงาน (smoke test) เท่านั้น

!! ห้ามใช้เป็นชุดข้อมูลในรายงาน — คู่มือกำหนดให้ใช้ภาพที่ถ่ายเอง !!

    python tools/synth.py OUT_DIR --n 20

สร้าง OUT_DIR/images/*.jpg และ OUT_DIR/ground_truth.csv (รูปแบบเดียวกับ data/)
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import sheet  # noqa: E402

CONDITIONS = ("flat", "tilt", "shadow", "dim")


def random_answers(rng: random.Random) -> list[str]:
    out = []
    for _ in range(sheet.N_Q):
        u = rng.random()
        if u < 0.08:
            out.append("")                                   # ไม่ตอบ
        elif u < 0.13:
            out.append("".join(sorted(rng.sample(sheet.CHOICES, 2))))  # ฝนสองช่อง
        else:
            out.append(rng.choice(sheet.CHOICES))
    return out


def fill_sheet(ans: list[str], rng: random.Random, scale=2.0) -> np.ndarray:
    img = sheet.render(scale)
    centres = sheet.bubble_centres() * scale
    r = sheet.BUBBLE_R * scale
    for q, a in enumerate(ans):
        for c, ch in enumerate(sheet.CHOICES):
            x, y = centres[q, c]
            if ch in a:   # ฝนดินสอ: เทา ไม่เต็มวงเสมอไป
                tone = rng.randint(40, 120)
                rr = r * rng.uniform(0.7, 0.95)
                cv2.circle(img, (int(x + rng.uniform(-3, 3)), int(y + rng.uniform(-3, 3))),
                           int(rr), tone, -1, cv2.LINE_AA)
            elif rng.random() < 0.03:   # รอยลบจางๆ
                cv2.circle(img, (int(x), int(y)), int(r * 0.6), rng.randint(200, 230), -1)
    return img


def photograph(page: np.ndarray, cond: str, rng: random.Random) -> np.ndarray:
    ph, pw = page.shape
    out_w, out_h = 1600, 2000
    bg = np.full((out_h, out_w, 3), [rng.randint(60, 160)] * 3, np.uint8)
    bg = cv2.add(bg, np.random.default_rng(rng.randint(0, 1 << 30)).integers(0, 25, bg.shape, dtype=np.uint8))
    s = rng.uniform(0.75, 0.85) * min(out_w / pw, out_h / ph)
    cx, cy = out_w / 2 + rng.uniform(-60, 60), out_h / 2 + rng.uniform(-60, 60)
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = np.float32([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]]) * s
    ang = np.deg2rad(rng.uniform(-4, 4) if cond != "tilt" else rng.uniform(-15, 15))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = dst @ R.T + [cx, cy]
    if cond == "tilt":   # perspective: ขอบบนแคบกว่าขอบล่าง
        k = rng.uniform(0.05, 0.12) * pw * s
        dst[0, 0] += k; dst[1, 0] -= k
    dst += np.float32([[rng.uniform(-8, 8), rng.uniform(-8, 8)] for _ in range(4)])
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    page3 = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    warped = cv2.warpPerspective(page3, M, (out_w, out_h))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (out_w, out_h))
    img = np.where(mask[..., None] > 0, warped, bg).astype(np.float32)

    # แสง
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    gain = 1 - 0.15 * (xx / out_w)               # แสงไม่สม่ำเสมอเล็กน้อยเสมอ
    if cond == "shadow":                          # เงามือ/โทรศัพท์บังครึ่งภาพ
        a, b = rng.uniform(-1, 1), rng.uniform(0.3, 0.7)
        edge = (yy / out_h - b - a * (xx / out_w - 0.5))
        gain *= np.where(edge > 0, rng.uniform(0.45, 0.6), 1.0)
        gain = cv2.GaussianBlur(gain, (0, 0), 25)
    if cond == "dim":
        gain *= rng.uniform(0.35, 0.5)
    img *= gain[..., None]
    img *= np.float32([rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.0), 1.0])  # โทนสีอุ่น/เย็น
    img += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 4 if cond != "dim" else 8, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.n):
        cond = CONDITIONS[i % len(CONDITIONS)]
        ans = random_answers(rng)
        name = f"synth_{i:03d}_{cond}.jpg"
        cv2.imwrite(str(out / "images" / name), photograph(fill_sheet(ans, rng), cond, rng),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        split = "test" if i % 3 == 2 else "dev"
        rows.append([name, split, cond, "|".join(x or "-" for x in ans)])
    with open(out / "ground_truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "condition", "answers"])
        w.writerows(rows)
    print(f"{a.n} synthetic images -> {out}")


if __name__ == "__main__":
    main()
