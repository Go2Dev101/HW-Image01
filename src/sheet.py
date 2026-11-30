"""แบบกระดาษคำตอบ (ออกแบบเอง) — ทุกพิกัดอยู่ใน "ระบบพิกัดมาตรฐาน" A4 ที่ 150 dpi

กระดาษมีสองสิ่งไว้ระบุตำแหน่ง เพื่อเทียบสองวิธี (มุมของเราแบบ C):
  * สี่เหลี่ยมทึบ 4 มุม (markers)        -> วิธี M
  * กรอบหนาล้อมตารางคำตอบ (border)       -> วิธี H (Hough line)

    python -m src.sheet            # สร้าง sheet/answer_sheet.png (300 dpi) ไว้พิมพ์
"""
from __future__ import annotations

import cv2
import numpy as np

W, H = 1240, 1754                 # A4 @ 150 dpi
N_Q, CHOICES = 30, "ABCDE"
ROWS_PER_COL = 15

MARKER_SIZE = 60
MARKER_CENTRES = np.float32([[90, 90], [1150, 90], [1150, 1664], [90, 1664]])  # TL TR BR BL

BORDER_THICK = 6
BORDER = (160, 260, 1080, 1600)   # x0, y0, x1, y1 (กึ่งกลางเส้น)
# มุมด้าน "ใน" ของกรอบ ซึ่งเป็นขอบที่วิธี H ตรวจเจอ
_t = BORDER_THICK / 2
BORDER_INNER = np.float32([[BORDER[0] + _t, BORDER[1] + _t], [BORDER[2] - _t, BORDER[1] + _t],
                           [BORDER[2] - _t, BORDER[3] - _t], [BORDER[0] + _t, BORDER[3] - _t]])

BUBBLE_R = 22
COL_X = (300, 720)                # x ของตัวเลือก A ในแต่ละคอลัมน์
CHOICE_DX = 70
ROW_Y0, ROW_DY = 360, 82


def bubble_centres() -> np.ndarray:
    """คืน array (N_Q, 5, 2) ของจุดศูนย์กลางวงกลมแต่ละช่อง"""
    out = np.zeros((N_Q, len(CHOICES), 2), np.float32)
    for q in range(N_Q):
        col, row = divmod(q, ROWS_PER_COL)
        for c in range(len(CHOICES)):
            out[q, c] = (COL_X[col] + c * CHOICE_DX, ROW_Y0 + row * ROW_DY)
    return out


def render(scale: float = 1.0) -> np.ndarray:
    """วาดกระดาษเปล่า (ขาวดำ) ที่ขนาด scale เท่าของพิกัดมาตรฐาน"""
    s = scale
    img = np.full((int(H * s), int(W * s)), 255, np.uint8)
    P = lambda x, y: (int(round(x * s)), int(round(y * s)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    m = MARKER_SIZE / 2
    for cx, cy in MARKER_CENTRES:
        cv2.rectangle(img, P(cx - m, cy - m), P(cx + m, cy + m), 0, -1)

    cv2.putText(img, "ICE 415 - Answer Sheet", P(180, 120), font, 1.1 * s, 0, max(1, int(2 * s)))
    cv2.putText(img, "Name ______________________   ID ____________", P(180, 200), font, 0.8 * s, 0,
                max(1, int(2 * s)))
    cv2.rectangle(img, P(BORDER[0], BORDER[1]), P(BORDER[2], BORDER[3]), 0, max(1, int(BORDER_THICK * s)))

    centres = bubble_centres()
    for col in range(2):
        for c, ch in enumerate(CHOICES):
            x = COL_X[col] + c * CHOICE_DX
            cv2.putText(img, ch, P(x - 10, ROW_Y0 - 45), font, 0.8 * s, 0, max(1, int(2 * s)))
    for q in range(N_Q):
        x0, y0 = centres[q, 0]
        cv2.putText(img, f"{q + 1:2d}", P(x0 - 105, y0 + 10), font, 0.8 * s, 0, max(1, int(2 * s)))
        for x, y in centres[q]:
            cv2.circle(img, P(x, y), int(BUBBLE_R * s), 0, max(1, int(2 * s)), cv2.LINE_AA)
    return img


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "sheet"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "answer_sheet.png"), render(2.0))   # 300 dpi สำหรับพิมพ์ A4
    print("saved sheet/answer_sheet.png (พิมพ์ A4 แบบ 100% / actual size)")
