"""ภาพทั้งหมดบนโปสเตอร์ -> poster/assets/

    python poster/make_figures.py

ใช้โค้ด pipeline ตัวเดียวกับที่วัดผล (ไม่แก้พารามิเตอร์) แค่วาดผลให้เห็นชัดบนจอ
สีตามชุดสีของวิชา: ส้ม = ผลลัพธ์, เขียวน้ำทะเล = วิธีการ, แดง = ส่วนที่ผิด
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, pipeline, sheet  # noqa: E402

OUT = ROOT / "poster" / "assets"
REPO_URL = "https://github.com/Go2Dev101/HW-Image01"

# BGR
AMBER = (46, 150, 232)     # #e8962e
TEAL = (137, 143, 47)      # #2f8f89
RED = (61, 85, 200)        # #c8553d
INK = (48, 36, 31)         # #1f2430
GREY = (174, 161, 154)     # #9aa1ae

GT = data.load_gt().set_index("image")


def save(name: str, img: np.ndarray, q: int = 90):
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, q])


def crop_box(shape, pts, margin=0.10, aspect=0.8):
    """กรอบรอบจุดทั้งหมด + ขอบ แล้วขยายให้ได้สัดส่วน กว้าง/สูง = aspect (ไม่เกินภาพ)"""
    h, w = shape[:2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    cw, ch = x1 - x0, y1 - y0
    if cw / ch < aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    if cw > w:                       # ภาพไม่กว้างพอ: ลดทั้งสองด้านโดยคงสัดส่วน
        cw, ch = w, w / aspect
    if ch > h:
        cw, ch = h * aspect, h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(cx - cw / 2, 0, w - cw))
    y0 = int(np.clip(cy - ch / 2, 0, h - ch))
    return x0, y0, int(cw), int(ch)


def cut(img, box, width):
    x, y, w, h = box
    c = img[y:y + h, x:x + w]
    return cv2.resize(c, (width, int(round(width * h / w))), interpolation=cv2.INTER_AREA)


def bgr(img):
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def marker_quad(corners):
    """ขนาด marker ในภาพ ประมาณจากระยะระหว่างจุดศูนย์กลาง (แบบ: marker 60 / ระยะ 1060)"""
    side = np.linalg.norm(corners[1] - corners[0]) * sheet.MARKER_SIZE / (sheet.MARKER_CENTRES[1, 0] - sheet.MARKER_CENTRES[0, 0])
    return side


def draw_answers(warped, res, gt=None, thick=7):
    out = bgr(warped).copy()
    c = sheet.bubble_centres()
    for q, ans in enumerate(res.answers):
        for k, ch in enumerate(sheet.CHOICES):
            x, y = map(int, c[q, k])
            pred = ch in ans
            true = (ch in gt[q]) if gt is not None else pred
            if pred and true:
                col = AMBER
            elif pred != true:
                col = RED
            else:
                continue
            cv2.circle(out, (x, y), sheet.BUBBLE_R + 7, col, thick)
    return out


# ------------------------------------------------------------------ panel 1
def panel1():
    name = "S04_tilt.jpg"
    img = data.load_image(name)
    res = pipeline.run(img, "markers", keep_stages=True)
    box = crop_box(img.shape, res.corners, margin=0.12, aspect=0.75)
    save("p1_input.jpg", cut(img, box, 900))
    gt = GT.loc[name, "answers"]
    out = draw_answers(res.stages["2_warped"], res, gt)
    save("p1_output.jpg", cv2.resize(out, (900, int(900 * sheet.H / sheet.W)), interpolation=cv2.INTER_AREA))
    n_ok = sum(a == g for a, g in zip(res.answers, gt))
    print(f"panel 1: {name} {n_ok}/30")


# ------------------------------------------------------------------ panel 2
SAMPLES = [("S01_flat.jpg", "flat"), ("S06_tilt.jpg", "tilt"), ("S05_shadow.jpg", "shadow"),
           ("S01_dim.jpg", "dim"), ("S08_dim.jpg", "dim"), ("S07_shadow.jpg", "shadow")]


def panel2():
    for i, (name, _) in enumerate(SAMPLES):
        img = data.load_image(name)
        res = pipeline.run(img, "markers")
        box = crop_box(img.shape, res.corners, margin=0.30, aspect=0.8)
        save(f"p2_sample{i}.jpg", cut(img, box, 640))


# ------------------------------------------------------------------ panel 3
def panel3():
    name = "S08_shadow.jpg"
    img = data.load_image(name)
    p = pipeline.Params()
    m = pipeline.run(img, "markers", p, keep_stages=True)
    h = pipeline.run(img, "hough", p, keep_stages=True)
    assert m.ok and h.ok
    box = crop_box(img.shape, m.corners, margin=0.09, aspect=0.72)
    W = 620
    t = max(4, int(img.shape[1] / 300))

    save("p3_input.jpg", cut(img, box, W))
    save("p3_m_flat.jpg", cut(bgr(m.stages["M0_flatfield"]), box, W))

    thr = bgr(m.stages["M1_threshold"]).copy()
    s = marker_quad(m.corners) * 0.75
    for x, y in m.corners:
        cv2.rectangle(thr, (int(x - s), int(y - s)), (int(x + s), int(y + s)), AMBER, 3 * t)
    save("p3_m_otsu.jpg", cut(thr, box, W))

    save("p3_h_canny.jpg", cut(bgr(h.stages["H1_canny"]), box, W))

    # เส้นจาก HoughLinesP (พารามิเตอร์เดียวกับ pipeline) + กรอบที่เลือกได้
    grey = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), p.blur_ksize | 1)
    edges = cv2.dilate(cv2.Canny(grey, p.canny_lo, p.canny_hi), np.ones((3, 3), np.uint8))
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80,
                           minLineLength=p.hough_min_len * min(grey.shape), maxLineGap=p.hough_max_gap)
    vis = bgr(grey).copy()
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), TEAL, 2 * t)
    cv2.polylines(vis, [h.corners.astype(np.int32).reshape(-1, 1, 2)], True, AMBER, 3 * t)
    save("p3_h_hough.jpg", cut(vis, box, W))

    gt = GT.loc[name, "answers"]
    save("p3_warp.jpg", cv2.resize(bgr(m.stages["2_warped"]), (W, int(W * sheet.H / sheet.W)), interpolation=cv2.INTER_AREA))
    res = draw_answers(m.stages["2_warped"], m, gt)
    save("p3_result.jpg", cv2.resize(res, (W, int(W * sheet.H / sheet.W)), interpolation=cv2.INTER_AREA))
    print(f"panel 3: {name} M {sum(a == g for a, g in zip(m.answers, gt))}/30, "
          f"H {sum(a == g for a, g in zip(h.answers, gt))}/30")


# ------------------------------------------------------------------ panel 6
def bubble_crop(name, q_from, q_to, method="markers"):
    """แถวข้อ q_from..q_to (1-based, คอลัมน์เดียวกัน) หลัง warp + ค่า fill ใต้ทุกช่อง"""
    img = data.load_image(name)
    res = pipeline.run(img, method, keep_stages=True)
    gt = GT.loc[name, "answers"]
    out = draw_answers(res.stages["2_warped"], res, gt, thick=6)
    c = sheet.bubble_centres()
    r = sheet.BUBBLE_R
    for q in range(q_from - 1, q_to):
        for k, ch in enumerate(sheet.CHOICES):
            x, y = map(int, c[q, k])
            f = res.fill[q, k]
            wrong = (ch in gt[q]) != (ch in res.answers[q])
            col = RED if wrong else INK
            txt = f"{f:.2f}"
            (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            cv2.putText(out, txt, (x - tw // 2, y + r + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
    x0 = int(c[q_from - 1, 0, 0] - 2.6 * r - 40)
    x1 = int(c[q_from - 1, 4, 0] + 2.2 * r)
    y0 = int(c[q_from - 1, 0, 1] - 1.9 * r)
    y1 = int(c[q_to - 1, 0, 1] + r + 34)
    crop = out[y0:y1, x0:x1]
    return cv2.resize(crop, (720, int(720 * crop.shape[0] / crop.shape[1])), interpolation=cv2.INTER_CUBIC)


def panel6():
    # (a) S11_flat วิธี H: เส้นปลอมจากแสงสะท้อนบนโต๊ะ ถูกเลือกเป็นขอบกรอบ
    name = "S11_flat.jpg"
    img = data.load_image(name)
    p = pipeline.Params()
    grey = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), p.blur_ksize | 1)
    corners, err = pipeline.locate_hough(grey, p, {})
    edges = cv2.dilate(cv2.Canny(grey, p.canny_lo, p.canny_hi), np.ones((3, 3), np.uint8))
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80,
                           minLineLength=p.hough_min_len * min(grey.shape), maxLineGap=p.hough_max_gap)
    vis = img.copy()
    t = max(4, int(img.shape[1] / 300))
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), TEAL, 2 * t)
    cv2.polylines(vis, [corners.astype(np.int32).reshape(-1, 1, 2)], True, RED, 3 * t)
    res = pipeline.run(img, "hough")
    print(f"panel 6a: {name} hough ok={res.ok} ({res.error})")
    # ส่วนล่างของกระดาษ (มุมล่างของกรอบผิด) + แสงสะท้อนใต้กระดาษ
    bottom = corners[np.argsort(corners[:, 1])[2:]]
    pts = np.vstack([bottom, bottom - [0, img.shape[0] * 0.30], [[bottom[:, 0].mean(), img.shape[0] - 1]]])
    box = crop_box(img.shape, pts, margin=0.02, aspect=1.2)
    save("p6_glare.jpg", cut(vis, box, 720))

    save("p6_lightfill.jpg", bubble_crop("S12_shadow.jpg", 11, 14))
    save("p6_context.jpg", bubble_crop("S09_tilt.jpg", 26, 29))


# ------------------------------------------------------------------ panel 8
def qr():
    import qrcode
    q = qrcode.QRCode(border=1, box_size=12)
    q.add_data(REPO_URL)
    q.make(fit=True)
    q.make_image(fill_color="#1f2430", back_color="white").save(OUT / "qr.png")


if __name__ == "__main__":
    panel1()
    panel2()
    panel3()
    panel6()
    qr()
    print("->", OUT.relative_to(ROOT))
