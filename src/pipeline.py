"""Pipeline อ่านกระดาษคำตอบ OMR

    ภาพถ่าย -> [หาตำแหน่งกระดาษ: วิธี M หรือ H] -> homography -> warp เป็นพิกัดมาตรฐาน
            -> วัดความเข้มในแต่ละวงกลม -> threshold -> คำตอบ

มุมของเรา (แบบ C / F4): ขั้น "หาตำแหน่งกระดาษ" มีสองวิธี ใช้ขั้นอื่นร่วมกันทั้งหมด
  * markers : threshold + contour หา 4 สี่เหลี่ยมทึบที่มุม
  * hough   : Canny + HoughLinesP หาเส้นกรอบตาราง แล้วหาจุดตัด 4 มุม
ทุกขั้นมีคอมเมนต์ "ทำไมเลือกวิธีนี้" สำหรับรายงานหัวข้อ 3
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from . import sheet

METHODS = ("markers", "hough")


@dataclass
class Params:
    blur_ksize: int = 5            # median blur ก่อน threshold/Canny: ลบ noise จุดๆ โดยไม่เบลอขอบ
    # --- วิธี M ---
    marker_min_area: float = 1e-4  # สัดส่วนพื้นที่ภาพ: ตัดจุดเล็ก (ตัวอักษร)
    marker_max_area: float = 2e-2  # ตัดวัตถุใหญ่ (ขอบโต๊ะ เงา)
    marker_min_solidity: float = 0.85
    marker_select: int = 1         # 1 = เลือกชุด marker 4 อันที่วงกลมตรงแบบที่สุด, 0 = จุดปลายสุด (ไว้เทียบ ablation)
    marker_max_cands: int = 10     # จำนวนผู้สมัคร marker สูงสุดที่ลองจัดชุด (เรียงตามพื้นที่)
    marker_area_ratio: float = 5.0 # marker ทั้ง 4 อันต้องมีพื้นที่ต่างกันไม่เกินกี่เท่า (dev: ภาพ tilt มุมต่ำ marker ใกล้/ไกลต่างกัน 3.1 เท่า)
    hough_paper_mask: int = 1      # 1 = ใช้เฉพาะเส้นที่อยู่บนกระดาษ (convex hull ของก้อนสว่างใหญ่สุด), 0 = ทุกเส้นในภาพ
    hough_center: int = 1          # 1 = ด้านในของกรอบ = ก้อนกระดาษสว่างที่ใหญ่สุด, 0 = จุดศูนย์กลางหมึก (ไว้เทียบ)
    marker_norm: int = 1           # 1 = แก้แสงพื้นหลังก่อน threshold, 0 = Otsu ทั้งภาพ (ไว้เทียบ ablation)
    marker_bg_frac: float = 0.08   # หน้าต่างประมาณพื้นหลัง เทียบกับด้านสั้นของภาพ (ต้องใหญ่กว่า marker)
    # --- วิธี H ---
    # 20/60: ค่ากลางของช่วงที่อ่านถูกครบทั้ง 4 ภาพจริงบน dev (ใช้ได้ตั้งแต่ 10/30 ถึง 30/90)
    # ค่าเดิม 50/150 พลาดเส้นกรอบเมื่อภาพมืด (กรอบต่างจากกระดาษแค่ ~13 ระดับเทา)
    canny_lo: int = 20
    canny_hi: int = 60
    hough_min_len: float = 0.25    # ความยาวเส้นขั้นต่ำ เทียบกับด้านสั้นของภาพ
    hough_max_gap: int = 20
    max_shape_dev: float = 1.25    # สัดส่วนกว้าง/สูงที่หาได้ ต้องไม่ต่างจากแบบเกินกี่เท่า
    max_orient_ratio: float = 0.6  # คะแนนทิศรองต้องต่ำกว่าทิศแรกอย่างน้อยเท่านี้ ไม่งั้นปฏิเสธ
    min_ring_score: float = 8.0    # คะแนนวงกลมตรงแบบขั้นต่ำ (ระดับเทา 0–255) ไม่ผ่าน = หาทิศไม่ได้
    # --- อ่านช่อง ---
    inner_r: float = 0.6           # วัดเฉพาะวงในของช่อง (กันเส้นวงกลมที่พิมพ์ไว้)
    fill_thresh: float = 0.16     # เลือกจาก dev sweep (0.08–0.30): สูงสุดที่ 0.16, ช่วงดี 0.15–0.19; ช่องว่างใน dev สูงสุด 0.150

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    ok: bool                                   # หาตำแหน่งกระดาษได้หรือไม่
    answers: list[str] = field(default_factory=list)   # ต่อข้อ: "" = ว่าง, "B", "AC" = ฝนหลายช่อง
    fill: np.ndarray | None = None             # (N_Q, 5) ค่าความเข้มของทุกช่อง
    corners: np.ndarray | None = None          # 4 จุดที่หาได้ในภาพต้นฉบับ
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    error: str = ""


# ---------------------------------------------------------------- utilities
def _order_corners(pts: np.ndarray) -> np.ndarray:
    """เลือกจุดมุมสุด 4 จุด เรียงเป็น TL, TR, BR, BL ด้วยผลบวก/ผลต่างของพิกัด"""
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def _intersect(l1, l2):
    """จุดตัดของเส้นในรูป (vx, vy, x0, y0)"""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]], float)
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t, _ = np.linalg.solve(A, [x2 - x1, y2 - y1])
    return x1 + t * vx1, y1 + t * vy1


# ---------------------------------------------------------------- วิธี M
def _flatfield(grey: np.ndarray, p: Params) -> np.ndarray:
    """แก้แสงไม่สม่ำเสมอ: ประมาณความสว่างพื้นหลัง (กระดาษ) แล้วหารออก
    morphological closing ด้วยหน้าต่าง "ใหญ่กว่า marker" จะลบวัตถุมืดเล็กๆ (marker, ตัวอักษร,
    วงกลม) ทิ้ง เหลือเฉพาะการไล่ระดับของแสง -> กระดาษในเงาและนอกเงากลับมาสว่างเท่ากัน
    Otsu ทั้งภาพ (ไม่ทำขั้นนี้) รวมส่วนมืดของภาพเป็นก้อนเดียวและกลืน marker"""
    scale = 4                                              # ทำที่ 1/4 ขนาด: เร็วกว่ามาก ผลเท่ากัน
    small = cv2.resize(grey, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    k = max(3, int(p.marker_bg_frac * min(small.shape)) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), k / 4), (grey.shape[1], grey.shape[0]),
                    interpolation=cv2.INTER_LINEAR)
    return np.clip(grey.astype(np.float32) / (bg.astype(np.float32) + 1e-6) * 200, 0, 255).astype(np.uint8)


def locate_markers(grey: np.ndarray, p: Params, stages: dict):
    if p.marker_norm:
        grey_t = _flatfield(grey, p)
        stages["M0_flatfield"] = grey_t
    else:
        grey_t = grey
    # Otsu: แสงต่างกันทุกภาพ ให้หาค่า threshold เองจาก histogram
    _, bw = cv2.threshold(grey_t, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    stages["M1_threshold"] = bw
    # RETR_LIST ไม่ใช่ EXTERNAL: ถ้าพื้นโต๊ะมืด มันกลายเป็น foreground ล้อมกระดาษ
    # แล้ว marker จะเป็น contour "ชั้นใน" ที่ EXTERNAL มองไม่เห็น
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_img = grey.shape[0] * grey.shape[1]
    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        if not (p.marker_min_area * area_img <= a <= p.marker_max_area * area_img):
            continue
        hull_a = cv2.contourArea(cv2.convexHull(c))
        approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        x, y, w, h = cv2.boundingRect(c)
        # สี่เหลี่ยมทึบ: 4 มุม, ทึบ (solidity สูง), กว้าง≈สูง  — วงกลมที่ฝนจะมีมุมมากกว่า 4
        if len(approx) == 4 and hull_a and a / hull_a >= p.marker_min_solidity and 0.6 < w / h < 1.6:
            M = cv2.moments(c)
            cands.append((M["m10"] / M["m00"], M["m01"] / M["m00"], a))
    if len(cands) < 4:
        return None, f"พบ marker {len(cands)} อัน (ต้องการ 4)"
    if p.marker_select:
        return _pick_markers(grey, cands, p)
    # วิธีเดิม: เลือกผู้สมัครที่อยู่ปลายสุดในแต่ละทิศ (พังเมื่อมีวัตถุสี่เหลี่ยมอื่นไกลกว่า marker จริง)
    quad = _order_corners(np.float32(cands)[:, :2])
    if len({tuple(q) for q in quad}) < 4:
        return None, "marker ซ้ำกัน (ไม่เป็นรูปสี่เหลี่ยม)"
    return quad, ""


def _pick_markers(grey: np.ndarray, cands: list, p: Params):
    """ลองทุกชุด 4 อันจากผู้สมัคร แล้วเลือกชุดที่ "ตรงแบบกระดาษ" ที่สุด
    กรองก่อนด้วยของถูก: ขนาดใกล้เคียงกัน, เป็นสี่เหลี่ยมนูน, สัดส่วนใกล้แบบ
    แล้วให้คะแนนด้วยความตรงของวงกลมหลัง warp (ตัวเดียวกับที่ใช้หาทิศ)
    ลายบนโต๊ะ/กระดาษแผ่นข้างๆ อาจเป็นสี่เหลี่ยมดำเหมือนกัน แต่ไม่ทำให้วงกลมตรงแบบ"""
    cs = sorted(cands, key=lambda t: -t[2])[:p.marker_max_cands]
    best = None
    for combo in itertools.combinations(range(len(cs)), 4):
        areas = [cs[i][2] for i in combo]
        if max(areas) > p.marker_area_ratio * min(areas):
            continue
        pts = np.float32([cs[i][:2] for i in combo])
        if len(cv2.convexHull(pts)) < 4:
            continue
        quad = _order_corners(pts)
        if len({tuple(q) for q in quad}) < 4:
            continue
        got = _orient_best(grey, quad, sheet.MARKER_CENTRES, p)
        if got is not None and (best is None or got[0] > best[0]):
            best = (got[0], quad)
    if best is None:
        return None, "ไม่มีชุด marker ที่ตรงแบบกระดาษ"
    return best[1], ""


# ---------------------------------------------------------------- วิธี H
def locate_hough(grey: np.ndarray, p: Params, stages: dict):
    # Canny แทน threshold: ต้องการเฉพาะขอบที่คม ไม่ขึ้นกับระดับแสงทั้งภาพ
    edges = cv2.Canny(grey, p.canny_lo, p.canny_hi)
    # dilate 3x3: เส้นที่เอียงเล็กน้อยกลายเป็นขั้นบันไดหลังทำ Canny
    # ถ้าไม่ขยาย HoughLinesP จะหาเส้นกรอบแนวนอนไม่เจอ (ทดสอบแล้ว)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    stages["H1_canny"] = edges
    h, w = grey.shape
    min_len = p.hough_min_len * min(h, w)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80,
                           minLineLength=min_len, maxLineGap=p.hough_max_gap)
    if segs is None:
        return None, "Hough ไม่พบเส้นยาว"
    segs = np.asarray(segs).reshape(-1, 4).astype(float)   # OpenCV 4: (N,1,4), OpenCV 5: (N,4)
    vis = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in segs:
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    stages["H2_hough"] = vis

    # ใช้จุดศูนย์กลางของหมึกเป็น "ด้านใน" ของกรอบ แทนกึ่งกลางภาพ (กระดาษอาจไม่อยู่กลางภาพ)
    cx, cy = w / 2, h / 2
    # กระดาษ = ก้อนสว่างหลัง Otsu ที่ "เส้นขอบนอก" ล้อมพื้นที่มากที่สุด
    # (ใช้พื้นที่ภายในเส้นขอบนอก ไม่ใช่จำนวนพิกเซล: เส้นกรอบปิดทำให้ด้านในตารางเป็นก้อนแยก
    #  ซึ่งบางภาพมีพิกเซลมากกว่าขอบกระดาษ -> ถ้าเลือกก้อนนั้น เส้นกรอบจะอยู่บนขอบ hull พอดี)
    _, br = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    outer, _ = cv2.findContours(br, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(outer, key=cv2.contourArea)) if outer else None
    if p.hough_paper_mask and hull is not None:
        # ลายไม้/พื้นผิวที่มีลายถี่ทำให้ Hough เจอ "เส้น" มั่วๆ นอกกระดาษ (พบใน dev ภาพ tilt)
        # กรอบตารางอยู่บนกระดาษเสมอ -> ทิ้งเส้นที่จุดกึ่งกลางอยู่นอก convex hull ของกระดาษ
        # (ใช้จุดกึ่งกลาง ไม่ใช่ปลายทั้งสอง: มุมกระดาษที่มืดในภาพแสงน้อยหลุดจากก้อนสว่าง
        #  ทำให้ปลายเส้นกรอบตกนอก hull ทั้งที่เป็นเส้นกรอบจริง — พบใน dev S07_dim)
        inside = lambda x, y: cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0
        segs = np.float32([s for s in segs if inside((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)])
        if len(segs) == 0:
            return None, "ไม่มีเส้นยาวบนกระดาษ"
    if p.hough_center and hull is not None:
        # ด้านในของกรอบ = จุดศูนย์กลางของกระดาษ — โต๊ะสีเข้มไม่ทำให้เพี้ยน
        # (จุดศูนย์กลางหมึกเดิมเลื่อนออกนอกกระดาษเมื่อโต๊ะเป็นลายไม้เข้ม -> เลือกเส้นขีดชื่อเป็นกรอบ)
        M = cv2.moments(hull)
        if M["m00"]:
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    elif not p.hough_center:
        _, bw = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        M = cv2.moments(bw, binaryImage=True)
        if M["m00"]:
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

    horiz = [s for s in segs if abs(s[3] - s[1]) < abs(s[2] - s[0])]
    vert = [s for s in segs if abs(s[3] - s[1]) >= abs(s[2] - s[0])]

    def at(seg, coord, horizontal):
        x1, y1, x2, y2 = seg
        if horizontal:   # y ที่ x = coord
            return y1 + (y2 - y1) * (coord - x1) / (x2 - x1)
        return x1 + (x2 - x1) * (coord - y1) / (y2 - y1)

    # เลือกเส้นที่ "ใกล้ด้านในสุด" ของแต่ละด้าน: ขอบกระดาษ/โต๊ะจะอยู่นอกกรอบเสมอ
    def pick(group, horizontal, before):
        pos = [(at(s, cx if horizontal else cy, horizontal), s) for s in group]
        ref = cy if horizontal else cx
        side = [(v, s) for v, s in pos if (v < ref) == before]
        if not side:
            return None
        v0 = max(side, key=lambda t: t[0])[0] if before else min(side, key=lambda t: t[0])[0]
        # รวมทุก segment ที่อยู่บนเส้นเดียวกัน แล้ว fitLine ให้เส้นแม่นขึ้น
        tol = 0.01 * min(h, w)
        pts = np.float32([[s[0], s[1]] for v, s in side if abs(v - v0) < tol] +
                         [[s[2], s[3]] for v, s in side if abs(v - v0) < tol])
        return cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()

    top, bottom = pick(horiz, True, True), pick(horiz, True, False)
    left, right = pick(vert, False, True), pick(vert, False, False)
    if any(l is None for l in (top, bottom, left, right)):
        return None, "หาเส้นกรอบไม่ครบ 4 ด้าน"
    corners = [_intersect(top, left), _intersect(top, right),
               _intersect(bottom, right), _intersect(bottom, left)]
    if any(c is None for c in corners):
        return None, "เส้นกรอบขนานกัน"
    return np.float32(corners), ""


def _check_shape(found: np.ndarray, target: np.ndarray, p: Params) -> str:
    """ตรวจว่าสี่เหลี่ยมที่หาได้มีสัดส่วนกว้าง/สูงใกล้แบบจริง
    ถ้าไม่ผ่าน ให้รายงานว่า "หาไม่เจอ" ดีกว่าอ่านคำตอบผิดทั้งแผ่นโดยไม่รู้ตัว"""
    def ratio(q):
        w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        return w / h if h else 0
    r = ratio(found) / ratio(target)
    if not (1 / p.max_shape_dev <= r <= p.max_shape_dev):
        return f"สัดส่วนสี่เหลี่ยมผิด ({r:.2f}x ของแบบ)"
    return ""


def _ring_score(warped: np.ndarray) -> float:
    """วงกลมที่พิมพ์ไว้ควรเข้มกว่ากระดาษที่อยู่รอบนอกมันเล็กน้อย — ยิ่งตรงแบบยิ่งสูง
    ใช้แยกทิศของกระดาษ เพราะ marker และกรอบมีรูปร่างสมมาตร แต่ตารางวงกลมไม่สมมาตร"""
    centres = sheet.bubble_centres().reshape(-1, 2)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)

    def sample(radius: float) -> float:
        xs = np.round(centres[:, :1] + radius * np.cos(ang)).astype(int).clip(0, sheet.W - 1)
        ys = np.round(centres[:, 1:] + radius * np.sin(ang)).astype(int).clip(0, sheet.H - 1)
        return float(warped[ys, xs].mean())

    r = sheet.BUBBLE_R
    ring = min(sample(r + d) for d in (-2, -1, 0, 1, 2))   # เผื่อคลาดเคลื่อน ±2 พิกเซล
    return sample(1.6 * r) - ring


def _orient_best(grey: np.ndarray, corners: np.ndarray, target: np.ndarray, p: Params):
    """ลองจัดมุมทั้ง 4 ทิศ (หมุนกระดาษ 0/90/180/270°) ที่สัดส่วนผ่าน แล้วให้คะแนนด้วยความตรงของวงกลม
    คืน (คะแนนดีสุด, มุมที่เรียงใหม่, ภาพ warp, คะแนนทุกทิศ) หรือ None ถ้าไม่มีทิศไหนผ่านสัดส่วน"""
    best = None
    scores = []
    for k in range(4):
        q = np.roll(corners, -k, axis=0)
        if _check_shape(q, target, p):
            continue
        # homography (ไม่ใช่แค่หมุน): ภาพถ่ายจากมือถือมีมุมเอียงแบบ perspective
        Hm = cv2.getPerspectiveTransform(q, target)
        w = cv2.warpPerspective(grey, Hm, (sheet.W, sheet.H), borderValue=255)
        sc = _ring_score(w)
        scores.append(sc)
        if best is None or sc > best[0]:
            best = (sc, q, w)
    if best is None:
        return None
    return best[0], best[1], best[2], scores


def _orient(grey: np.ndarray, corners: np.ndarray, target: np.ndarray, p: Params):
    """เลือกทิศกระดาษ (ภาพถ่ายมือถือแนวนอนเป็นเรื่องปกติ) และปฏิเสธเมื่อไม่แน่ใจ
    คืน (corners ที่เรียงใหม่, ภาพ warp, ข้อความ error)"""
    got = _orient_best(grey, corners, target, p)
    if got is None:
        return None, None, _check_shape(corners, target, p)
    score, q, w, scores = got
    if score < p.min_ring_score:
        return None, None, f"วงกลมไม่ตรงแบบกระดาษทุกทิศ (คะแนน {score:.1f} < {p.min_ring_score})"
    second = sorted(scores)[-2] if len(scores) > 1 else -1e9
    if second > p.max_orient_ratio * score:
        # ทิศที่สองได้คะแนนใกล้ทิศแรก = ไม่แน่ใจว่ากระดาษกลับหัวหรือไม่ -> ปฏิเสธดีกว่าเดา
        return None, None, f"ตัดสินทิศกระดาษไม่ได้ (คะแนน {score:.1f} เทียบ {second:.1f})"
    return q, w, ""


# ---------------------------------------------------------------- อ่านช่อง
def read_bubbles(warped: np.ndarray, p: Params) -> np.ndarray:
    """ความเข้มสัมพัทธ์ = 1 - (ค่าเฉลี่ยในวงใน / ความสว่างกระดาษรอบช่อง)
    เทียบกับกระดาษ "รอบช่องนั้น" แทนค่าคงที่ เพื่อทนเงาและแสงไม่สม่ำเสมอ"""
    centres = sheet.bubble_centres()
    r = sheet.BUBBLE_R
    yy, xx = np.mgrid[-2 * r:2 * r + 1, -2 * r:2 * r + 1]
    dist = np.hypot(xx, yy)
    inner = dist <= p.inner_r * r
    ring = (dist >= 1.3 * r) & (dist <= 1.8 * r)
    fill = np.zeros(centres.shape[:2], np.float32)
    for q in range(centres.shape[0]):
        for c in range(centres.shape[1]):
            x, y = np.round(centres[q, c]).astype(int)
            patch = warped[y - 2 * r:y + 2 * r + 1, x - 2 * r:x + 2 * r + 1].astype(np.float32)
            paper = np.percentile(patch[ring], 75) + 1e-6
            fill[q, c] = 1 - patch[inner].mean() / paper
    return fill


def decide(fill: np.ndarray, p: Params) -> list[str]:
    return ["".join(ch for ch, f in zip(sheet.CHOICES, row) if f >= p.fill_thresh) for row in fill]


def run(img_bgr: np.ndarray, method: str = "markers", p: Params | None = None,
        keep_stages: bool = False) -> Result:
    p = p or Params()
    stages: dict[str, np.ndarray] = {}
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    grey = cv2.medianBlur(grey, p.blur_ksize | 1)
    stages["0_grey_blur"] = grey

    if method == "markers":
        corners, err = locate_markers(grey, p, stages)
        target = sheet.MARKER_CENTRES
    elif method == "hough":
        corners, err = locate_hough(grey, p, stages)
        target = sheet.BORDER_INNER
    else:
        raise ValueError(method)
    if corners is not None:
        corners, warped, err = _orient(grey, corners, target, p)
    if corners is None:
        return Result(ok=False, error=err, stages=stages if keep_stages else {})
    stages["2_warped"] = warped
    fill = read_bubbles(warped, p)
    res = Result(ok=True, answers=decide(fill, p), fill=fill, corners=corners)
    if keep_stages:
        stages["3_result"] = draw_warped(warped, res)
        res.stages = stages
    return res


def draw_warped(warped: np.ndarray, res: Result, gt: list[str] | None = None) -> np.ndarray:
    """เขียว = ระบบตอบถูก, แดง = ระบบตอบแต่ผิด, ส้ม = เฉลยฝนแต่ระบบไม่เห็น"""
    out = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    centres = sheet.bubble_centres()
    for q, ans in enumerate(res.answers):
        for c, ch in enumerate(sheet.CHOICES):
            x, y = map(int, centres[q, c])
            pred, true = ch in ans, (ch in gt[q]) if gt else None
            if pred and (true is None or true):
                col = (0, 180, 0)
            elif pred:
                col = (0, 0, 255)
            elif true:
                col = (0, 140, 255)
            else:
                continue
            cv2.circle(out, (x, y), sheet.BUBBLE_R + 5, col, 3)
    return out
