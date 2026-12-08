"""สร้าง poster/poster.html จากผลใน results/ (ตัวเลขทุกตัวอ่านจากไฟล์ ไม่ได้พิมพ์เอง)

    python poster/make_figures.py      # ภาพ -> poster/assets/
    python poster/build_poster.py      # -> poster/poster.html
    node poster/render.js              # -> poster/ICE415_P<team>_poster.pdf + .png

แก้เลขทีม/ผู้จัดทำ/ภาควิชา ที่ TEAM ด้านล่าง แล้วรันสองคำสั่งสุดท้ายใหม่
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "poster" / "poster.html"

TEAM = {
    "team": "",   # ไม่มีเลขทีม (ทำคนเดียว): ไม่แสดงในหัวโปสเตอร์
    "members": "นายสุพศิน นาคภู่ (69080702130)",
    "affil": "ภาควิชาครุศาสตร์ไฟฟ้า · KMUTT",
    "gt_time": "6",
}

AMBER, TEAL, RED, PURPLE = "#e8962e", "#2f8f89", "#c8553d", "#6c5b9e"
INK, SLATE, GREY, LINE = "#1f2430", "#3a4150", "#9aa1ae", "#d5d8de"


def metrics(method):
    return json.loads((RES / f"test_{method}_metrics.json").read_text())


def sweep():
    rows = list(csv.DictReader(open(RES / "sweep_fill_thresh.csv")))
    out = {}
    for r in rows:
        out.setdefault(r["method"], []).append((float(r["fill_thresh"]), float(r["question_acc"])))
    return out


M, H = metrics("markers"), metrics("hough")


def frac(x, n):
    return f"{round(x * n)}/{n}"


# --------------------------------------------------------------- charts (SVG, หน่วย = มม.)
FS = 4.6     # 13 pt


def chart_conditions():
    conds = ["flat", "tilt", "shadow", "dim"]
    x0, span = 27.0, 52.0
    s = [f'<svg viewBox="0 0 118 70" width="118mm" height="70mm" font-size="{FS}">']
    s.append(f'<line x1="{x0}" x2="{x0}" y1="2" y2="67" stroke="{SLATE}" stroke-width="0.35"/>')
    for i, c in enumerate(conds):
        y = 3 + i * 16.2
        s.append(f'<text x="0" y="{y + 7.6}" font-weight="700" fill="{INK}">{c}</text>')
        for j, (mt, col, tag) in enumerate([(M, AMBER, "M"), (H, GREY, "H")]):
            bc = mt["by_condition"][c]
            acc, n = bc["question_acc"], bc["n_sheets"]
            lost = round(bc["locate_fail_rate"] * n)
            yy = y + j * 6.8
            w = acc * span
            s.append(f'<text x="{x0 - 1.5}" y="{yy + 4.6}" text-anchor="end" fill="#6b7280">{tag}</text>')
            s.append(f'<rect x="{x0}" y="{yy}" width="{w:.2f}" height="5.8" rx="0.6" fill="{col}"/>')
            s.append(f'<text x="{x0 + w + 1.5:.2f}" y="{yy + 4.7}" fill="{INK}" font-weight="{700 if tag == "M" else 400}">{acc:.3f}</text>')
            if lost:
                s.append(f'<text x="{x0 + w + 16:.2f}" y="{yy + 4.7}" fill="{RED}">{lost}/{n} lost</text>')
    s.append("</svg>")
    return "".join(s)


def chart_sweep():
    sw = sweep()
    ts = [t for t, _ in sw["markers"]]
    lo, hi = min(ts), max(ts)
    X = lambda t: 14 + (t - lo) / (hi - lo) * 98
    Y = lambda v: 56 - (v - 0.92) / 0.08 * 42
    s = [f'<svg viewBox="0 0 118 70" width="118mm" height="70mm" font-size="{FS}">']
    for v in (0.92, 0.94, 0.96, 0.98, 1.00):
        s.append(f'<line x1="14" x2="112" y1="{Y(v):.2f}" y2="{Y(v):.2f}" stroke="{LINE}" stroke-width="0.3"/>')
        s.append(f'<text x="12" y="{Y(v) + 1.6:.2f}" text-anchor="end" fill="#6b7280">{v:.2f}</text>')
    for t in (0.08, 0.12, 0.16, 0.20, 0.25, 0.30):
        s.append(f'<text x="{X(t):.2f}" y="62.5" text-anchor="middle" fill="#6b7280">{t:.2f}</text>')
    s.append(f'<line x1="14" x2="112" y1="56" y2="56" stroke="{SLATE}" stroke-width="0.35"/>')
    pick = 0.16
    m_pick = dict(sw["markers"])[pick]
    h_pick = dict(sw["hough"])[pick]
    s.append(f'<line x1="{X(pick):.2f}" x2="{X(pick):.2f}" y1="2" y2="56" stroke="{SLATE}" stroke-width="0.35" stroke-dasharray="1.2 1.2"/>')
    s.append(f'<text x="{X(pick) + 1.5:.2f}" y="5.4" font-weight="700" fill="{INK}">chosen {pick:.2f}</text>')
    s.append(f'<text x="{X(pick) + 1.5:.2f}" y="10.8" fill="{INK}">M {m_pick:.3f} · H {h_pick:.3f}</text>')
    for meth, col, wdt in (("hough", GREY, 0.7), ("markers", AMBER, 0.9)):
        pts = " ".join(f"{X(t):.2f},{Y(v):.2f}" for t, v in sw[meth])
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{wdt}"/>')
        for t, v in sw[meth]:
            s.append(f'<circle cx="{X(t):.2f}" cy="{Y(v):.2f}" r="{1.0 if meth == "markers" else 0.8}" fill="{col}"/>')
    s.append(f'<text x="1" y="69" fill="#6b7280">← blanks look filled</text>')
    s.append(f'<text x="{X(pick) + 2:.2f}" y="69" fill="#6b7280">faint marks missed →</text>')
    s.append("</svg>")
    return "".join(s)


def chart_pipeline():
    """แผนผัง pipeline: ขั้นที่ใช้ร่วมกัน + สองทางเลือกของขั้นหาตำแหน่ง (หน่วย มม.)"""
    s = [f'<svg viewBox="0 0 243 31" width="243mm" height="31mm" font-size="{FS}">',
         f'<defs><marker id="ah" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="3.2" markerHeight="3.2" orient="auto">'
         f'<path d="M0,0 L6,3 L0,6 z" fill="{TEAL}"/></marker></defs>']

    def box(x, y, w, h, lines, fill="#fff", bold=None):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="1.2" fill="{fill}" stroke="{TEAL}" stroke-width="0.45"/>')
        y0 = y + h / 2 - (len(lines) - 1) * 2.7 + 1.6
        for i, t in enumerate(lines):
            s.append(f'<text x="{x + w / 2}" y="{y0 + i * 5.4:.2f}" text-anchor="middle" fill="{INK}">{t}</text>')

    def arrow(x1, y1, x2, y2):
        s.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{TEAL}" stroke-width="0.5" fill="none" marker-end="url(#ah)"/>')

    box(0.3, 1, 19, 29, ["photo"])
    arrow(19.5, 15.5, 25.5, 15.5)
    box(26, 1, 30, 29, ["grey +", "median 5×5"])
    arrow(56.3, 15.5, 63.5, 7.5); arrow(56.3, 15.5, 63.5, 23.5)
    box(64, 1, 87, 13, ['<tspan font-weight="800" fill="#2f8f89">M</tspan> · flat-field → Otsu → markers'], fill="#d7eeec")
    box(64, 17, 87, 13, ['<tspan font-weight="800" fill="#2f8f89">H</tspan> · Canny → Hough → frame'], fill="#d7eeec")
    arrow(151.3, 7.5, 158.5, 15.5); arrow(151.3, 23.5, 158.5, 15.5)
    box(159, 1, 38, 29, ["orientation +", "homography"])
    arrow(197.3, 15.5, 203.5, 15.5)
    box(204, 1, 38.7, 29, ["fill ≥ 0.16", "→ answers"], fill="#fce8cc")
    s.append("</svg>")
    return "".join(s)


def chart_errors():
    """ข้อที่ผิดบน test มาจากไหน: กระดาษที่หาไม่เจอ (30 ข้อ/แผ่น) กับรอยฝนที่อ่านพลาด"""
    nq = M["overall"]["n_sheets"] * 30
    rows = []
    for tag, mt in (("M", M), ("H", H)):
        o = mt["overall"]
        wrong = round((1 - o["question_acc"]) * nq)
        lost = round(o["locate_fail_rate"] * o["n_sheets"]) * 30
        rows.append((tag, lost, wrong - lost))
    k, x0 = 1.4, 8.0
    s = [f'<svg viewBox="0 0 243 19" width="243mm" height="19mm" font-size="{FS}">']
    for i, (tag, lost, missed) in enumerate(rows):
        y = 1 + i * 9
        s.append(f'<text x="0" y="{y + 5}" font-weight="700" fill="{INK}">{tag}</text>')
        x = x0
        if lost:
            s.append(f'<rect x="{x}" y="{y}" width="{lost * k:.2f}" height="6.5" fill="{RED}"/>')
            x += lost * k
        s.append(f'<rect x="{x:.2f}" y="{y}" width="{missed * k:.2f}" height="6.5" fill="{SLATE}"/>')
        x += missed * k
        txt = f"{lost + missed} wrong = {lost} from {lost // 30} lost sheets + {missed} missed marks" if lost else f"{missed} wrong = {missed} missed marks"
        s.append(f'<text x="{x + 2:.2f}" y="{y + 5}" fill="{INK}">{txt}</text>')
    s.append("</svg>")
    return "".join(s)


def legend():
    return (f'<span class="key"><i style="background:{AMBER}"></i>M · corner markers</span>'
            f'<span class="key"><i style="background:{GREY}"></i>H · Hough frame lines</span>')


# --------------------------------------------------------------- page
def build():
    n = M["overall"]["n_sheets"]
    nq = n * 30
    mo, ho = M["overall"], H["overall"]
    v = dict(
        TEAM_PREFIX=f'Team {TEAM["team"]} · ' if TEAM["team"] else "", MEMBERS=TEAM["members"], AFFIL=TEAM["affil"], GT_TIME=TEAM["gt_time"],
        N=n, NQ=nq,
        M_LOST=round(mo["locate_fail_rate"] * n), H_LOST=round(ho["locate_fail_rate"] * n),
        M_ACC=f'{mo["question_acc"]:.3f}', H_ACC=f'{ho["question_acc"]:.3f}',
        M_PCT=f'{mo["question_acc"] * 100:.1f}', H_PCT=f'{ho["question_acc"] * 100:.1f}',
        M_PERF=frac(mo["sheet_perfect_rate"], n), H_PERF=frac(ho["sheet_perfect_rate"], n),
        M_P=f'{mo["bubble_precision"]:.3f}', M_R=f'{mo["bubble_recall"]:.3f}',
        H_P=f'{ho["bubble_precision"]:.3f}', H_R=f'{ho["bubble_recall"]:.3f}',
        M_WRONG=round((1 - mo["question_acc"]) * nq),
        CHART_COND=chart_conditions(), CHART_SWEEP=chart_sweep(), LEGEND=legend(),
        CHART_PIPE=chart_pipeline(), CHART_ERR=chart_errors(),
    )
    OUT.write_text(Template(HTML).substitute(v), encoding="utf-8")
    print("->", OUT.relative_to(ROOT))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>ICE415 poster — OMR from phone photos</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=Noto+Sans+Thai:wght@400;600;700&display=swap" rel="stylesheet">
<style>
@page { size: 841mm 594mm; margin: 0 }
* { box-sizing: border-box }
html, body { margin: 0; padding: 0; width: 841mm; height: 594mm; }
body { font-family: Inter, "Noto Sans Thai", sans-serif; color: #1f2430; font-size: 17pt; line-height: 1.3;
       background: #fff; position: relative; overflow: hidden; -webkit-print-color-adjust: exact; print-color-adjust: exact }
b, strong { font-weight: 700 }
.th { font-family: "Noto Sans Thai", Inter, sans-serif }

/* header */
.header { position: absolute; left: 0; top: 0; width: 841mm; height: 80mm; background: #161a22; color: #fff;
          padding: 8mm 24mm 0 24mm; display: flex; justify-content: space-between; }
.kicker { display: flex; align-items: center; gap: 4mm; color: #e8962e; font-weight: 700; font-size: 15pt; letter-spacing: 0.04em }
.logo { display: grid; grid-template-columns: repeat(3, 3mm); gap: 0.8mm }
.logo i { width: 3mm; height: 3mm; background: #3a4150; display: block }
.logo i.a { background: #e8962e }
h1 { font-size: 42pt; line-height: 1.04; margin: 3mm 0 2mm; font-weight: 800; letter-spacing: -0.01em }
.subtitle { font-size: 19pt; color: #c9cdd4; margin: 0; line-height: 1.25 }
.team { font-size: 17pt; color: #9aa1ae; font-style: italic; margin-top: 1.5mm }
.callout { align-self: center; margin-top: -6mm; border-left: 1.2mm solid #e8962e; padding: 2mm 0 2mm 7mm; width: 214mm }
.callout .lab { font-size: 13pt; color: #9aa1ae; letter-spacing: 0.06em; text-transform: uppercase; font-weight: 600 }
.callout .row { display: flex; align-items: baseline; gap: 4mm; margin-top: 2.2mm; font-size: 17pt; color: #c9cdd4 }
.callout .big { font-size: 34pt; font-weight: 800; color: #fff; width: 40mm }
.callout .row.m .big { color: #e8962e }

/* grid */
.grid { position: absolute; left: 24mm; right: 24mm; top: 88mm; height: 448mm;
        display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 9mm }
.col { display: flex; flex-direction: column; gap: 8mm; min-height: 0 }
.panel { background: #f3f4f6; border: 0.45mm solid #d5d8de; border-radius: 1.5mm; padding: 6mm 7mm 6mm;
         display: flex; flex-direction: column; min-height: 0 }
.grow { flex: 1 }
.ph { display: flex; align-items: center; gap: 4mm; margin-bottom: 4mm }
.num { width: 12mm; height: 12mm; border-radius: 50%; background: #1f2430; color: #fff; font-weight: 800;
       font-size: 19pt; display: flex; align-items: center; justify-content: center; flex: none }
.ph h2 { margin: 0; font-size: 25pt; line-height: 1.05; font-weight: 800 }
.ph .th { font-size: 14pt; color: #6b7280; margin-top: 0.8mm }
.teal .num { background: #2f8f89 } .teal h2 { color: #2f8f89 }
.purple .num { background: #6c5b9e } .purple h2 { color: #6c5b9e }
.amber .num { background: #e8962e } .amber h2 { color: #e8962e }
.red .num { background: #c8553d } .red h2 { color: #c8553d }
p { margin: 0 0 2.6mm }
.cap { font-size: 13pt; color: #6b7280; line-height: 1.25 }
.small { font-size: 17pt }
.muted { color: #6b7280 }
.redtxt { color: #c8553d; font-weight: 600 }

table { border-collapse: collapse; width: 100%; font-size: 17pt; background: #fff }
th { background: #232834; color: #fff; text-align: left; font-weight: 600; padding: 1.6mm 2.6mm; font-size: 15pt }
td { border-bottom: 0.3mm solid #d5d8de; padding: 1.5mm 2.6mm; vertical-align: top }
td.n, th.n { text-align: right; white-space: nowrap }

/* panel 1 */
.p1 { display: grid; grid-template-columns: 1fr 124mm; gap: 6mm; align-items: center }
.io { display: grid; grid-template-columns: 1fr 6mm 1fr; align-items: center; gap: 1.5mm }
.io img { width: 100%; display: block; border-radius: 1mm; border: 0.3mm solid #d5d8de }
.arrow { text-align: center; color: #2f8f89; font-size: 22pt; font-weight: 800 }

/* panel 2 */
.samples { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2.5mm; margin-bottom: 4mm }
.samples figure { margin: 0 }
.samples img { width: 100%; aspect-ratio: 0.92; object-fit: cover; display: block; border-radius: 1mm }
.samples figcaption { font-size: 13pt; color: #6b7280; margin-top: 0.6mm }

/* panel 3 */
.flow { display: grid; grid-template-columns: 1fr 5mm 1fr 4mm 1fr 5mm 1fr 4mm 1fr; grid-template-rows: auto auto;
        column-gap: 1.6mm; row-gap: 3mm; align-items: center; margin-bottom: 3.5mm }
.step { position: relative }
.step .lbl { font-size: 13pt; font-weight: 700; color: #1f2430; margin-bottom: 0.8mm; white-space: nowrap }
.step .lbl em { font-style: normal; color: #fff; background: #2f8f89; border-radius: 50%; display: inline-block;
                width: 5.8mm; height: 5.8mm; line-height: 5.8mm; text-align: center; font-size: 13pt; margin-right: 1mm }
.step img { width: 100%; display: block; border-radius: 0.8mm; border: 0.3mm solid #d5d8de }
.span { grid-row: 1 / span 2 }
.pipe svg { display: block; width: 100%; height: auto; font-family: Inter, sans-serif; margin-bottom: 3mm }
.arrow.s { font-size: 16pt }
.lane { font-size: 13pt; font-weight: 800; color: #2f8f89; }
.why { list-style: none; padding: 0; margin: 0 0 2mm; font-size: 17pt; line-height: 1.25 }
.why li { display: grid; grid-template-columns: 7.5mm 1fr; margin-bottom: 1.2mm }
.why li em { font-style: normal; color: #fff; background: #2f8f89; border-radius: 50%; width: 6mm; height: 6mm;
             line-height: 6mm; text-align: center; font-size: 13pt; font-weight: 700; margin-top: 0.7mm }
.params { font-size: 17pt; border-top: 0.3mm solid #d5d8de; padding-top: 2mm }

/* panel 4 */
.claims td.tick { font-size: 18pt; text-align: center; width: 14mm }
.claims tr.on td { color: #6c5b9e; font-weight: 700; border-bottom: 0.6mm solid #6c5b9e }

/* panel 5 */
.results tr.m td { background: #fce8cc; font-weight: 700 }
.charts { display: grid; grid-template-columns: 1fr 1fr; gap: 4mm; margin: 3mm 0 1.5mm }
.charts .t { font-size: 14pt; font-weight: 700; margin-bottom: 1mm }
.charts svg { display: block; width: 100%; height: auto; font-family: Inter, sans-serif }
.key { font-size: 13pt; margin-right: 5mm; color: #6b7280 }
.key i { display: inline-block; width: 4mm; height: 4mm; border-radius: 0.6mm; margin-right: 1.4mm; vertical-align: -0.4mm }

/* panel 6 */
.fails { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 3.5mm }
.fails img { width: 100%; aspect-ratio: 1.2; object-fit: cover; object-position: left top; display: block;
             border-radius: 1mm; border: 0.3mm solid #d5d8de }
.fails .stage { font-size: 13pt; font-weight: 800; color: #c8553d; margin: 1.6mm 0 0.6mm; line-height: 1.2 }
.fails .cap { font-size: 13pt }

/* panel 8 */
.p8 { position: absolute; left: 24mm; right: 24mm; top: 544mm; height: 40mm; background: #f3f4f6;
      border: 0.45mm solid #d5d8de; border-radius: 1.5mm; padding: 4mm 7mm; display: grid;
      grid-template-columns: 80mm 1fr 38mm; gap: 6mm; align-items: center }
.p8 .refs { font-size: 12pt; line-height: 1.35; color: #3a4150 }
.p8 img { width: 23mm; height: 23mm; display: block; image-rendering: pixelated; margin: 0 auto }
.p8 .qrcap { font-size: 13pt; color: #6b7280; text-align: center; margin-top: 0.8mm; white-space: nowrap }
</style></head>
<body>

<header class="header">
  <div>
    <div class="kicker"><span class="logo"><i></i><i></i><i></i><i></i><i class="a"></i><i></i><i></i><i></i><i></i></span>
      ICE 415 · INTRODUCTION TO IMAGE PROCESSING · TERM PROJECT</div>
    <h1>Reading Phone-Photo Answer Sheets:<br>Corner Markers vs Hough Frame Lines</h1>
    <p class="subtitle th">อ่านกระดาษคำตอบ (OMR) จากภาพถ่ายมือถือ — เปรียบเทียบการหาตำแหน่งกระดาษสองวิธี</p>
    <div class="team">$TEAM_PREFIX<span class="th">$MEMBERS · $AFFIL</span></div>
  </div>
  <div class="callout">
    <div class="lab">Test set · $N held-out photos · $NQ questions</div>
    <div class="row m"><span class="big">$M_PCT%</span><span><b style="color:#fff">Corner markers</b> · $M_LOST of $N sheets lost</span></div>
    <div class="row"><span class="big">$H_PCT%</span><span><b style="color:#fff">Hough frame lines</b> · $H_LOST of $N sheets lost</span></div>
  </div>
</header>

<main class="grid">

<!-- ======================= column 1 ======================= -->
<div class="col">
  <section class="panel">
    <div class="ph"><div class="num">1</div><div><h2>Problem &amp; Motivation</h2><div class="th">ปัญหาและเหตุผล</div></div></div>
    <div class="p1">
      <div>
        <p><b>Input:</b> a phone photo of a 30-question answer sheet on a desk: tilted, shadowed or dim.</p>
        <p><b>Output:</b> each answer: blank, one choice, or several marks.</p>
        <p><b>User:</b> a teacher with no OMR scanner (≈ 1 min per sheet by hand).</p>
        <p style="margin:0"><b>Hard part:</b> finding the sheet. Miss it and all 30 answers are wrong.</p>
      </div>
      <div>
        <div class="io"><img src="assets/p1_input.jpg"><div class="arrow">→</div><img src="assets/p1_output.jpg"></div>
        <div class="cap" style="margin-top:1.5mm">S04_tilt: phone photo → sheet straightened, marks read (amber), 30/30 correct</div>
      </div>
    </div>
  </section>

  <section class="panel grow">
    <div class="ph"><div class="num">2</div><div><h2>Dataset &amp; Ground Truth</h2><div class="th">ชุดข้อมูลและเฉลยอ้างอิง</div></div></div>
    <div class="samples">
      <figure><img src="assets/p2_sample0.jpg"><figcaption>flat · wood desk</figcaption></figure>
      <figure><img src="assets/p2_sample1.jpg"><figcaption>tilt · strong perspective</figcaption></figure>
      <figure><img src="assets/p2_sample2.jpg"><figcaption>shadow · hand across sheet</figcaption></figure>
      <figure><img src="assets/p2_sample3.jpg"><figcaption>dim · terrazzo floor</figcaption></figure>
      <figure><img src="assets/p2_sample4.jpg"><figcaption>dim · dark, cluttered desk</figcaption></figure>
      <figure><img src="assets/p2_sample5.jpg"><figcaption>shadow · soft band</figcaption></figure>
    </div>
    <table>
      <tr><th style="width:42%">Property</th><th>Value</th></tr>
      <tr><td>Images</td><td><b>48</b> = 12 sheets × 4 conditions</td></tr>
      <tr><td>Capture device</td><td>Xiaomi Mi 10T Pro (1800 × 4000 px)</td></tr>
      <tr><td>Lighting conditions</td><td>flat · tilt · shadow · dim (12 each)</td></tr>
      <tr><td>Dev / test split</td><td><b>32 / 16</b>, by sheet (S01–S08 / S09–S12)</td></tr>
    </table>
    <p style="margin-top:3mm"><b>Ground truth:</b> answers drawn by <code>make_keys.py</code> (seed 415) <b>before</b> pencilling:
      312 single, 35 blank, 13 multi. Every photo checked by eye: 1 mismatch (S04 Q19), so truth follows the paper. Time: $GT_TIME h.</p>
    <p class="cap" style="margin:0">All 48 photos were taken by the author; no outside images are used.</p>
  </section>
</div>

<!-- ======================= column 2 ======================= -->
<div class="col">
  <section class="panel teal grow">
    <div class="ph"><div class="num">3</div><div><h2>Method</h2><div class="th">วิธีการ</div></div></div>
    <div class="pipe">$CHART_PIPE</div>
    <p class="cap" style="margin:-1.5mm 0 2.5mm">Pipeline: the methods differ only in the middle lane that finds the 4 corners.</p>
    <div class="flow">
      <div class="step" style="grid-column:1;grid-row:1/3"><div class="lbl"><em>1</em>phone photo</div><img src="assets/p3_input.jpg"></div>
      <div class="arrow" style="grid-column:2;grid-row:1/3">→</div>
      <div class="step" style="grid-column:3;grid-row:1"><div class="lbl"><em>2</em>M · flat-field</div><img src="assets/p3_m_flat.jpg"></div>
      <div class="arrow s" style="grid-column:4;grid-row:1">→</div>
      <div class="step" style="grid-column:5;grid-row:1"><div class="lbl"><em>3</em>M · 4 markers</div><img src="assets/p3_m_otsu.jpg"></div>
      <div class="step" style="grid-column:3;grid-row:2"><div class="lbl"><em>4</em>H · Canny</div><img src="assets/p3_h_canny.jpg"></div>
      <div class="arrow s" style="grid-column:4;grid-row:2">→</div>
      <div class="step" style="grid-column:5;grid-row:2"><div class="lbl"><em>5</em>H · frame</div><img src="assets/p3_h_hough.jpg"></div>
      <div class="arrow" style="grid-column:6;grid-row:1/3">→</div>
      <div class="step" style="grid-column:7;grid-row:1/3"><div class="lbl"><em>6</em>warp</div><img src="assets/p3_warp.jpg"></div>
      <div class="arrow s" style="grid-column:8;grid-row:1/3">→</div>
      <div class="step" style="grid-column:9;grid-row:1/3"><div class="lbl"><em>7</em>read</div><img src="assets/p3_result.jpg"></div>
    </div>
    <p class="cap" style="margin:-1mm 0 3mm">One photo (S08_shadow) through every stage: top row M, bottom row H.
      Amber = the corners or frame each method found.</p>
    <ol class="why">
      <li><em>1</em><span><b>Grey + median 5×5:</b> removes speckle, keeps frame edges sharp.</span></li>
      <li><em>2</em><span><b>Closing ÷ background:</b> evens out shadows (else 2/32 lose markers).</span></li>
      <li><em>3</em><span><b>Otsu → squares → top 4 by ring score:</b> specks look square (else 8/32 fail).</span></li>
      <li><em>4</em><span><b>Canny 20/60 + dilate 3×3:</b> edges ignore brightness; dilation rejoins lines.</span></li>
      <li><em>5</em><span><b>Hough on paper, innermost per side:</b> grain makes fake lines (else 6–10/32 fail).</span></li>
      <li><em>6</em><span><b>Orientation check → homography:</b> full perspective warp; a failed check rejects.</span></li>
      <li><em>7</em><span><b>fill = 1 − inside ÷ ring ≥ 0.16:</b> each bubble vs its own paper, so shadows cancel.</span></li>
    </ol>
    <div class="params">Set on <b>dev only</b>: fill 0.16 (sweep, panel 5) · marker size ratio ≤ 5 (tilt reaches 3.1×)
      · ring score ≥ 8, runner-up ≤ 0.6×.</div>
  </section>

  <section class="panel purple">
    <div class="ph"><div class="num">4</div><div><h2>Our Own Twist</h2><div class="th">มุมของเราเอง</div></div></div>
    <table class="claims">
      <tr><th>Claim</th><th class="n">Tick</th><th class="n">Bonus</th></tr>
      <tr><td>F1 unusual but genuinely useful problem</td><td class="tick">☐</td><td class="n">+4</td></tr>
      <tr><td>F2 a trick that makes the hard part easy</td><td class="tick">☐</td><td class="n">+4</td></tr>
      <tr><td>F3 a deliberately hard dataset</td><td class="tick">☐</td><td class="n">+3</td></tr>
      <tr class="on"><td>F4 a rigorous comparison of two methods</td><td class="tick">☑</td><td class="n">+3</td></tr>
    </table>
    <p style="margin-top:3mm"><b style="color:#6c5b9e">F4:</b> both methods share every stage except locating the sheet, so any
      difference comes from that stage alone. On the same $N held-out photos, with parameters frozen on dev, markers lost
      $M_LOST sheets and Hough lost $H_LOST ($M_ACC vs $H_ACC of questions).</p>
    <p style="margin:0">Surprise: we expected markers to fail in shadow, but flat-field fixed that; Hough failed on glare instead.</p>
  </section>
</div>

<!-- ======================= column 3 ======================= -->
<div class="col">
  <section class="panel amber">
    <div class="ph"><div class="num">5</div><div><h2>Quantitative Results</h2><div class="th">ผลเชิงตัวเลข</div></div></div>
    <table class="results">
      <tr><th>Method (test, $N photos)</th><th class="n">Sheets lost</th><th class="n">Questions ✓</th><th class="n">Perfect sheets</th><th class="n">Bubble P / R</th></tr>
      <tr><td>H · Hough frame lines</td><td class="n">$H_LOST / $N</td><td class="n">$H_ACC</td><td class="n">$H_PERF</td><td class="n">$H_P / $H_R</td></tr>
      <tr class="m"><td>M · corner markers</td><td class="n">$M_LOST / $N</td><td class="n">$M_ACC</td><td class="n">$M_PERF</td><td class="n">$M_P / $M_R</td></tr>
    </table>
    <div class="charts">
      <div><div class="t">Test: questions correct by condition</div>$CHART_COND</div>
      <div><div class="t">Parameter study: fill_thresh (dev)</div>$CHART_SWEEP</div>
    </div>
    <div style="margin-bottom:2.5mm">$LEGEND</div>
    <p><b>Metric:</b> question accuracy over all $NQ test questions — a student's score depends on it; a lost sheet
      counts as 30 wrong. Precision 1.000: no blank was read as a mark.</p>
    <p class="redtxt" style="margin:0">Test set S09–S12, run once at commit af378cb; every choice was made on dev.</p>
  </section>

  <section class="panel red grow">
    <div class="ph"><div class="num">6</div><div><h2>Failure Cases</h2><div class="th">กรณีที่พัง</div></div></div>
    <div class="fails">
      <div><img src="assets/p6_glare.jpg">
        <div class="stage">S11_flat · H · stage 5 locate</div>
        <div class="cap">Glare joins the paper; wood-grain lines (teal) beat the real frame. Quad (red) 0.33× too
          narrow → rejected (also S10_shadow).</div></div>
      <div><img src="assets/p6_lightfill.jpg">
        <div class="stage">S12_shadow · M + H · stage 7 read</div>
        <div class="cap">Silvery pencil reflects like paper: fill −0.01–0.13 &lt; 0.16 → Q12–14 blank (also
          S11_shadow). Dev blanks reach 0.15.</div></div>
      <div><img src="assets/p6_context.jpg">
        <div class="stage">S09_tilt · M + H · stage 7 decide</div>
        <div class="cap">Marks 0.13–0.14, others ≤ 0.02: one sheet-wide threshold ignores the row; comparing
          within the question would catch them.</div></div>
    </div>
    <p class="cap" style="margin:1.5mm 0 1mm">Numbers = fill value · red = wrong output · amber = read correctly.</p>
    <div class="charts" style="margin:0 0 1mm"><div class="t" style="grid-column:1/3">Where the $NQ-question test errors come from
      <span class="key" style="margin-left:4mm"><i style="background:#c8553d"></i>sheet lost</span><span class="key"><i style="background:#3a4150"></i>mark missed</span></div></div>
    <div class="pipe">$CHART_ERR</div>
  </section>

  <section class="panel">
    <div class="ph"><div class="num">7</div><div><h2>Conclusion &amp; Limits</h2><div class="th">สรุปและข้อจำกัด</div></div></div>
    <p><b>Works:</b> corner markers located all $N test sheets and read $M_PCT% of questions, never marking a blank.
      <b>Does not:</b> faint, silvery pencil (all $M_WRONG errors), and Hough lines on glossy wood desks ($H_LOST/$N lost).
      One writer, one pencil, one phone; 16 test photos.</p>
    <p style="margin:0"><b>With one more month, we would</b> decide each question against its own row, measure Hough
      lines only where they lie, and test more writers, pencils and phones.</p>
  </section>
</div>
</main>

<section class="p8">
  <div class="ph" style="margin:0"><div class="num">8</div><div><h2 style="font-size:24pt">References &amp; Image Credits</h2><div class="th">เอกสารอ้างอิงและเครดิตภาพ</div></div></div>
  <div class="refs">
    [1] N. Otsu, “A threshold selection method from gray-level histograms,” IEEE Trans. SMC, 9(1), 1979. ·
    [2] J. Canny, “A computational approach to edge detection,” IEEE TPAMI, 8(6), 1986. ·
    [3] R. O. Duda &amp; P. E. Hart, “Use of the Hough transformation to detect lines and curves in pictures,” CACM, 15(1), 1972. ·
    [4] J. Matas, C. Galambos &amp; J. Kittler, “Robust detection of lines using the progressive probabilistic Hough transform,” CVIU, 78(1), 2000. ·
    [5] S. Suzuki &amp; K. Abe, “Topological structural analysis of digitized binary images by border following,” CVGIP, 30(1), 1985. ·
    [6] R. Hartley &amp; A. Zisserman, <i>Multiple View Geometry in Computer Vision</i>, 2nd ed., CUP, 2004. ·
    [7] R. C. Gonzalez &amp; R. E. Woods, <i>Digital Image Processing</i>, 4th ed., Pearson, 2018. ·
    [8] G. Bradski, “The OpenCV Library,” Dr. Dobb's Journal of Software Tools, 2000.
    <br><b>Image credits:</b> every photo was taken by the author (no outside images). ·
    <b>Code &amp; data:</b> github.com/Go2Dev101/HW-Image01
  </div>
  <div><img src="assets/qr.png" alt="QR code to the repository"><div class="qrcap">scan: code + data</div></div>
</section>
</body></html>
"""

if __name__ == "__main__":
    build()
