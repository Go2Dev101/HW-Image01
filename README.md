# Project I — ICE 415 Term Project

> **ชื่อโครงงาน:** _(ใส่หลังจองหัวข้อ)_ · **โจทย์ Problem Bank ข้อ:** __ · **มุมของเรา (1.4):** A / B / C
> **ทีม:** __ · สมาชิก: __ (รหัส) · __ (รหัส)

## วิธีรัน

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.evaluate --split dev                         # วัดผลบนชุด dev (ใช้ระหว่างปรับ)
python -m src.sweep --param blur_ksize --values 1 3 5 7 9  # ศึกษาพารามิเตอร์ (dev เท่านั้น)
python -m src.stages IMG_0001.jpg                          # ภาพแต่ละขั้นสำหรับโพสเตอร์
python -m src.evaluate --split test                        # ครั้งสุดท้าย -> ตัวเลขที่รายงาน
```

ผลลัพธ์อยู่ใน `results/`: `*_metrics.json`, `*_predictions.csv`, `sweep_*.png`,
`failures/<split>/` (ภาพที่ผิดมากสุด) และ `stages/`

## โครงสร้าง

| Path | เนื้อหา |
|---|---|
| `src/pipeline.py` | **แกนหลัก** — ขั้นตอน image processing + `Params` (แก้ตรงนี้) |
| `src/metrics.py` | MAE / RMSE / exact accuracy และ precision / recall / F1 |
| `src/evaluate.py` | รันบน dev/test, บันทึกตัวเลข, ดึงกรณีที่ผิดมากสุด |
| `src/sweep.py` | ตาราง + กราฟการศึกษาพารามิเตอร์ |
| `src/stages.py` | บันทึกภาพหลังทุกขั้น |
| `data/images/` | ภาพทั้งหมด (≥ 40 ภาพ) |
| `data/ground_truth.csv` | เฉลย: `image,count,split,condition` (`split` = `dev` หรือ `test`) |
| `data/annotations/<ภาพ>.csv` | เฉลยระดับวัตถุ `x,y` (ไม่บังคับ — ถ้ามีจะคำนวณ P/R/F1) |
| `report/` | รายงาน 6 หน้า |
| `poster/` | โพสเตอร์ `ICE415_P<team>_poster.pdf` |

> `pipeline.py` ตอนนี้เป็นตัวอย่าง (Otsu + connected components) ให้แทนด้วยวิธีของโจทย์ที่เลือก
> และ `count` อาจเปลี่ยนเป็นค่าอื่นได้ เช่น ค่ามิเตอร์ หรือมูลค่าเหรียญรวม (MAE ยังใช้ได้)

## ชุดข้อมูล

- จำนวนภาพ: __ · อุปกรณ์: __ · สภาพแสง: __
- วิธีทำ ground truth: __ (เช่น สมาชิกสองคนนับแยกกันแล้วเทียบ)
- แบ่ง dev / test: __ / __ — **ห้ามปรับพารามิเตอร์โดยดูผล test**
- ภาพที่ไม่ได้ถ่ายเอง: แหล่งที่มา + สัญญาอนุญาต __
- ถ้าไฟล์ภาพใหญ่เกินไป ให้ใส่ลิงก์ดาวน์โหลดที่นี่: __
