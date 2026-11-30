"""สุ่ม "สิ่งที่ต้องฝน" ของแต่ละแผ่น ก่อนลงมือฝนจริง -> ได้ ground truth ที่แน่นอน

    python tools/make_keys.py --sheets 12

สร้าง data/sheet_keys.csv (sheet,answers) และพิมพ์รายการให้คนฝนดู
หลังฝนเสร็จ ให้สมาชิกอีกคนตรวจแผ่นจริงเทียบกับรายการนี้ทีละข้อ (ตรวจซ้ำโดยอิสระ)
มีข้อว่าง ~8% และข้อฝนสองช่อง ~5% โดยตั้งใจ เพื่อให้วัด precision ได้
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.synth import random_answers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", type=int, default=12)
    ap.add_argument("--seed", type=int, default=415)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = ROOT / "data" / "sheet_keys.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "answers"])
        for s in range(1, a.sheets + 1):
            ans = random_answers(rng)
            w.writerow([f"S{s:02d}", "|".join(x or "-" for x in ans)])
            print(f"\n== แผ่น S{s:02d} ==")
            print("  ".join(f"{q + 1:2d}:{x or '-':2s}" for q, x in enumerate(ans[:15])))
            print("  ".join(f"{q + 16:2d}:{x or '-':2s}" for q, x in enumerate(ans[15:])))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
