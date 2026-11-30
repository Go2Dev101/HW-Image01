"""บันทึกภาพเดียวกันหลังแต่ละขั้น (โพสเตอร์ช่อง 3 "STEP-BY-STEP IMAGES")

    python -m src.stages IMG_0001.jpg            # ทั้งสองวิธี
"""
import sys

import cv2

from . import data, pipeline
from .evaluate import RESULTS


def main():
    name = sys.argv[1]
    img = data.load_image(name)
    for m in pipeline.METHODS:
        res = pipeline.run(img, m, keep_stages=True)
        out = RESULTS / "stages" / m
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "input.png"), img)
        for k, v in res.stages.items():
            cv2.imwrite(str(out / f"{k}.png"), v)
        print(f"{m}: {'ok' if res.ok else 'FAIL ' + res.error} -> results/stages/{m}/")


if __name__ == "__main__":
    main()
