"""บันทึกภาพเดียวกันหลังแต่ละขั้นของ pipeline (โพสเตอร์ช่อง 3 "STEP-BY-STEP IMAGES")

    python -m src.stages IMG_0001.jpg
"""
import sys

import cv2

from . import data, pipeline
from .evaluate import RESULTS


def main():
    name = sys.argv[1]
    img = data.load_image(name)
    res = pipeline.run(img, keep_stages=True)
    out = RESULTS / "stages"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "0_input.png"), img)
    for k, v in res.stages.items():
        cv2.imwrite(str(out / f"{k}.png"), v)
    cv2.imwrite(str(out / "9_output.png"), pipeline.draw(img, res, data.load_points(name)))
    print(f"saved {len(res.stages) + 2} images to results/stages/")


if __name__ == "__main__":
    main()
