"""การศึกษาพารามิเตอร์ (รายงานหัวข้อ 4 / โพสเตอร์ช่อง 5) — รันบนชุด dev เท่านั้น

    python -m src.sweep --param blur_ksize --values 1 3 5 7 9
"""
from __future__ import annotations

import argparse
import dataclasses

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import pipeline
from .evaluate import RESULTS, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", required=True,
                    choices=[f.name for f in dataclasses.fields(pipeline.Params)])
    ap.add_argument("--values", nargs="+", type=float, required=True)
    a = ap.parse_args()

    ftype = {f.name: f.type for f in dataclasses.fields(pipeline.Params)}[a.param]
    cast = int if ftype in (int, "int") else float
    rows = []
    for v in a.values:
        p = dataclasses.replace(pipeline.Params(), **{a.param: cast(v)})
        m = evaluate("dev", p, save=False)
        row = {a.param: cast(v), **m["count"]}
        if "detection" in m:
            row.update({k: m["detection"][k] for k in ("precision", "recall", "F1")})
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"sweep_{a.param}.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(df[a.param], df["MAE"], "o-")
    ax.set_xlabel(a.param); ax.set_ylabel("MAE (dev)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS / f"sweep_{a.param}.png", dpi=200)
    print(f"saved results/sweep_{a.param}.csv / .png")


if __name__ == "__main__":
    main()
