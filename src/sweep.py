"""การศึกษาพารามิเตอร์ (รายงานหัวข้อ 4 / โพสเตอร์ช่อง 5) — รันบนชุด dev เท่านั้น

    python -m src.sweep --param fill_thresh --values 0.1 0.2 0.3 0.4 0.5 0.6
    python -m src.sweep --param hough_min_len --values 0.1 0.2 0.3 0.4 --method hough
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
    fields = {f.name: f for f in dataclasses.fields(pipeline.Params)}
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", required=True, choices=list(fields))
    ap.add_argument("--values", nargs="+", type=float, required=True)
    ap.add_argument("--method", choices=[*pipeline.METHODS, "both"], default="both")
    a = ap.parse_args()

    cast = int if fields[a.param].type in (int, "int") else float
    methods = pipeline.METHODS if a.method == "both" else (a.method,)
    rows = []
    for m in methods:
        for v in a.values:
            p = dataclasses.replace(pipeline.Params(), **{a.param: cast(v)})
            s = evaluate("dev", m, p, save=False)["overall"]
            rows.append({"method": m, a.param: cast(v), **s})
            print(f"{m:8s} {a.param}={cast(v):<8} q_acc={s['question_acc']:.4f} "
                  f"F1={s['bubble_F1']:.4f} locate_fail={s['locate_fail_rate']:.2f}")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"sweep_{a.param}.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for m, g in df.groupby("method"):
        ax.plot(g[a.param], g["question_acc"], "o-", label=m)
    ax.set_xlabel(a.param); ax.set_ylabel("question accuracy (dev)")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS / f"sweep_{a.param}.png", dpi=200)
    print(f"saved results/sweep_{a.param}.csv / .png")


if __name__ == "__main__":
    main()
