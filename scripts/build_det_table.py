"""Collect the per-condition object-detection results (VOC2007 + Faster R-CNN) into results/detection_voc.csv.

The metric differs from the classification table (results/all_conditions.csv): test mAP@[.5:.95] and AP50, in points, so it is a separate table.
- delta_map: difference from the baseline of the full runs (seeds 0-2); the predictions were judged on this value
- delta_map_b8, delta_ap50_b8: difference from an 8-seed baseline (seeds 0-2 plus 3-7 in basecheck__voc_gen); used after checking the baseline seed variation
- G1000: real-image loss - generated-image loss after a 1000-iteration proxy run, 3 seeds (paper's sign; opposite to the G columns of all_conditions.csv)
- P1000: difference of the proxy run's validation mAP from the baseline (points)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EXP = "voc_gen"


def load(exp, cond):
    return [json.loads(f.read_text()) for f in sorted(Path(f"results/runs/{exp}/{cond}").glob("seed*.json"))]


def main():
    base = load(EXP, "baseline")
    b_map = np.array([r["test_map"] for r in base]) * 100
    b_ap50 = np.array([r["test_ap50"] for r in base]) * 100
    b8 = np.concatenate([b_map, np.array([r["test_map"] for r in load(f"basecheck__{EXP}", "baseline")]) * 100])
    b8_ap50 = np.concatenate([b_ap50, np.array([r["test_ap50"] for r in load(f"basecheck__{EXP}", "baseline")]) * 100])
    pb = np.mean([r["val_map"] for r in load(f"proxyfit1000__{EXP}", "baseline")]) * 100
    rows = []
    for d in sorted(Path(f"results/runs/{EXP}").iterdir()):
        cond = d.name
        if cond == "baseline":
            continue
        rs = load(EXP, cond)
        m = np.array([r["test_map"] for r in rs]) * 100
        a = np.array([r["test_ap50"] for r in rs]) * 100
        px = load(f"proxyfit1000__{EXP}", cond)
        rows.append({
            "dataset": "voc2007", "model": "fasterrcnn_r50_fpn", "experiment": EXP, "condition": cond,
            "method": cond.split("_r1.0")[0], "n_seeds": len(rs),
            "map": m.mean(), "map_std": m.std(ddof=1),
            "delta_map": m.mean() - b_map.mean(), "delta_map_b8": m.mean() - b8.mean(),
            "p_vs_baseline_b8": stats.ttest_ind(m, b8, equal_var=False).pvalue,
            "ap50": a.mean(), "delta_ap50": a.mean() - b_ap50.mean(), "delta_ap50_b8": a.mean() - b8_ap50.mean(),
            "G1000": np.mean([r["fit_loss_real"] - r["fit_loss_gen"] for r in px]),
            "P1000": np.mean([r["val_map"] for r in px]) * 100 - pb,
        })
    df = pd.DataFrame(rows).sort_values("G1000", ascending=False)
    df.to_csv("results/detection_voc.csv", index=False)
    print(f"baseline: 3 seed {b_map.mean():.2f} ± {b_map.std(ddof=1):.2f}, 8 seed {b8.mean():.2f} ± {b8.std(ddof=1):.2f}")
    print(df.drop(columns=["dataset", "model", "experiment", "method"]).round(3).to_string(index=False))
    print("Spearman G1000 vs delta_map:", stats.spearmanr(df.G1000, df.delta_map))


if __name__ == "__main__":
    main()
