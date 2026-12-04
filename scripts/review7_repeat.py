"""Proxy runs on a subset of the generated images repeated to keep the mix ratio at 1.0: Spearman rho between their G and the full-run Delta.

Compared (all with 1000-iteration proxy runs x 3 seeds, on the same set of conditions):
- frac10 / frac25 : 10% or 25% of the images mixed in without repetition (mix ratio 0.1 or 0.25)
- rep10 / rep25   : the same images repeated 10 or 4 times (mix ratio 1.0)
- full            : all images (proxyfit1000__)
The conditions are those computed with frac10 (19 CIFAR-100 conditions, 10 Tiny-ImageNet conditions). Delta is from full runs with all images (results/all_conditions.csv).
G uses the paper's sign (real-image loss - generated-image loss) and is computed from the run JSON files. Output: results/review7/repeat.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"CIFAR-100 (I), ResNet-18": ["fixedsteps_gen", "labelnoise_gen", "inpaint_gen", "heldout_gen"],
            "Tiny-ImageNet, ResNet-18": ["tin_gen", "tin_gen2"]}
PREFIX = {"frac10": "frac10_1000__", "rep10": "rep10_1000__", "frac25": "frac25_1000__", "rep25": "rep25_1000__", "full": "proxyfit1000__"}


def g_of(prefix, exp, cond):
    fs = sorted((ROOT / f"results/runs/{prefix}{exp}/{cond}").glob("seed*.json"))
    if len(fs) < 3:
        return np.nan
    return np.mean([(r := json.loads(f.read_text()))["fit_loss_real"] - r["fit_loss_gen"] for f in fs])


def main():
    tab = pd.read_csv(ROOT / "results/all_conditions.csv").set_index(["experiment", "condition"])
    rows, per = [], []
    for name, exps in SETTINGS.items():
        conds = [(e, d.name) for e in exps for d in sorted((ROOT / f"results/runs/frac10_1000__{e}").iterdir()) if d.name != "baseline"]
        d = pd.DataFrame([{"experiment": e, "condition": c, "delta": round(tab.loc[(e, c), "delta"], 6),
                           "noisy": "noise" in c or "wrong" in c, **{k: g_of(p, e, c) for k, p in PREFIX.items()}} for e, c in conds])
        d.insert(0, "setting", name)
        per.append(d)
        for sub, dd in [("all", d), ("no noise", d[~d.noisy])]:
            row = {"setting": name, "conditions": sub, "n": len(dd)}
            for k in PREFIX:
                ok = dd[k].notna()
                row[k] = stats.spearmanr(dd[k][ok], dd.delta[ok])[0] if ok.all() else np.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    Path(ROOT / "results/review7").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results/review7/repeat.csv", index=False)
    pd.concat(per).to_csv(ROOT / "results/review7/repeat_conditions.csv", index=False)
    print(out.round(2).to_string(index=False))
    trainval()


def acc(p):
    return np.array([json.loads(f.read_text())["test_acc"] for f in sorted((ROOT / "results/runs" / p).glob("seed*.json"))]) * 100


def trainval():
    """Baseline that moves the validation data into training, compared with the training-data-only baseline and the Delta of the top-1 generated set by G."""
    tab = pd.read_csv(ROOT / "results/all_conditions.csv")
    rows = []
    for name, tv, base, exps in [("CIFAR-100 (I), ResNet-18", "trainval_base", "fixedsteps_gen/baseline",
                                  ["fixedsteps_gen", "labelnoise_gen", "inpaint_gen", "ratio_gen", "heldout_gen"]),
                                 ("ImageNet-100, ResNet-50", "in100_trainval", "in100_gen/baseline", ["in100_gen"])]:
        a, b = acc(f"{tv}/baseline_trainval"), acc(base)
        t = tab[tab.experiment.isin(exps)]
        G = -t.G2000 if name.startswith("ImageNet") else -t.G1000  # the G columns of all_conditions.csv use the opposite sign
        top = t.loc[G.idxmax()]
        rows.append({"setting": name, "n_seeds": len(a), "acc_trainval": a.mean(), "sd_trainval": a.std(ddof=1),
                     "acc_train": b.mean(), "sd_train": b.std(ddof=1), "delta_trainval": a.mean() - b.mean(),
                     "p": stats.ttest_ind(a, b, equal_var=False).pvalue, "G_top1": top.condition, "delta_G_top1": top.delta})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/review7/trainval.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
