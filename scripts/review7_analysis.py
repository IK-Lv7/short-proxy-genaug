"""Additional analyses (selection, intervals, seed noise, proxy length). CPU only; computed from the existing run JSON files.

Outputs (results/review7/):
- selection.csv   : simulation of choosing a candidate: top 1/3 by G and P, top 1 by FID and DS, a fixed choice (always img2img s=1.0), random 3,
                    and training all. Candidates are chosen by the test or by the val accuracy of the full run (evaluation always uses the 3-5-seed mean test Delta)
- rho_boot.csv    : rho(G,Delta), rho(P,Delta) and a 95% bootstrap interval (resampling conditions) for rho(G) - rho(P)
- g_noise.csv     : seed standard deviation of G and its ratio to the standard deviation between conditions
- loss_split.csv  : which of the real-image and generated-image losses moves between conditions
- proxy_length.csv: rho(G,Delta) and the between/within-seed ratio for different proxy lengths (fraction of the full run)
- det_components.csv: G for object detection split by loss component
G always uses the paper's sign (real-image loss - generated-image loss; larger is better).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results/review7"
RUNS = ROOT / "results/runs"
FIXED = "img2img_s1.0_r1.0"  # fixed choice: always img2img with strength 1.0 at full ratio

# (name, experiments, proxy budget B, full-run iterations, experiment to take FID/DS from (settings sharing images use the original experiment))
SETTINGS = [
    ("CIFAR-100 (I), ResNet-18", ["fixedsteps_gen", "labelnoise_gen", "inpaint_gen", "ratio_gen", "heldout_gen"], 1000, 16000, None),
    ("CIFAR-100 (II), ResNet-18", ["sub1_gen"], 1000, 16000, None),
    ("Tiny-ImageNet, ResNet-18", ["tin_gen", "tin_gen2"], 1000, 16000, None),
    ("CIFAR-100 (I), VGG-11", ["vgg_gen"], 1000, 16000, "main"),
    ("CIFAR-100 (I), ResNet-50 (pt)", ["c100pt_gen"], 250, 4000, "main"),
    ("CIFAR-100 (I), ViT-B/16 (pt)", ["vit_gen"], 250, 4000, "main"),
    ("Flowers102, ResNet-50 (pt)", ["flowers_gen"], 250, 4000, None),
    ("Food-101, ResNet-50 (pt)", ["food_r50_gen"], 250, 4000, None),
    ("Food-101, ViT-B/16 (pt)", ["food_vit_gen"], 250, 4000, "food_r50_gen"),
    ("ImageNet-100, ResNet-50", ["in100_gen"], 2000, 32000, None),
]


def jl(p):
    return [json.loads(f.read_text()) for f in sorted(Path(p).glob("seed*.json"))]


def conditions(exp):
    e = yaml.safe_load((ROOT / f"configs/exp/{exp}.yaml").read_text())
    ref = e.get("reference", "baseline")
    rexp, rcond = ref.split("/") if "/" in ref else (exp, ref)
    return [c for c in e["conditions"] if c != "baseline"], (rexp, rcond)


def image_metrics():
    """(experiment, condition) -> fid, ds_nnls. Settings that share images look up the original experiment by condition name."""
    from augpred.results import load
    d = load()
    m = {(r.experiment, r.condition): (r.fid, r.ds_nnls) for r in d.itertuples()}
    met = pd.read_csv(ROOT / "results/metrics.csv")
    ds = pd.read_csv(ROOT / "results/ds_metrics.csv")
    for r in met.merge(ds, on=["experiment", "condition"], how="left").itertuples():
        if (r.experiment, r.condition) not in m or pd.isna(m[(r.experiment, r.condition)][0]):
            m[(r.experiment, r.condition)] = (r.fid, getattr(r, "ds_nnls", np.nan))
    main = {c: v for (e, c), v in m.items() if e in SETTINGS[0][1] + ["sdxl_gen"]}
    return m, main


def load_setting(exps, B, src, metrics):
    m, main = metrics
    rows = []
    for exp in exps:
        conds, (rexp, rcond) = conditions(exp)
        base = jl(RUNS / rexp / rcond)
        b_test = np.mean([r["test_acc"] for r in base]) * 100
        pbase = jl(RUNS / f"proxyfit{B}__{rexp}" / rcond)
        b_pval = np.mean([r["val_acc"] for r in pbase]) * 100
        for c in conds:
            rs, px = jl(RUNS / exp / c), jl(RUNS / f"proxyfit{B}__{exp}" / c)
            if not rs or not px:
                continue
            g = np.array([r["fit_loss_real"] - r["fit_loss_gen"] for r in px])
            if src == "main":
                fid, dsv = main.get(c, (np.nan, np.nan))
            elif src:
                fid, dsv = m.get((src, c), (np.nan, np.nan))
            else:
                fid, dsv = m.get((exp, c), (np.nan, np.nan))
            rows.append({
                "experiment": exp, "condition": c, "noisy": "noise" in c or "wrong" in c,
                "test": np.array([r["test_acc"] for r in rs]) * 100 - b_test,  # per-seed Delta (for the selection simulation)
                "val": np.array([r["val_acc"] for r in rs]) * 100,
                "delta": round(np.mean([r["test_acc"] for r in rs]) * 100 - b_test, 6),  # rounded so that equal accuracies tie
                "G": g.mean(), "G_sd": g.std(ddof=1),
                "loss_real": np.mean([r["fit_loss_real"] for r in px]), "loss_gen": np.mean([r["fit_loss_gen"] for r in px]),
                "P": np.mean([r["val_acc"] for r in px]) * 100 - b_pval,
                "fid": fid, "ds": dsv,
            })
    return pd.DataFrame(rows)


def selection(d, B, full, rng, n_draw=2000):
    true = d.delta.to_numpy()
    best = true.max()
    n = len(d)
    proxy_cost = n * 3 * B
    strategies = {
        "all": (np.arange(n), 0),
        "random 3": (None, 0),
        "FID top-1": (np.argsort(d.fid.to_numpy())[:1], 0) if d.fid.notna().all() else None,
        "DS top-1": (np.argsort(-d.ds.to_numpy())[:1], 0) if d.ds.notna().all() else None,
        f"fixed ({FIXED})": (np.flatnonzero(d.condition.to_numpy() == FIXED), 0) if (d.condition == FIXED).any() else None,
        "G top-1": (np.argsort(-d.G.to_numpy())[:1], proxy_cost),
        "G top-3": (np.argsort(-d.G.to_numpy())[:3], proxy_cost),
        "P top-1": (np.argsort(-d.P.to_numpy())[:1], proxy_cost),
        "P top-3": (np.argsort(-d.P.to_numpy())[:3], proxy_cost),
    }
    out = []
    for name, v in strategies.items():
        if v is None:
            continue
        idx, pc = v
        for by in ["test", "val"]:
            reg, harm = [], []
            for _ in range(n_draw):
                k = [rng.integers(len(t)) for t in d.test]  # one full-run seed per candidate (test and val of the same seed are paired)
                score = np.array([(t if by == "test" else vv)[i] for t, vv, i in zip(d.test, d.val, k)])
                cand = rng.permutation(n)[:3] if idx is None else idx
                pick = true[cand[np.argmax(score[cand])]]
                reg.append(best - pick)
                harm.append(pick < 0)
            kk = n if name == "all" else (3 if idx is None else len(idx))
            out.append({"strategy": name, "select_by": by, "regret": np.mean(reg),
                        "p_harm": np.mean(harm),
                        "cost_rel": (kk * full + pc) / (n * full)})
    return out


def rho(a, b):
    return stats.spearmanr(a, b)[0]


def boot_diff(d, rng, n_boot=5000):
    n = len(d)
    G, P, D = d.G.to_numpy(), d.P.to_numpy(), d.delta.to_numpy()
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(n, size=n)
        if len(np.unique(D[i])) < 3:
            continue
        diffs.append(rho(G[i], D[i]) - rho(P[i], D[i]))
    diffs = np.array(diffs)
    diffs = diffs[~np.isnan(diffs)]
    return np.percentile(diffs, [2.5, 97.5]), np.mean(diffs > 0)


def proxy_length(rows):
    """The 20 main CIFAR-100 (I) conditions (all but heldout) and Tiny-ImageNet have proxy runs with 4 budgets."""
    cases = [("CIFAR-100 (I), ResNet-18", ["fixedsteps_gen", "labelnoise_gen", "inpaint_gen", "ratio_gen"], [500, 1000, 2000, 4000], 16000),
             ("Tiny-ImageNet, ResNet-18", ["tin_gen", "tin_gen2"], [1000, 2000, 4000], 16000),
             ("CIFAR-100 (I), ResNet-50 (pt)", ["c100pt_gen"], [250, 500], 4000),
             ("CIFAR-100 (I), ViT-B/16 (pt)", ["vit_gen"], [250, 500], 4000),
             ("Flowers102, ResNet-50 (pt)", ["flowers_gen"], [250, 500, 1000], 4000),
             ("ImageNet-100, ResNet-50", ["in100_gen"], [500, 2000], 32000)]
    for name, exps, budgets, full in cases:
        for B in budgets:
            d = load_setting(exps, B, None, (dict(), dict()))
            if d.empty:
                continue
            for sub, dd in [("all", d), ("no noise", d[~d.noisy])]:
                rows.append({"setting": name, "B": B, "frac": B / full, "conditions": sub, "n": len(dd),
                             "rho_G": rho(dd.G, dd.delta),
                             "between_over_within": dd.G.std(ddof=1) / np.sqrt(np.mean(dd.G_sd ** 2))})


def det_components():
    rows = []
    for c in sorted(p.name for p in (RUNS / "proxyfit1000__voc_gen").iterdir() if p.name != "baseline"):
        px = jl(RUNS / "proxyfit1000__voc_gen" / c)
        row = {"condition": c}
        for k in px[0]["fit_loss_gen_components"]:
            v = [r["fit_loss_real_components"][k] - r["fit_loss_gen_components"][k] for r in px]
            row[k] = np.mean(v)
            row[k + "_sd"] = np.std(v, ddof=1)
        g = [r["fit_loss_real"] - r["fit_loss_gen"] for r in px]
        row["G"], row["G_sd"], row["G_seeds"] = np.mean(g), np.std(g, ddof=1), " ".join(f"{x:+.4f}" for x in g)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    metrics = image_metrics()
    sel, rb, noise, split = [], [], [], []
    for name, exps, B, full, src in SETTINGS:
        d = load_setting(exps, B, src, metrics)
        for r in selection(d, B, full, rng):
            sel.append({"setting": name, "n": len(d), **r})
        for sub, dd in [("all", d), ("no noise", d[~d.noisy])]:
            if len(dd) < 5:
                continue
            ci, pgt = boot_diff(dd, rng)
            rb.append({"setting": name, "conditions": sub, "n": len(dd), "rho_G": rho(dd.G, dd.delta), "rho_P": rho(dd.P, dd.delta),
                       "rho_FID": rho(-dd.fid, dd.delta) if dd.fid.notna().all() else np.nan,
                       "rho_DS": rho(dd.ds, dd.delta) if dd.ds.notna().all() else np.nan,
                       "diff_lo": ci[0], "diff_hi": ci[1], "p_diff_gt0": pgt})
            split.append({"setting": name, "conditions": sub, "n": len(dd),
                          "sd_loss_real": dd.loss_real.std(ddof=1), "sd_loss_gen": dd.loss_gen.std(ddof=1),
                          "rho_G": rho(dd.G, dd.delta), "rho_neg_loss_gen": rho(-dd.loss_gen, dd.delta),
                          "rho_neg_loss_real": rho(-dd.loss_real, dd.delta)})
        noise.append({"setting": name, "n": len(d), "G_sd_median": d.G_sd.median(), "G_sd_max": d.G_sd.max(),
                      "G_between_sd": d.G.std(ddof=1), "between_over_within": d.G.std(ddof=1) / np.sqrt(np.mean(d.G_sd ** 2))})
    pl = []
    proxy_length(pl)
    tables = {"selection": pd.DataFrame(sel), "rho_boot": pd.DataFrame(rb), "g_noise": pd.DataFrame(noise),
              "loss_split": pd.DataFrame(split), "proxy_length": pd.DataFrame(pl), "det_components": det_components()}
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 250, "display.max_rows", 500):
        for k, t in tables.items():
            t.to_csv(OUT / f"{k}.csv", index=False)
            print(f"\n== {k}\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
