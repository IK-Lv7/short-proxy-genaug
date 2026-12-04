"""Further analyses of the selection and of the correlation comparison. CPU only; computed from the existing run JSON files.

Outputs (results/review8/):
- selection.csv : simulation of choosing a candidate. Adds these strategies to those of review7_analysis.py:
    * "random k (budget of G top-3)": full runs of k randomly chosen candidates, with the same iterations as G top-3
      (k = 3 + n * 3 * B // full, i.e. rounded down, capped at the number of candidates n)
    * "successive halving": start from proxy runs of 6.25% of the full run, keep the top half by one-seed validation accuracy and double the budget.
      The survivors get one full run each and are chosen by validation accuracy. Approximation using existing proxy runs of different lengths
      (separate runs whose learning-rate schedule is shortened to each length, not continued runs). If a candidate has no run at a length,
      the longest shorter run is used
    * "G or P top-3": full runs of the union of the top 3 by G and the top 3 by P
  Candidates are chosen by the one-seed val accuracy of the full run (main) or by test accuracy. Evaluation always uses the seed-mean test Delta
- zou.csv : interval for rho(G,Delta) - rho(P,Delta) as a difference of dependent correlations (Zou 2007; Fisher z for Spearman with SE = sqrt(1.06/(n-3))),
  next to the bootstrap intervals of review7_analysis.py
- det_rho.csv : rho(G,Delta) and rho(P,Delta) for object detection (Delta against the 8-seed baseline)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review7_analysis as R7  # noqa: E402

OUT = ROOT / "results/review8"
RUNS = ROOT / "results/runs"


def proxy_val(exp, cond, B):
    """Per-seed val accuracy of the proxy runs with budget B; None if missing."""
    rs = R7.jl(RUNS / f"proxyfit{B}__{exp}" / cond)
    return np.array([r["val_acc"] for r in rs]) * 100 if rs else None


def budgets_of(exps):
    bs = set()
    for e in exps:
        for p in RUNS.glob(f"proxyfit*__{e}"):
            b = p.name.split("__")[0].replace("proxyfit", "")
            if b.isdigit():
                bs.add(int(b))
    return sorted(bs)


def sh_values(d, B, full):
    """Per-candidate, per-budget val accuracy of the proxy runs (per seed). Budgets double from B while below half of the full run."""
    avail = [b for b in budgets_of(d.experiment.unique()) if b >= B and b < full / 2]
    ladder = [B]
    while ladder[-1] * 2 in avail:
        ladder.append(ladder[-1] * 2)
    vals = []
    for r in d.itertuples():
        row, last = {}, None
        for b in ladder:
            v = proxy_val(r.experiment, r.condition, b)
            if v is None:
                v = last
            row[b] = last = v
        vals.append(row)
    return ladder, vals


def selection(d, B, full, rng, n_draw=2000):
    out = R7.selection(d, B, full, rng, n_draw)
    true = d.delta.to_numpy()
    best, n = true.max(), len(d)
    # random k with the cost of G top-3
    k = min(n, 3 + int(n * 3 * B // full))
    ladder, vals = sh_values(d, B, full)
    for by in ["test", "val"]:
        reg_r, reg_sh, cost_sh = [], [], []
        for _ in range(n_draw):
            kk = [rng.integers(len(t)) for t in d.test]
            score = np.array([(t if by == "test" else vv)[i] for t, vv, i in zip(d.test, d.val, kk)])
            cand = rng.permutation(n)[:k]
            reg_r.append(best - true[cand[np.argmax(score[cand])]])
            # successive halving: keep the top half by one-seed val accuracy in each round
            alive, cost = np.arange(n), 0
            for b in ladder:
                v = np.array([vals[i][b][rng.integers(len(vals[i][b]))] for i in alive])
                cost += len(alive) * b
                keep = max(1, int(np.ceil(len(alive) / 2)))
                alive = alive[np.argsort(-v, kind="stable")[:keep]]
            cost += len(alive) * full
            reg_sh.append(best - true[alive[np.argmax(score[alive])]])
            cost_sh.append(cost)
        out.append({"strategy": "random k (budget of G top-3)", "select_by": by, "regret": np.mean(reg_r),
                     "p_harm": np.nan, "cost_rel": k / n, "k": k})
        out.append({"strategy": "successive halving", "select_by": by, "regret": np.mean(reg_sh),
                     "p_harm": np.nan, "cost_rel": np.mean(cost_sh) / (n * full), "k": "->".join(str(b) for b in ladder)})
    # full runs of the union of the top 3 by G and by P (up to 6). A separate random stream keeps the other numbers unchanged
    rng2 = np.random.default_rng(1)
    union = np.union1d(np.argsort(-d.G.to_numpy())[:3], np.argsort(-d.P.to_numpy())[:3])
    for by in ["test", "val"]:
        reg = []
        for _ in range(n_draw):
            kk = [rng2.integers(len(t)) for t in d.test]
            score = np.array([(t if by == "test" else vv)[i] for t, vv, i in zip(d.test, d.val, kk)])
            reg.append(best - true[union[np.argmax(score[union])]])
        out.append({"strategy": "G or P top-3", "select_by": by, "regret": np.mean(reg), "p_harm": np.nan,
                    "cost_rel": (len(union) * full + n * 3 * B) / (n * full), "k": len(union)})
    return out


def zou(G, P, D):
    """95% interval for rho(G,D) - rho(P,D) (Zou 2007, overlapping dependent correlations)."""
    n = len(D)
    r1, r2, r12 = R7.rho(G, D), R7.rho(P, D), R7.rho(G, P)
    se = np.sqrt(1.06 / (n - 3))

    def ci(r):
        z = np.arctanh(np.clip(r, -0.9999, 0.9999))
        return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    (l1, u1), (l2, u2) = ci(r1), ci(r2)
    c = ((r12 - r1 * r2 / 2) * (1 - r1 ** 2 - r2 ** 2 - r12 ** 2) + r12 ** 3) / ((1 - r1 ** 2) * (1 - r2 ** 2))
    lo = r1 - r2 - np.sqrt((r1 - l1) ** 2 + (u2 - r2) ** 2 - 2 * c * (r1 - l1) * (u2 - r2))
    hi = r1 - r2 + np.sqrt((u1 - r1) ** 2 + (r2 - l2) ** 2 - 2 * c * (u1 - r1) * (r2 - l2))
    return r1, r2, lo, hi


def det_rho():
    d = pd.read_csv(ROOT / "results/detection_voc.csv")
    return pd.DataFrame([{"n": len(d), "rho_G": R7.rho(d.G1000, d.delta_map_b8), "rho_P": R7.rho(d.P1000, d.delta_map_b8),
                          "rho_G_3seed_base": R7.rho(d.G1000, d.delta_map), "rho_P_3seed_base": R7.rho(d.P1000, d.delta_map)}])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    metrics = R7.image_metrics()
    boot = pd.read_csv(ROOT / "results/review7/rho_boot.csv").set_index(["setting", "conditions"])
    sel, zz = [], []
    for name, exps, B, full, src in R7.SETTINGS:
        d = R7.load_setting(exps, B, src, metrics)
        for r in selection(d, B, full, rng):
            sel.append({"setting": name, "n": len(d), **r})
        for sub, dd in [("all", d), ("no noise", d[~d.noisy])]:
            if len(dd) < 5:
                continue
            r1, r2, lo, hi = zou(dd.G.to_numpy(), dd.P.to_numpy(), dd.delta.to_numpy())
            b = boot.loc[(name, sub)]
            zz.append({"setting": name, "conditions": sub, "n": len(dd), "rho_G": r1, "rho_P": r2,
                       "zou_lo": lo, "zou_hi": hi, "boot_lo": b.diff_lo, "boot_hi": b.diff_hi})
    tables = {"selection": pd.DataFrame(sel), "zou": pd.DataFrame(zz), "det_rho": det_rho()}
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 250, "display.max_rows", 500):
        for k, t in tables.items():
            t.to_csv(OUT / f"{k}.csv", index=False)
            print(f"\n== {k}\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
