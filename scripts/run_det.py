"""Train every condition x seed of an object-detection experiment file (detection version of run_exp.py). Existing runs are skipped.

Example: python scripts/run_det.py configs/exp/voc_phase1.yaml [--only <cond>] [--seeds 0] [--steps N] [--prefix proxy__]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from augpred.config import deep_update, expand_experiment, run_path  # noqa: E402
from augpred.det import train_det  # noqa: E402
from augpred.train import save_result  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exp")
    p.add_argument("--results", default="results")
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    p.add_argument("--steps", type=int)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--prefix", default="")
    p.add_argument("--eval-max-test", type=int, help="for quick checks: evaluate only the first N test images")
    a = p.parse_args()
    exp, runs = expand_experiment(a.exp, base_path="configs/det_base.yaml")
    exp = {**exp, "name": a.prefix + exp["name"]}
    if a.seeds is not None:
        first = runs[0][1]
        runs = [(c, s, cfg) for c, s0, cfg in runs if s0 == first for s in a.seeds]
    if a.steps:
        runs = [(c, s, deep_update(cfg, {"train": {"steps": a.steps, "record_every": max(a.steps // 10, 1)}})) for c, s, cfg in runs]
    if a.eval_max_test:
        runs = [(c, s, deep_update(cfg, {"train": {"eval_max_test": a.eval_max_test}})) for c, s, cfg in runs]
    for cond, seed, cfg in runs:
        if a.only and cond not in a.only:
            continue
        out = run_path(a.results, exp["name"], cond, seed)
        if out.exists() and not a.force:
            print(f"[skip] {cond} seed={seed}")
            continue
        cfg = deep_update(cfg, {"train": {"save_model": f"data/models/det/{exp['name']}/{cond}_seed{seed}.pt"}})
        print(f"[run] {exp['name']} / {cond} / seed={seed}", flush=True)
        res = train_det(cfg, seed, log=lambda s: print(s, flush=True))
        res.update(experiment=exp["name"], condition=cond)
        save_result(res, out)
        print(f"[done] {cond} seed={seed} test_map={res['test_map']:.4f} ap50={res['test_ap50']:.4f} ({res['wall_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
