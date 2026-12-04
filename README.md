# short-proxy-genaug

Code, configurations and per-seed results for the paper "Can the Effect of Generative Data Augmentation Be Estimated in Advance? Distribution Metrics versus Short Proxy Training".
Preprint: https://doi.org/10.5281/zenodo.24156590 (Zenodo; this DOI always points to the latest version).
The first version of the preprint was titled "Can a Short Training Run Choose a Generative Data Augmentation?"; its code and results are release v1.0.0.

This repository contains only what is needed to check and reproduce the experiments and analyses in the paper.
Datasets, generated images and model weights are not included (see "Reproducing").

The table and figure numbers below refer to the current version of the preprint (release v2.0.0).
Results that are kept here but are not reported in the paper are listed separately in "Not reported in the paper".

**Sign of G.** The paper defines G = (loss on real images) − (loss on generated images).
`results/all_conditions.csv`, `results/review/`, `results/review2/` and `results/review3/` store the opposite sign (generated − real); the column or predictor is labelled `G<B>` or `-G` there.
`results/review5/` to `results/review8/`, `results/food_summary.csv` and `results/detection_voc.csv` use the paper's sign.
Every run file in `results/runs/` (after extracting) has `fit_loss_real` and `fit_loss_gen`, from which G can be computed with either sign.

## Contents

| Path | Content |
|---|---|
| `src/augpred/` | Library code: data, models, training, generation, metrics, object detection (`det.py`, `det_generate.py`) |
| `scripts/` | Command-line entry points (below) |
| `configs/` | Experiment settings (`exp/`: conditions and seeds) and generation settings (`gen/`); `det_base.yaml` is the base for object detection |
| `splits/` | Indices of the low-data training and validation subsets |
| `results/runs.tar.gz` | Per-seed result of every training run (one JSON file per run, with the configuration and the training curve). Extract it first: `tar -xzf results/runs.tar.gz -C results` |
| `results/runs.csv`, `results/conditions.csv` | Per-seed and per-condition summaries of the classification runs |
| `results/all_conditions.csv` | One row per classification condition: Δ, p-value, training-free metrics, P and G |
| `results/detection_voc.csv` | One row per object-detection condition: ΔmAP, P and G |
| `results/metrics.csv`, `results/metrics2.csv`, `results/ds_metrics.csv` | Training-free metrics |
| `environment.yml` | Software environment |
| `environment_eval.yml` | Separate environment for the object-detection mAP evaluation (see "Object detection" below) |

## Where each part of the paper comes from

### Main text

| Paper | Configs | Scripts | Results |
|---|---|---|---|
| Δ with a fixed iteration budget (Section 4, Table 8) | `exp/phase1_seed_variance.yaml`, `exp/pilot_gen.yaml`, `exp/fixedsteps_gen.yaml` | `run_exp.py`, `aggregate.py` | `runs.csv` |
| Generated images (Figure 1) | `gen/*.yaml` | `generate.py` | (not included) |
| Training-free metrics (FID, FD-DINOv2, class-conditional KID, coverage, Discriminative Span) | | `compute_metrics.py`, `compute_metrics2.py`, `compute_ds.py` | `metrics*.csv`, `ds_metrics.csv` |
| P and G (proxy runs) | same experiment files as the full runs | `run_exp.py --steps <B> --seeds 0 1 2 --prefix proxyfit<B>__` | `runs/proxyfit*` |
| Table 1 (rank correlation of each predictor with Δ, 95% interval for G), Figure 2 | | `build_table.py`, `review_analyses.py` | `all_conditions.csv`, `review/` |
| Table 2 (ImageNet-100, ResNet-50 from scratch, 224px) | `exp/in100_phase1.yaml`, `exp/in100_gen.yaml`, `gen/imagenet100.yaml` | `prepare_imagenet100.py`, `run_exp.py`, `build_table.py` | `runs/in100_*`, `runs/proxyfit2000__in100_gen`, `all_conditions.csv` |
| Table 3 (selection: top 3 by G or P chosen by validation accuracy, random k at equal cost, approximate Successive Halving, union of G and P) | proxy runs of several lengths (below) | `review7_analysis.py`, `review8_analysis.py` | `review7/selection.csv`, `review8/selection.csv` |
| Table 4 (cost) | | `cost_table.py` (needs the generated images; the ImageNet-100 row was summed by hand from the timings of the same runs) | `cost.csv` |
| Table 5 (object detection, VOC2007 + Faster R-CNN) | `det_base.yaml`, `exp/voc_phase1.yaml`, `exp/voc_gen.yaml`, `gen/voc.yaml` | `prepare_voc2007.py`, `generate_det.py`, `run_det.py`, `build_det_table.py`, `review8_analysis.py` | `runs/voc_*`, `runs/proxyfit1000__voc_gen`, `runs/basecheck__voc_gen`, `detection_voc.csv`, `review8/det_rho.csv` |
| Table 6 (near-duplicates and colour patches) | `exp/shortcut_gen.yaml` | `make_shortcut_sets.py`, `review5_analysis.py` | `review5/` |
| Section 6: Flowers102 with TrivialAugment | `exp/flowers_ta_gen.yaml` | `review5_analysis.py` | `review5/` |
| Section 6: sets generated from one seed (reduced diversity) | `exp/review6_gen.yaml`, `gen/review6.yaml` | `review6_diversity.py`, `review6_analysis.py` | `review6/` |

### Appendix

| Paper | Configs | Scripts | Results |
|---|---|---|---|
| Appendices A–C, Table 7 (settings, training and generation details, detection setup) | `base.yaml`, `det_base.yaml`, `exp/*.yaml`, `gen/*.yaml` | | |
| Table 8 (fixed epochs vs. fixed iterations) | `exp/phase1_seed_variance.yaml`, `exp/fixedsteps_gen.yaml` | `aggregate.py` | `runs.csv` |
| Table 9 (trivial predictors, partial correlation, other early-training signals) | | `review2_baselines.py`, `review2_early.py` | `runs/cart*`, `runs/trunc*`, `review2/` |
| Table 10 (robustness: top half, NDCG, leave one family out) | | `review3_analyses.py` | `review3/` |
| Table 11 (intervals for ρ(G,Δ) − ρ(P,Δ): bootstrap and Zou's method) | | `review7_analysis.py`, `review8_analysis.py` | `review7/rho_boot.csv`, `review8/zou.csv` |
| Table 12 (removing or regenerating high-loss images) | `exp/filter_gen.yaml`, `gen/filter.yaml` | `run_exp.py --sample-loss-dir`, `make_filter_scores.py` | `runs/proxysample1000__*`, `filter_scores/`, `runs/filter_gen` |
| Table 13 (Food-101) | `exp/food_*.yaml`, `gen/food.yaml` | `prepare_food101.py`, `food_analysis.py` | `runs/food_*`, `food_summary.csv` |
| Table 14 (G from a subset of the generated images, with and without repetition) | same experiment files, `run_exp.py --gen-ratio <r> [--gen-repeat <k>]` | `review7_repeat.py` | `runs/frac*`, `runs/rep*`, `review7/repeat.csv` |

### Not reported in the paper

These results were produced while preparing the paper and are kept for completeness.

| Part | Configs | Scripts | Results |
|---|---|---|---|
| Selection chosen by test accuracy (the selection table of the first version) | | `selection_sim.py` | `selection_sim.csv` |
| On top of TrivialAugment, CIFAR-100 | `exp/combo_gen.yaml` | `run_exp.py` | `runs/combo_gen`, `runs/proxyfit1000__combo_gen` |
| Seed noise of G, real vs. generated loss, proxy length, detection loss components | | `review7_analysis.py` | `review7/g_noise.csv`, `loss_split.csv`, `proxy_length.csv`, `det_components.csv` (uses `runs/proxyfit{250,500,1000,2000,4000}__*`) |
| Moving the validation data into training (baseline) | `exp/trainval_base.yaml`, `exp/in100_trainval.yaml` | `review7_repeat.py` | `runs/trainval_base`, `runs/in100_trainval`, `review7/trainval.csv` |
| Doubled full-run budget (32000 iterations) | `exp/budget32k_gen.yaml` | `run_exp.py` | `runs/budget32k_gen` |

The experiment files group conditions by setting: `fixedsteps_gen`, `labelnoise_gen`, `inpaint_gen`, `ratio_gen`, `heldout_gen`, `sdxl_gen` (CIFAR-100, ResNet-18), `sub1_gen` (second CIFAR-100 subset), `vgg_gen` (VGG-11), `tin_gen`, `tin_gen2` (Tiny-ImageNet), `c100pt_gen`, `vit_gen` (pretrained ResNet-50 and ViT-B/16 on CIFAR-100), `flowers_gen` (Flowers102), `food_r50_gen`, `food_vit_gen` (Food-101), `in100_gen` (ImageNet-100), `voc_gen` (VOC2007 detection), `combo_gen`, `flowers_ta_gen` (on top of TrivialAugment), `filter_gen`, `shortcut_gen`, `review6_gen`, `trainval_base`, `in100_trainval`, `budget32k_gen`, `metric_models` (classifiers used by some training-free metrics).
`*_phase1` and `steps<N>__` runs choose the iteration budget; `extra__` runs are additional seeds; `basecheck__voc_gen` holds extra baseline seeds for detection.

## Reproducing

There are two ways to use this repository.
(A) checks the numbers in the paper from the included results and needs no GPU or dataset.
(B) reruns the experiments from scratch and needs a GPU, the datasets and several days of compute.

### Setup (both)

```bash
conda env create -f environment.yml && conda activate augpred
tar -xzf results/runs.tar.gz -C results    # unpack the per-seed results (every analysis reads them)
```

### (A) Recompute the paper's numbers from the included results

Each script reads `results/` and prints or writes the numbers of the tables it is listed for in "Where each part of the paper comes from".
LaTeX tables that the scripts produce are written to `results/tables/`.

```bash
python scripts/aggregate.py               # per-seed results -> results/runs.csv, results/conditions.csv (Delta per condition)
python scripts/build_table.py             # all conditions with Delta, FID, DS, P, G -> results/all_conditions.csv (Tables 1 and 2, Figure 2)
python scripts/build_det_table.py         # object detection -> results/detection_voc.csv (Table 5)
python scripts/review_analyses.py         # rank correlations without label noise, bootstrap intervals (Table 1)
python scripts/review2_baselines.py       # trivial predictors and partial correlation controlling for strength and ratio (Table 9)
python scripts/review2_early.py           # confidence, EL2N, learning-curve extrapolation and validation loss (Table 9)
python scripts/review3_analyses.py        # robustness: top half, NDCG, leave one family out (Table 10)
python scripts/food_analysis.py           # Food-101 (Table 13)
python scripts/review5_analysis.py        # Flowers102 with TrivialAugment, near-duplicates and colour patches (Section 6, Table 6)
python scripts/review6_analysis.py        # sets with reduced diversity (Section 6)
python scripts/review7_analysis.py        # selection by validation accuracy, intervals (Tables 3 and 11) -> results/review7/
python scripts/review7_repeat.py          # G from repeated subsets (Table 14) -> results/review7/
python scripts/review8_analysis.py        # random k, Successive Halving, union of G and P, Zou intervals, detection rho (Tables 3, 5 and 11) -> results/review8/ (run after review7_analysis.py)
```

### (B) Rerun the experiments

Steps 1 to 4 are in the order they must be run.

**1. Prepare the datasets** (downloads or reads the raw data and saves the low-data subsets given in `splits/`)

```bash
python scripts/prepare_cifar100.py        # also prepare_tinyimagenet.py, prepare_flowers102.py, prepare_food101.py, prepare_imagenet100.py, prepare_voc2007.py
```

**2. Generate the images** (Stable Diffusion; the images are cached under `data/generated/` and are not regenerated)

```bash
python scripts/generate.py configs/gen/pilot.yaml
```

Each experiment file in `configs/exp/` needs the images of these generation files:

| Experiment files | Generation files |
|---|---|
| `fixedsteps_gen`, `labelnoise_gen`, `ratio_gen`, `pilot_gen`, `budget32k_gen` | `pilot.yaml` (`budget32k_gen` also `inpaint.yaml`, `heldout.yaml`) |
| `inpaint_gen`, `heldout_gen`, `sdxl_gen` | the file of the same name |
| `combo_gen`, `vgg_gen`, `c100pt_gen`, `vit_gen` | `pilot.yaml`, `inpaint.yaml`, `heldout.yaml` (`c100pt_gen` and `vit_gen` also `sdxl.yaml`) |
| `filter_gen` | `pilot.yaml`, `heldout.yaml`, `filter.yaml` |
| `sub1_gen`, `tin_gen`, `tin_gen2`, `flowers_gen`, `food_*_gen`, `review6_gen` | the file of the same name (`flowers.yaml`, `food.yaml`, ...; `tin_gen2` uses `tin.yaml`; `flowers_ta_gen` uses `flowers.yaml`) |
| `in100_gen` | `imagenet100.yaml` |
| `voc_gen` | `python scripts/generate_det.py configs/gen/voc.yaml` (written to `data/generated_det/`) |
| `shortcut_gen` | `python scripts/make_shortcut_sets.py` (built from existing generated images, no diffusion model) |
| `trainval_base`, `in100_trainval` | none (real images only) |

**3. Train the full runs** (train with the images added and measure the test accuracy; this gives Delta; one condition x seed per result file)

```bash
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml
```

**4. Train the proxy runs** (the short runs that give P and G; 1000 iterations from scratch, 250 for the pretrained models, 2000 for ImageNet-100)

```bash
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --steps 1000 --seeds 0 1 2 --prefix proxyfit1000__
```

Extra runs for Table 9 (the early-training signals the paper compares G with):

```bash
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --steps 1000 --seeds 0 1 2 --prefix cart1000__ --fit-checkpoints 5   # per-image outputs during training (confidence, EL2N)
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --stop-at 1000 --seeds 0 1 2 --prefix trunc1000__                     # full schedule stopped early (learning-curve extrapolation)
```

Extra runs for Successive Halving (Table 3) and Table 14:

```bash
# proxy runs of other lengths (Successive Halving): B = 500, 2000, 4000 from scratch; 250, 500 for the pretrained models
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --steps 2000 --seeds 0 1 2 --prefix proxyfit2000__
# G from a subset of the generated images: 10% / 25% without repetition, and repeated to a mix ratio of 1.0
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --steps 1000 --seeds 0 1 2 --gen-ratio 0.1 --prefix frac10_1000__
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --steps 1000 --seeds 0 1 2 --gen-ratio 0.1 --gen-repeat 10 --prefix rep10_1000__
python scripts/run_exp.py configs/exp/fixedsteps_gen.yaml --steps 1000 --seeds 0 1 2 --gen-ratio 0.25 --gen-repeat 4 --prefix rep25_1000__
```

Then run the scripts of (A).
Training-free metrics (FID, KID, Discriminative Span and others) are computed before that with
`python scripts/compute_metrics.py <exp.yaml>`, `compute_metrics2.py` and `compute_ds.py` (they write `results/metrics*.csv` and `results/ds_metrics.csv`).

Runs whose results already exist are skipped (`--force` overwrites, `--only <condition>` selects conditions).
Experiments were run on a single 16 GB GPU, one job at a time.
Tiny-ImageNet and ImageNet-100 are subject to the ImageNet terms of access, and VOC2007 to the VOC terms; images derived from them are not distributed.

### Object detection

Detection uses `scripts/run_det.py` in place of `run_exp.py`, with the same options:

```bash
conda env create -f environment_eval.yml                 # env augpred-eval, used only for the mAP evaluation
python scripts/run_det.py configs/exp/voc_gen.yaml --seeds 0 1 2                                  # full runs (3000 iterations)
python scripts/run_det.py configs/exp/voc_gen.yaml --steps 1000 --seeds 0 1 2 --prefix proxyfit1000__   # proxy runs
```

The mAP evaluation (pycocotools) runs in a separate process in the env `augpred-eval` (Python from conda-forge), because Python from the default conda channel occasionally crashed during it.
By default it uses `~/miniconda3/envs/augpred-eval/bin/python`; set `COCO_EVAL_PYTHON` to use a Python interpreter elsewhere.

## Archive and citation

Each release is archived on Zenodo.
Release v2.0.0 matches the current version of the preprint.
Release v1.0.0 matches the first version of the preprint: [10.5281/zenodo.24156494](https://doi.org/10.5281/zenodo.24156494); it does not contain ImageNet-100, object detection or the selection baselines of Table 3.

## License

MIT (see `LICENSE`).
