"""Training and evaluation for object detection (Faster R-CNN + VOC2007). Separate from train.py (classification); only the result JSON has the same form.

- Ground-truth boxes exclude difficult ones. In evaluation (pycocotools) difficult boxes are set to iscrowd=1 and ignored
- No detector weights are used; only the ImageNet backbone initialises the model (no weights that have seen VOC boxes)
- fit_loss_*: at the end of training, the per-image loss (sum of the 4 components) is measured in train mode, under no_grad, with a fixed random state per image.
  G = real-image loss - generated-image loss (paper's sign). torchvision detectors return losses only in train mode.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .train import git_commit, set_seed

LOSS_KEYS = ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg")


class VOCDet(Dataset):
    def __init__(self, root, ann, ids, train, flip=True, gen_dir=None):
        """With gen_dir, the images of ids are replaced by <gen_dir>/<id>.png (generated images). Boxes are the original annotations."""
        self.root, self.ann, self.ids, self.train, self.flip = Path(root), ann, list(ids), train, flip
        self.gen_dir = Path(gen_dir) if gen_dir else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        a = self.ann[self.ids[k]]
        path = self.gen_dir / f"{self.ids[k]}.png" if self.gen_dir else self.root / a["file"]
        im = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)
        objs = [o for o in a["objects"] if not (self.train and o["difficult"])]
        boxes = torch.tensor([o["box"] for o in objs], dtype=torch.float32).reshape(-1, 4)
        boxes[:, :2] -= 1  # VOC coordinates start at 1
        labels = torch.tensor([o["label"] for o in objs], dtype=torch.int64)
        im = im.float() / 255
        if self.train and self.flip and torch.rand(1).item() < 0.5:
            im = im.flip(-1)
            w = im.shape[-1]
            boxes = torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], 1)
        return im, {"boxes": boxes, "labels": labels, "difficult": torch.tensor([o["difficult"] for o in objs], dtype=torch.int64),
                    "image_id": k}


def collate(b):
    return tuple(zip(*b))


def build_detector(mcfg):
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    if mcfg["name"] != "fasterrcnn_r50_fpn":
        raise ValueError(mcfg["name"])
    return fasterrcnn_resnet50_fpn(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1, num_classes=21,
                                   min_size=mcfg["min_size"], max_size=mcfg["max_size"])


def load_det_data(cfg):
    d = cfg["data"]
    root = Path(d["root"])
    ann = json.loads((root / "annotations.json").read_text())
    sp = json.loads(Path(d["split"]).read_text())
    return root, ann, sp


@torch.no_grad()
def evaluate_map(model, ds, device, amp, batch_size=16, max_images=None):
    """Return mAP@[.5:.95] and AP50 with pycocotools."""
    n = len(ds) if max_images is None else min(max_images, len(ds))
    loader = DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size, collate_fn=collate, num_workers=8)
    gt = {"images": [], "annotations": [], "categories": [{"id": i} for i in range(1, 21)]}
    dets, aid = [], 1
    model.eval()
    for xs, ts in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model([x.to(device) for x in xs])
        for x, t, o in zip(xs, ts, out):
            iid = int(t["image_id"])
            gt["images"].append({"id": iid, "height": x.shape[1], "width": x.shape[2]})
            for b, l, df in zip(t["boxes"].tolist(), t["labels"].tolist(), t["difficult"].tolist()):
                w, h = b[2] - b[0], b[3] - b[1]
                gt["annotations"].append({"id": aid, "image_id": iid, "category_id": l, "bbox": [b[0], b[1], w, h],
                                          "area": w * h, "iscrowd": int(df)})
                aid += 1
            for b, l, s in zip(o["boxes"].float().cpu().tolist(), o["labels"].tolist(), o["scores"].float().cpu().tolist()):
                dets.append({"image_id": iid, "category_id": l, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s})
    if not dets:
        return {"map": 0.0, "ap50": 0.0}
    return coco_map_subprocess(gt, dets)


def coco_map_subprocess(gt, dets):
    """mAP (pycocotools) is computed in a separate process in the dedicated conda env augpred-eval (Python 3.11 from conda-forge, environment_eval.yml).
    Python from the default conda channel (e.g. 3.11.17 in env augpred) occasionally gave impossible errors or
    segfaults here. Python from conda-forge still fails about once in 100, so a failed evaluation is retried on the same input. The cause is unknown.
    Set COCO_EVAL_PYTHON to use a Python elsewhere."""
    import os
    import subprocess
    import tempfile
    py = os.environ.get("COCO_EVAL_PYTHON", str(Path.home() / "miniconda3/envs/augpred-eval/bin/python"))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    with tempfile.TemporaryDirectory() as d:
        pth = Path(d) / "in.json"
        pth.write_text(json.dumps({"gt": gt, "dets": dets}))  # write via dumps (a string) rather than json.dump(fp)
        # occasionally fails with impossible exceptions (e.g. UnboundLocalError) or segfaults on the same input, so retry
        for attempt in range(30):
            r = subprocess.run([py, "-m", "augpred.coco_eval", str(pth)], capture_output=True, text=True, env=env)
            if r.returncode == 0:
                break
            print(f"[coco_eval retry {attempt + 1}] rc={r.returncode} {r.stderr.strip().splitlines()[-1:]}", flush=True)
            time.sleep(5)
    if r.returncode != 0:
        raise RuntimeError(f"coco_eval failed ({r.returncode}): {r.stderr[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


@torch.no_grad()
def fit_losses(model, ds, device, amp, seed=1234):
    """Per-image loss (4 components), in train mode, under no_grad, with a fixed random state per image (so RPN and RoI sampling are the same)."""
    model.train()
    out = np.zeros((len(ds), len(LOSS_KEYS)), np.float64)
    for k in range(len(ds)):
        x, t = ds[k]
        t = {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
        torch.manual_seed(seed + k)
        torch.cuda.manual_seed(seed + k)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            ld = model([x.to(device)], [t])
        out[k] = [float(ld[key]) for key in LOSS_KEYS]
    return out


def train_det(cfg, seed, device="cuda", log=print):
    tcfg = cfg["train"]
    set_seed(seed, False)
    root, ann, sp = load_det_data(cfg)
    real_ds = VOCDet(root, ann, sp["train"], True, cfg["aug"]["flip"])
    gen_ds = None
    gcfg = cfg["aug"].get("generated")
    if gcfg:
        gdir = Path(gcfg.get("root", "data/generated_det")) / gcfg["name"]
        gmeta = json.loads((gdir / "meta.json").read_text())
        gids = sorted(gmeta["ids"])
        assert set(gids) <= set(sp["train"]), "source images of the generated set do not match the training split"
        n_gen = round(gcfg.get("ratio", 1.0) * len(gids))
        gids = sorted(np.random.default_rng(0).permutation(gids)[:n_gen].tolist())  # the mix ratio uses a fixed random state (independent of the seed)
        gen_ds = VOCDet(root, ann, gids, True, cfg["aug"]["flip"], gen_dir=gdir)
    train_ds = torch.utils.data.ConcatDataset([real_ds, gen_ds]) if gen_ds is not None else real_ds
    val_ds = VOCDet(root, ann, sp["val"], False)
    test_ds = VOCDet(root, ann, sp["test"], False)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, tcfg["batch_size"], shuffle=True, drop_last=True, generator=g, collate_fn=collate,
                        num_workers=tcfg["num_workers"], pin_memory=True, persistent_workers=True)
    model = build_detector(cfg["model"]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=tcfg["lr"], momentum=tcfg["momentum"], weight_decay=tcfg["weight_decay"])
    steps, warm = tcfg["steps"], tcfg["warmup"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(steps - warm, 1))))
    amp, history, t0 = tcfg["amp"], [], time.time()
    model.train()
    acc, n = 0.0, 0
    step = 0
    while step < steps:
        for xs, ts in loader:
            xs = [x.to(device, non_blocking=True) for x in xs]
            ts = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in ts]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = sum(model(xs, ts).values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); sched.step()
            step += 1
            acc += loss.item(); n += 1
            if step % tcfg["record_every"] == 0 or step == steps:
                history.append({"step": step, "epoch": step * tcfg["batch_size"] / len(train_ds), "train_loss": acc / n})
                log(f"  step{step:6d} loss={acc / n:.3f} ({time.time() - t0:.0f}s)")
                acc, n = 0.0, 0
            if step >= steps:
                break
    train_sec = time.time() - t0
    if tcfg.get("save_model"):  # save before evaluation so a crash there does not require retraining
        Path(tcfg["save_model"]).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), tcfg["save_model"])
    val = evaluate_map(model, val_ds, device, amp)
    test = evaluate_map(model, test_ds, device, amp, max_images=tcfg.get("eval_max_test"))
    fl = fit_losses(model, VOCDet(root, ann, sp["train"], False), device, amp)
    extra = {}
    if gen_ds is not None:  # loss on the generated images (G = fit_loss_real - fit_loss_gen)
        fg = fit_losses(model, VOCDet(root, ann, gen_ds.ids, False, gen_dir=gen_ds.gen_dir), device, amp)
        extra = {"fit_loss_gen": float(fg.sum(1).mean()), "fit_loss_gen_components": dict(zip(LOSS_KEYS, fg.mean(0).tolist())),
                 "n_gen": len(gen_ds)}
    return {
        **extra,
        "seed": seed, "test_map": test["map"], "test_ap50": test["ap50"], "val_map": val["map"], "val_ap50": val["ap50"],
        "fit_loss_real": float(fl.sum(1).mean()), "fit_loss_real_components": dict(zip(LOSS_KEYS, fl.mean(0).tolist())),
        "n_train": len(train_ds), "steps": steps, "wall_sec": time.time() - t0, "train_sec": train_sec,
        "git_commit": git_commit(), "torch": torch.__version__, "config": cfg, "history": history,
    }
