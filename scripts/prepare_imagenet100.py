"""Download ImageNet-100 (the 100 CMC classes) from Hugging Face (clane9/imagenet-100) and convert it to a 256x256 uint8 npz.

  x_train, y_train: 100 images/class from the official train set (10,000 images); the 50 training / 50 validation split is given in splits/
  x_test,  y_test : the whole official validation set (50 images/class, 5,000 images)
src/augpred/imagenet100_classes.json: class names in label order (first synonym) and wnids
The raw parquet files go to <root>/raw (<root> = data/imagenet100).
Terms: ImageNet Terms of Access (non-commercial research and education only). Images, including generated ones, are not redistributed.
Example: python scripts/prepare_imagenet100.py
"""
import argparse
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

BASE = "https://huggingface.co/datasets/clane9/imagenet-100/resolve/main"
FILES = [f"data/train-{i:05d}-of-00017.parquet" for i in range(17)] + ["data/validation-00000-of-00001.parquet"]
CLASSES_OUT = Path(__file__).resolve().parents[1] / "src/augpred/imagenet100_classes.json"
SIZE, PER_CLASS, SEED = 256, 100, 0


def fetch(rel, raw):
    path = raw / Path(rel).name
    if not path.exists():
        print(f"download {rel}", flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{BASE}/{rel}", tmp)
        tmp.rename(path)
    return path


def load_image(b):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size
    s = SIZE / min(w, h)
    im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - SIZE) // 2, (h - SIZE) // 2
    return np.asarray(im.crop((l, t, l + SIZE, t + SIZE)))


def build(paths, rng, per_class=None):
    labels = np.concatenate([pq.read_table(p, columns=["label"])["label"].to_numpy() for p in paths])
    offsets = np.cumsum([0] + [pq.ParquetFile(p).metadata.num_rows for p in paths])
    if per_class is None:
        pick = np.arange(len(labels))
    else:
        pick = np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:per_class] for c in range(labels.max() + 1)]))
    xs, ys = [], []
    for k, p in enumerate(paths):
        rows = pick[(pick >= offsets[k]) & (pick < offsets[k + 1])] - offsets[k]
        if len(rows) == 0:
            continue
        t = pq.read_table(p).take(rows)
        xs += [load_image(im["bytes"]) for im in t["image"].to_pylist()]
        ys.append(t["label"].to_numpy())
        print(f"{p.name}: {len(rows)} images", flush=True)
    return np.stack(xs), np.concatenate(ys).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/imagenet100")
    args = ap.parse_args()
    raw = Path(args.root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    paths = [fetch(f, raw) for f in FILES]
    for p in paths:
        print(f"{p.name} sha256={hashlib.sha256(p.read_bytes()).hexdigest()[:16]}")
    # class names: match the source's classes.py (wnid -> synonyms) with the parquet label names (wnid)
    src = urllib.request.urlopen(f"{BASE}/scripts/classes.py").read().decode()
    syn = dict(re.findall(r'"(n\d{8})":\s*"([^"]*)"', src))
    meta = json.loads(pq.read_schema(paths[0]).metadata[b"huggingface"])
    full = meta["info"]["features"]["label"]["names"]  # parquet label names are strings with synonyms
    inv = {v: k for k, v in syn.items()}
    assert len(full) == 100 and all(f in inv for f in full), full[:3]
    wnids = [inv[f] for f in full]
    names = [f.split(",")[0].strip() for f in full]
    assert len(set(names)) == 100, "duplicate class names"
    CLASSES_OUT.write_text(json.dumps({"names": names, "wnids": wnids}, indent=0))
    rng = np.random.default_rng(SEED)
    x_tr, y_tr = build([p for p in paths if p.name.startswith("train")], rng, PER_CLASS)
    x_te, y_te = build([p for p in paths if p.name.startswith("validation")], rng)
    print("train", x_tr.shape, np.bincount(y_tr).min(), np.bincount(y_tr).max(),
          "test", x_te.shape, np.bincount(y_te).min(), np.bincount(y_te).max())
    np.savez(Path(args.root) / "imagenet100.npz", x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    print(f"saved {Path(args.root) / 'imagenet100.npz'}")


if __name__ == "__main__":
    main()
