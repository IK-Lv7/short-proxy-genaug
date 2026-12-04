"""Download Pascal VOC2007 (trainval + test) from the official source and build a small detection dataset.

- The raw tar files go to <root>/raw and the extracted data to <root>/VOCdevkit/VOC2007 (<root> = data/voc2007)
- <root>/annotations.json: per image {file, w, h, objects:[{label(1..20), box[x1,y1,x2,y2], difficult}]}
- splits/voc2007_det_s{seed}.json: training and validation image ids chosen from trainval; test is the whole official VOC2007 test set (4952 images)
  Selection: shuffle trainval and greedily add images containing a class that has fewer than <per_class> images yet (training first, then validation; no overlap).
  "N images per class" is ambiguous for images with several classes, so it is defined as: choose until every class appears in at least N images.
- difficult boxes are removed from the training targets and ignored in evaluation (standard VOC practice)
The images come from Flickr. Use is subject to the VOC terms and limited to research; images, including generated ones, are not redistributed.
Example: python scripts/prepare_voc2007.py --per-class 50
"""
import argparse
import json
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

BASE = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007"
TARS = ["VOCtrainval_06-Nov-2007.tar", "VOCtest_06-Nov-2007.tar"]
CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
SPLIT_DIR = Path(__file__).resolve().parents[1] / "splits"
CLASSES_OUT = Path(__file__).resolve().parents[1] / "src/augpred/voc_classes.json"


def fetch(name, raw):
    path = raw / name
    if not path.exists():
        print(f"download {name}", flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{BASE}/{name}", tmp)
        tmp.rename(path)
    return path


def parse(root, ids):
    out = {}
    for i in ids:
        t = ET.parse(root / "Annotations" / f"{i}.xml").getroot()
        sz = t.find("size")
        objs = []
        for o in t.findall("object"):
            bb = o.find("bndbox")
            box = [float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            objs.append({"label": CLASSES.index(o.find("name").text) + 1, "box": box, "difficult": int(o.find("difficult").text)})
        out[i] = {"file": f"VOCdevkit/VOC2007/JPEGImages/{i}.jpg", "w": int(sz.find("width").text), "h": int(sz.find("height").text), "objects": objs}
    return out


def pick(order, ann, per_class, taken):
    count = np.zeros(21, int)
    chosen = []
    for i in order:
        if i in taken:
            continue
        labs = {o["label"] for o in ann[i]["objects"] if not o["difficult"]}
        if any(count[l] < per_class for l in labs):
            chosen.append(i)
            for l in labs:
                count[l] += 1
        if count[1:].min() >= per_class:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/voc2007")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for t in TARS:
        p = fetch(t, raw)
        if not (root / f".done_{t}").exists():
            with tarfile.open(p) as tf:
                tf.extractall(root, filter="data")
            (root / f".done_{t}").touch()
    voc = root / "VOCdevkit" / "VOC2007"
    # paths are relative to VOCdevkit/VOC2007 so that JPEGImages can be found from annotations.json
    tv = [l.strip() for l in (voc / "ImageSets/Main/trainval.txt").read_text().split()]
    te = [l.strip() for l in (voc / "ImageSets/Main/test.txt").read_text().split()]
    ann = parse(voc, tv + te)
    (root / "annotations.json").write_text(json.dumps(ann))
    CLASSES_OUT.write_text(json.dumps({"names": CLASSES}, indent=0))
    rng = np.random.default_rng(args.seed)
    order = [tv[k] for k in rng.permutation(len(tv))]
    train = pick(order, ann, args.per_class, set())
    val = pick(order, ann, args.per_class, set(train))
    split = {"train": sorted(train), "val": sorted(val), "test": sorted(te), "per_class": args.per_class, "seed": args.seed}
    SPLIT_DIR.mkdir(exist_ok=True)
    out = SPLIT_DIR / f"voc2007_det_n{args.per_class}_s{args.seed}.json"
    out.write_text(json.dumps(split))
    for k in ("train", "val", "test"):
        ids = split[k]
        nb = np.zeros(21, int); ni = np.zeros(21, int)
        for i in ids:
            labs = [o["label"] for o in ann[i]["objects"] if not o["difficult"]]
            for l in labs:
                nb[l] += 1
            for l in set(labs):
                ni[l] += 1
        print(f"{k}: {len(ids)} images, {nb[1:].sum()} boxes (non-difficult); images/class min {ni[1:].min()} max {ni[1:].max()}; boxes/class min {nb[1:].min()} max {nb[1:].max()}")
    print("saved", out)


if __name__ == "__main__":
    main()
