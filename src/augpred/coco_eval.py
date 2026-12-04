"""Compute pycocotools mAP@[.5:.95] and AP50 (called from det.py in a separate process). Prints JSON on the last line of stdout."""
import json
import sys


def main(path):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    d = json.load(open(path))
    c = COCO()
    c.dataset = d["gt"]
    c.createIndex()
    ev = COCOeval(c, c.loadRes(d["dets"]), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    print(json.dumps({"map": float(ev.stats[0]), "ap50": float(ev.stats[1])}))


if __name__ == "__main__":
    main(sys.argv[1])
