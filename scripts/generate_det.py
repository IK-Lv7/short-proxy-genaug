"""Generate images for object detection (VOC) into data/generated_det/<name>/ (cached; --limit 64 for a quick check, written to _test_<name>).

Example: python scripts/generate_det.py configs/gen/voc.yaml [--only <variant>] [--limit 64]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from augpred.config import deep_update, load_yaml  # noqa: E402
from augpred.det_generate import generate_det_variant  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--only", nargs="*")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    g = load_yaml(a.config)
    c = g["common"]
    root = Path(c["source"]["root"])
    ann = json.loads((root / "annotations.json").read_text())
    ids = json.loads(Path(c["source"]["split"]).read_text())["train"]
    names = json.loads((Path(__file__).resolve().parents[1] / "src/augpred/voc_classes.json").read_text())["names"]
    for name, v in g["variants"].items():
        if a.only and name not in a.only:
            continue
        generate_det_variant(name, deep_update(c, v), ann, ids, names, limit=a.limit, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
