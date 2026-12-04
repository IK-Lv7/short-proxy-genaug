"""Generation for object detection (VOC). Only inpainting that keeps box labels valid is used (img2img moves objects, so it is not used).

- bg   : regenerate outside all boxes (including difficult ones, enlarged by margin). The inside of the boxes is pasted back from the source, so the box labels stay valid
- obj  : regenerate inside the boxes. With the correct class in the prompt this is augmentation; with wrong_prompt: true another class is used (label-noise control)
- resize_roundtrip: no generation, only resizing (control)
Images are downscaled so the long side is res (rounded to a multiple of 8), generated, resized back and saved as PNG (<out_root>/<name>/<image id>.png).
The boxes are those of the original annotations.json (the loader matches the images of <name> with the original annotations).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .generate import Inpaint


def box_mask(objs, w, h, mode, margin):
    """(h,w) bool mask; True marks the region to regenerate."""
    inside = np.zeros((h, w), bool)
    for o in objs:
        x1, y1, x2, y2 = o["box"]
        m = margin * max(x2 - x1, y2 - y1) if mode == "bg" else 0
        inside[max(int(y1 - 1 - m), 0):min(int(np.ceil(y2 + m)), h), max(int(x1 - 1 - m), 0):min(int(np.ceil(x2 + m)), w)] = True
    return inside if mode == "obj" else ~inside


def fit_size(w, h, res):
    s = res / max(w, h)
    return max(8, round(w * s / 8) * 8), max(8, round(h * s / 8) * 8)


def generate_det_variant(name, cfg, ann, ids, class_names, limit=None, device="cuda", log=print):
    out_dir = Path(cfg["out_root"]) / name
    if (out_dir / "meta.json").exists() and limit is None:
        log(f"[cache] {name}")
        return out_dir
    root = Path(cfg["source"]["root"])
    if limit:
        ids = ids[:limit]
        out_dir = out_dir.parent / f"_test_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    method = cfg["method"]
    pipe = Inpaint(cfg, device).pipe if method == "inpaint" else None
    rng = np.random.default_rng(cfg["seed"] + 777)
    t0, frac_regen, n_black = time.time(), [], 0
    for k, i in enumerate(ids):
        a = ann[i]
        im = Image.open(root / a["file"]).convert("RGB")
        w, h = im.size
        if method == "resize_roundtrip":
            tw, th = fit_size(w, h, cfg["resolution"])
            out = im.resize((tw, th), Image.BICUBIC).resize((w, h), Image.BICUBIC)
            frac_regen.append(0.0)
        else:
            mode = cfg["mask_mode"]
            regen = box_mask(a["objects"], w, h, mode, cfg.get("margin", 0.05))
            frac_regen.append(float(regen.mean()))
            cls = [o["label"] for o in a["objects"]]
            if cfg.get("wrong_prompt"):  # give each object the name of a different class
                cls = [(c - 1 + int(rng.integers(1, 20))) % 20 + 1 for c in cls]
            names = sorted({class_names[c - 1] for c in cls})
            prompt = cfg["prompt"].format(cls=" and ".join(names))
            tw, th = fit_size(w, h, cfg["resolution"])
            x = im.resize((tw, th), Image.BICUBIC)
            m = Image.fromarray((regen * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
            g = torch.Generator("cuda").manual_seed(cfg["seed"] * 10_000_000 + int(i))
            res = pipe(prompt=prompt, negative_prompt=cfg.get("negative_prompt", ""), image=x, mask_image=m,
                       strength=cfg.get("strength", 1.0), guidance_scale=cfg["guidance_scale"],
                       num_inference_steps=cfg["num_inference_steps"], generator=g, height=th, width=tw).images[0]
            gen = np.asarray(res.resize((w, h), Image.BICUBIC)).astype(np.float32)
            orig = np.asarray(im).astype(np.float32)
            # paste the source back into the region that is not regenerated (inside the boxes for bg)
            out = Image.fromarray(np.where(regen[..., None], gen, orig).round().astype(np.uint8))
        arr = np.asarray(out)
        n_black += int(arr.max() < 10)
        out.save(out_dir / f"{i}.png")
        if k % 20 == 0:
            el = time.time() - t0
            log(f"  {name}: {k + 1}/{len(ids)} ({el:.0f}s, eta {el / (k + 1) * (len(ids) - k - 1):.0f}s)")
    meta = {"name": name, "config": cfg, "n": len(ids), "ids": list(ids), "gen_sec": time.time() - t0,
            "n_black": n_black, "mean_regen_frac": float(np.mean(frac_regen))}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[saved] {out_dir} n={len(ids)} ({meta['gen_sec']:.0f}s, black={n_black}, regen={meta['mean_regen_frac']:.2f})")
    return out_dir
