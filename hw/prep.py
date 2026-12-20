"""Render MathWriting inks (school-algebra subset) to 64-px-high grayscale arrays."""
import json, os, re, sys
import numpy as np
from multiprocessing import Pool
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

ROOT = "/home/user/data/mathwriting-2024"
NS = "{http://www.w3.org/2003/InkML}"
H, MAXW = 64, 640


def traces(path):
    root = ET.parse(path).getroot()
    out = []
    for t in root.findall(NS + "trace"):
        pts = [tuple(map(float, p.split()[:2])) for p in t.text.strip().split(",") if p.strip()]
        if pts:
            out.append(pts)
    return out


def render(trs, height=H, pad=6, width_px=2):
    xs = [x for t in trs for x, _ in t]; ys = [y for t in trs for _, y in t]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    s = (height - 2 * pad) / max(1e-6, (y1 - y0))
    w = int((x1 - x0) * s + 2 * pad) + 1
    if w > MAXW:                       # very wide: shrink to fit, centred vertically
        s = (MAXW - 2 * pad) / max(1e-6, (x1 - x0)); w = MAXW
    img = Image.new("L", (max(w, 16), height), 0); d = ImageDraw.Draw(img)
    yoff = (height - (y1 - y0) * s) / 2
    for t in trs:
        p = [((x - x0) * s + pad, (y - y0) * s + yoff) for x, y in t]
        if len(p) == 1:
            p = p * 2
        d.line(p, fill=255, width=width_px, joint="curve")
    return np.asarray(img, dtype=np.uint8)


def job(args):
    split, key = args
    try:
        return key, render(traces(os.path.join(ROOT, split, key + ".inkml")))
    except Exception:
        return key, None


if __name__ == "__main__":
    labels = json.load(open("/home/user/hw/kept_labels.json"))
    for split in ["test", "valid", "train", "synthetic"]:
        keys = list(labels[split])
        with Pool(4) as p:
            res = p.map(job, [(split, k) for k in keys], chunksize=200)
        res = [(k, a) for k, a in res if a is not None]
        np.savez(f"/home/user/hw/{split}.npz", keys=np.array([k for k, _ in res]),
                 labels=np.array([labels[split][k] for k, _ in res]),
                 **{"img_%d" % i: a for i, (_, a) in enumerate(res)})
        print(split, len(res), flush=True)
