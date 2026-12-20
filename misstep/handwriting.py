"""Experimental: read handwritten working from an image.

A small CNN + Transformer model (see `hw/train.py`) trained on the school-algebra
part of Google's MathWriting dataset (CC BY-NC-SA 4.0) turns each handwritten
line into LaTeX, which is converted to Misstep's input syntax. Needs PyTorch and
the model file; everything else in Misstep works without them.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).resolve().parents[1] / "hw_model"
TOK = re.compile(r"\\[a-zA-Z]+|\S")
_model = None


# ------------------------------------------------------------------ LaTeX -> Misstep text

def latex_to_text(s: str) -> str:
    toks = TOK.findall(s)
    pos = 0

    def group():
        nonlocal pos
        if pos < len(toks) and toks[pos] == "{":
            pos += 1
            out = seq(stop="}")
            pos += 1
            return out
        if pos < len(toks):
            t = toks[pos]; pos += 1
            return conv(t)
        return ""

    def conv(t):
        if t == "\\frac":
            a = group(); b = group()
            return f"({a})/({b})"
        if t == "\\sqrt":
            return f"√({group()})"
        if t == "^":
            g = group()
            return f"^({g})" if len(g) > 1 else f"^{g}"
        return {"\\cdot": "×", "\\times": "×", "\\div": "÷", "\\pm": "±", "\\le": "<=", "\\leq": "<=",
                "\\ge": ">=", "\\geq": ">=", "{": "(", "}": ")"}.get(t, t)

    def seq(stop=None):
        nonlocal pos
        out = []
        while pos < len(toks) and toks[pos] != stop:
            t = toks[pos]; pos += 1
            out.append(conv(t))
        return "".join(out)

    return seq()


# ------------------------------------------------------------------ image -> lines

def _ink_mask(img: Image.Image) -> np.ndarray:
    g = np.asarray(ImageOps.grayscale(img), dtype=np.float32)
    # Otsu threshold
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    total, sum_all = g.size, np.dot(np.arange(256), hist)
    best, thr, w0, s0 = -1, 128, 0, 0.0
    for t in range(256):
        w0 += hist[t]
        if w0 == 0 or w0 == total:
            continue
        s0 += t * hist[t]
        m0, m1 = s0 / w0, (sum_all - s0) / (total - w0)
        var = w0 * (total - w0) * (m0 - m1) ** 2
        if var > best:
            best, thr = var, t
    ink = g <= thr
    if ink.mean() > 0.5:      # light ink on dark background
        ink = ~ink
    return ink


def split_lines(img: Image.Image, min_gap_frac=0.012):
    ink = _ink_mask(img)
    rows = ink.sum(1) > max(1, ink.shape[1] * 0.002)
    lines, start, gap = [], None, 0
    min_gap = max(3, int(ink.shape[0] * min_gap_frac))
    for y, r in enumerate(list(rows) + [False] * (min_gap + 1)):
        if r:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                end = y - gap + 1
                if end - start > 4:
                    lines.append((start, end))
                start, gap = None, 0
    out = []
    for y0, y1 in lines:
        band = ink[y0:y1]
        cols = np.where(band.any(0))[0]
        if len(cols):
            out.append(band[:, cols[0]:cols[-1] + 1])
    return out


def to_model_input(mask: np.ndarray, height=64, pad=6, maxw=640) -> np.ndarray:
    h, w = mask.shape
    s = (height - 2 * pad) / max(1, h)
    nw = max(16, min(maxw, int(w * s) + 2 * pad))
    im = Image.fromarray((mask * 255).astype(np.uint8)).resize((max(1, nw - 2 * pad), height - 2 * pad), Image.BILINEAR)
    canvas = Image.new("L", (nw, height), 0)
    canvas.paste(im, (pad, pad))
    a = np.asarray(canvas, dtype=np.float32)
    # thin thick strokes towards the 2-3 px the model saw in training
    return np.clip(a, 0, 255)


# ------------------------------------------------------------------ model

def _load():
    global _model
    if _model is None:
        import torch
        import sys
        sys.path.insert(0, str(MODEL_DIR))
        from model_def import Model  # noqa: E402
        itos = json.load(open(MODEL_DIR / "vocab.json"))
        m = Model(len(itos))
        m.load_state_dict(torch.load(MODEL_DIR / "model_best.pt", map_location="cpu"))
        m.eval()
        _model = (m, itos)
    return _model


def recognise_arrays(arrays):
    import torch
    m, itos = _load()
    W = int(math.ceil(max(a.shape[1] for a in arrays) / 8) * 8)
    x = torch.zeros(len(arrays), 1, 64, W)
    mk = torch.zeros(len(arrays), 64, W)
    for i, a in enumerate(arrays):
        x[i, 0, :, :a.shape[1]] = torch.from_numpy(np.asarray(a, dtype=np.float32)) / 255.0
        mk[i, :, :a.shape[1]] = 1
    out = []
    for ids in m.greedy(x, mk):
        toks = []
        for i in ids:
            if i == 2:
                break
            if i > 2:
                toks.append(itos[i])
        out.append(" ".join(toks))   # keep \\times and x apart
    return out


def read_working(img: Image.Image) -> list[dict]:
    """Image of handwritten working -> [{'latex': ..., 'text': ...}, ...], one per line."""
    lines = split_lines(img)
    if not lines:
        return []
    latex = recognise_arrays([to_model_input(l) for l in lines])
    return [{"latex": l, "text": latex_to_text(l)} for l in latex]
