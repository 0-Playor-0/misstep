"""Measure the handwriting reader on MathWriting's human-written test inks.

1. Line level: each test ink (one handwritten expression) -> LaTeX. We report
   exact match and "same maths" (the prediction and the label, converted to
   Misstep's syntax, are equal expressions or have the same solution set).
2. Page level: pages made by stacking 2-4 test inks with gaps, run through the
   full photo path (line splitting + reading), to check the line splitter.

The inks are digital pen/touch strokes rendered to images, not camera photos
of paper, so real photos will do worse. Run from the repository root:
    python hw/eval_handwriting.py /path/to/test.npz
"""
import json, random, re, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from misstep.handwriting import recognise_arrays, latex_to_text, read_working  # noqa: E402
from misstep.diagnose import diagnose_step  # noqa: E402


import signal


class _Slow(Exception):
    pass


def _alarm(*_):
    raise _Slow()


signal.signal(signal.SIGALRM, _alarm)


def same_maths(a: str, b: str) -> bool:
    """Equal expressions / same solution set. Gives up (counts as not equal) after 3 s."""
    try:
        signal.alarm(3)
        ok = diagnose_step(a, b).step_ok and diagnose_step(b, a).step_ok
        signal.alarm(0)
        return ok
    except Exception:
        signal.alarm(0)
        return False


def main(npz):
    z = np.load(npz)
    n = len(z["keys"])
    imgs = [z[f"img_{i}"] for i in range(n)]
    labels = list(z["labels"])
    preds = []
    order = sorted(range(n), key=lambda i: imgs[i].shape[1])
    tmp = {}
    for s in range(0, n, 64):
        idx = order[s:s + 64]
        for i, p in zip(idx, recognise_arrays([imgs[i] for i in idx])):
            tmp[i] = p
    preds = [tmp[i] for i in range(n)]
    norm = lambda s: re.sub(r"\s+", "", s)
    exact = [norm(p) == norm(l) for p, l in zip(preds, labels)]
    same = [e or same_maths(latex_to_text(l), latex_to_text(p)) for e, p, l in zip(exact, preds, labels)]

    # pages: stack 2-4 rendered test lines (white ink on black, as stored) as dark ink on white paper
    rnd = random.Random(0)
    pages, page_ok, line_count_ok = 150, 0, 0
    for _ in range(pages):
        k = rnd.randint(2, 4)
        idx = rnd.sample(range(n), k)
        W = max(imgs[i].shape[1] for i in idx) + 40
        Hh = sum(64 + 30 for _ in idx) + 30
        page = np.full((Hh, W), 255, np.uint8)
        y = 30
        for i in idx:
            a = imgs[i]
            page[y:y + 64, 20:20 + a.shape[1]] = 255 - a
            y += 94
        got = read_working(Image.fromarray(page))
        if len(got) == k:
            line_count_ok += 1
            if all(same_maths(latex_to_text(labels[i]), g["text"]) or norm(g["latex"]) == norm(labels[i]) for i, g in zip(idx, got)):
                page_ok += 1
    res = {
        "test_inks": n,
        "line_exact_pct": round(100 * sum(exact) / n, 1),
        "line_same_maths_pct": round(100 * sum(same) / n, 1),
        "pages": pages,
        "pages_lines_split_correctly_pct": round(100 * line_count_ok / pages, 1),
        "pages_every_line_read_correctly_pct": round(100 * page_ok / pages, 1),
        "examples": [{"label": l, "pred": p, "ok": e} for l, p, e in list(zip(labels, preds, same))[:25]],
    }
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
    return res


if __name__ == "__main__":
    out = main(sys.argv[1])
    Path(sys.argv[2] if len(sys.argv) > 2 else "hw/results_handwriting.json").write_text(json.dumps(out, indent=1))
