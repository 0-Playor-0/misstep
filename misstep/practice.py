"""Make a fresh practice problem that exercises the same misconception."""
from __future__ import annotations

import random
import re
import zlib

import sympy as sp

from .expr import parse_line, to_sympy, Relation


def pretty(v) -> str:
    return str(sp.expand(v)).replace("**", "^").replace("*", "")


def practice_like(problem: str, seed: int = 0) -> dict | None:
    """Swap the whole numbers in the problem for new ones of similar size."""
    rnd = random.Random(seed or zlib.crc32(problem.encode()))

    def swap(m):
        v = int(m.group(0))
        if v in (0, 1):
            return m.group(0)          # keep 0 and 1: they carry the structure (x^0, 1x)
        lo, hi = max(2, v // 2), max(3, v + v // 2 + 1)
        new = rnd.randint(lo, hi)
        if re.search(r"√\s*$", problem[:m.start()]):
            new = rnd.choice([4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144])
        return str(new)

    for _ in range(20):
        text = re.sub(r"(?<![\^\d.])\d+(?![\d.]*\s*/\s*0)", swap, problem)
        if text == problem or re.search(r"(?<!\d)(\d+)/\1(?!\d)", text):
            continue
        dens_old = re.findall(r"/(\d+)", problem)
        dens_new = re.findall(r"/(\d+)", text)
        if len(dens_old) >= 2 and (len(set(dens_old)) == 1) != (len(set(dens_new)) == 1):
            continue
        try:
            obj = parse_line(text)
            if isinstance(obj, Relation):
                from .diagnose import _solution_set
                sol = _solution_set(obj)
                v, sset = sol if sol else (None, None)
                if v is not None and isinstance(sset, sp.FiniteSet) and len(sset) >= 1:
                    ans = " or ".join(f"{v} = {x}" for x in sset)
                elif v is not None and isinstance(sset, sp.Interval):
                    lo, hi = sset.start, sset.end
                    if lo == -sp.oo:
                        ans = f"{v} {'<' if sset.right_open else '<='} {hi}"
                    elif hi == sp.oo:
                        ans = f"{v} {'>' if sset.left_open else '>='} {lo}"
                    else:
                        ans = f"{lo} {'<' if sset.left_open else '<='} {v} {'<' if sset.right_open else '<='} {hi}"
                elif v is not None and sset is not None:
                    ans = None
                else:
                    ans = None
            else:
                ans = pretty(to_sympy(obj))
            return {"problem": text, "answer": ans}
        except Exception:
            continue
    return None
