"""Evaluate Misstep's diagnosis on MalruleLib student answers.

MalruleLib (Chen, Liu & Sonkar, ACL 2026; github.com/sonkar-lab/malrulelib,
non-commercial licence) ships a CSV of problems, each with the answer a
student holding a given misconception would give. We give Misstep only the
problem and that wrong answer, and ask it to name the misconception. We also
give it the correct answer, to measure false alarms.

We only read the CSV; we never run MalruleLib code, and no MalruleLib code or
data is copied into this repository.

Split: rows whose problem_hash % 10 < 3 form the dev split (used while
writing the rules); the rest form the test split (reported).

Usage:
    git clone https://github.com/sonkar-lab/malrulelib /tmp/malrulelib
    python eval/run_malrulelib.py --csv /tmp/malrulelib/data/raw_data.csv --split test --out eval/results_test.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import signal
import sys
import time
from pathlib import Path

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from misstep.diagnose import diagnose_step  # noqa: E402
from misstep.malrules import BY_ID  # noqa: E402

csv.field_size_limit(10**9)

LABEL_TO_RULES = collections.defaultdict(set)
for r in BY_ID.values():
    for m in r.maps_to:
        LABEL_TO_RULES[m].add(r.id)
LABEL_TO_RULES["algebra.variable_letter_has_value"].add("letter_has_value")
LABEL_TO_RULES["radicals.square_root_equals_plus_minus"].add("root_has_two_values")
for _lab in ("factoring.incomplete_factoring", "factoring.negative_one_factor_forgotten", "factoring.forget_gcf_first"):
    LABEL_TO_RULES[_lab].add("incomplete_factoring")
LABEL_TO_RULES["factoring.sign_errors_in_factoring"].add("factoring_sign_error")

_PREFIX = re.compile(r"^(evaluate|calculate|simplify using exponent rules|simplify|compute|expand|"
                     r"factor completely|factor|multiply|divide|add|subtract|find the result|"
                     r"solve for [a-z]|solve|what is|find)\s*:?\s*", re.I)


def extract(problem: str):
    """problem text -> (expression or equation text, substitutions, is_solve) or None."""
    p = re.split(r"\s+Hint:", problem.strip())[0]
    p = re.sub(r"\s*\((express|note|round)[^)]*\)", "", p, flags=re.I)
    for pat, fmt in [(r"^Add (.+) and (.+?)\.?$", "{0} + {1}"),
                     (r"^Subtract (.+) from (.+?)\.?$", "{1} - {0}"),
                     (r"^Multiply (.+) by (.+?)\.?$", "{0} × {1}"),
                     (r"^Divide (.+) by (.+?)\.?$", "{0} ÷ {1}")]:
        m = re.match(pat, p, re.I)
        if m:
            return fmt.format(*m.groups()), None, False
    factor = bool(re.match(r"^factor", p, re.I))
    solve = bool(re.match(r"^solve", p, re.I))
    p = _PREFIX.sub("", p)
    p = re.sub(r"\s*=\s*\?\s*$", "", p).rstrip("?. ")
    subs = None
    m = re.match(r"^(.+?) when ([a-z]) = (-?[\d.]+)$", p)
    if m:
        p, subs = m.group(1), {m.group(2): sp.Rational(m.group(3))}
    if re.search(r"[A-Za-z]{3,}", p.replace("sqrt", "")):
        return None  # word problems and comparisons are out of scope
    return p, subs, ("factor" if factor else solve)


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def answer_line(ans: str, solve: bool, var: str | None):
    a = re.sub(r"^(answer|result)\s*:\s*", "", ans.strip(), flags=re.I)
    a = re.sub(r"\s*(meters|units|degrees|°[CF]?|\$)\s*$", "", a).lstrip("$")
    if solve and not re.search(r"[=<>]", a) and not re.search(r"no (real )?solution", a, re.I):
        return f"{var or 'x'} = {a}"
    return a


def in_split(row, split):
    if split == "all":
        return True
    dev = int(row["problem_hash"], 16) % 10 < 3
    return dev if split == "dev" else not dev


def run(csv_path, out, split, limit=None):
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if in_split(r, split)]
    signal.signal(signal.SIGALRM, _alarm)
    s = collections.Counter()
    per_label = collections.defaultdict(collections.Counter)
    misses = []
    t0 = time.time()
    for i, x in enumerate(rows):
        if limit and i >= limit:
            break
        if x["answers_differ"] != "True":
            continue
        label = x["malrule_id"]
        s["rows"] += 1
        s["rows_misconception_in_library"] += label in LABEL_TO_RULES
        pl = per_label[label]
        pl["rows"] += 1
        ext = extract(x["problem_text"])
        if ext is None:
            s["out_of_scope_text"] += 1
            pl["out_of_scope_text"] += 1
            continue
        expr, subs, solve = ext
        m = re.match(r"^Solve for ([a-z])", x["problem_text"])
        var = m.group(1) if m else None
        try:
            signal.alarm(10)
            fin = solve == "factor"
            slv = solve is True
            bad = diagnose_step(expr, answer_line(x["malrule_answer"], slv, var), subs, final_factor=fin)
            ok = diagnose_step(expr, answer_line(x["correct_answer"], slv, var), subs, final_factor=fin)
            signal.alarm(0)
        except _Timeout:
            s["timeout"] += 1
            pl["failed"] += 1
            continue
        except Exception:
            signal.alarm(0)
            s["parse_failed"] += 1
            pl["failed"] += 1
            continue
        s["parsed"] += 1
        pl["parsed"] += 1
        pl["top1"] += 0
        s["correct_answer_accepted"] += ok.step_ok
        s["wrong_answer_flagged"] += not bad.step_ok
        ids = [mm.rule_id for mm in bad.matches]
        good = LABEL_TO_RULES.get(label, set())
        top1 = bool(ids) and ids[0] in good
        anyhit = bool(set(ids) & good)
        s["diagnosed"] += bool(ids)
        s["top1"] += top1
        s["any"] += anyhit
        pl["top1"] += top1
        pl["abstain"] += not ids
        if ids and not top1 and len(misses) < 60:
            misses.append({"label": label, "problem": x["problem_text"], "student": x["malrule_answer"], "got": ids[:3]})
    p = max(1, s["parsed"])
    summary = {
        "split": split,
        "rows_with_a_wrong_answer": s["rows"],
        "parsed": s["parsed"],
        "wrong_answer_flagged_pct": round(100 * s["wrong_answer_flagged"] / p, 1),
        "correct_answer_accepted_pct": round(100 * s["correct_answer_accepted"] / p, 1),
        "diagnosis_top1_pct_of_parsed": round(100 * s["top1"] / p, 1),
        "diagnosis_any_pct_of_parsed": round(100 * s["any"] / p, 1),
        "answered_pct_of_parsed": round(100 * s["diagnosed"] / p, 1),
        "top1_precision_when_answered_pct": round(100 * s["top1"] / max(1, s["diagnosed"]), 1),
        "top1_pct_of_all_rows": round(100 * s["top1"] / max(1, s["rows"]), 1),
    }
    lib = [v for k, v in per_label.items() if k in LABEL_TO_RULES]
    lib_parsed = sum(v["parsed"] for v in lib)
    lib_top1 = sum(v["top1"] for v in lib)
    summary["in_library_parsed"] = lib_parsed
    summary["in_library_top1"] = lib_top1
    summary["in_library_top1_pct"] = round(100 * lib_top1 / max(1, lib_parsed), 1)
    res = {"csv": Path(csv_path).name, "seconds": round(time.time() - t0, 1), "summary": summary,
           "counts": dict(s), "per_label": {k: dict(v) for k, v in sorted(per_label.items())},
           "misdiagnosis_examples": misses}
    Path(out).write_text(json.dumps(res, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(a.csv, a.out, a.split, a.limit)
