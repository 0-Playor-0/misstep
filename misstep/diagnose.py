"""Find the first wrong step in a worked solution and name the misconception."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

import sympy as sp

from .expr import (Node, Relation, AnyOf, ParseError, mk, num, parse, parse_line, to_sympy,
                   to_text, walk, replace_at, STANDARD)
from .malrules import RULES, RELATION_RULES, BY_ID, Malrule

NO_REAL = "NO_REAL"
_NO_REAL_WORDS = re.compile(r"no (real )?solution|undefined|not real|no real|∅|empty set", re.I)


# ------------------------------------------------------------------ values

def _value(n: Node, subs):
    try:
        v = to_sympy(n)
    except ZeroDivisionError:
        return NO_REAL
    if subs:
        v = v.subs({sp.Symbol(k, real=True): val for k, val in subs.items()})
    return v


def _decimals_in(text: str) -> int:
    ds = re.findall(r"\d+\.(\d+)", text or "")
    return min(6, max((len(d) for d in ds), default=0))


def _close(a, b, places: int) -> bool:
    """Numeric / symbolic equality, allowing the rounding the student showed."""
    try:
        if a == NO_REAL or b == NO_REAL:
            return a == b
        if not isinstance(a, sp.Basic) or not isinstance(b, sp.Basic):
            return False          # e.g. an expression compared with an equation
        if (a.free_symbols or b.free_symbols):
            d = sp.simplify(sp.expand(a - b))
            if d == 0:
                return True
            syms = sorted(a.free_symbols | b.free_symbols, key=str)
            import random
            rnd = random.Random(7)
            for _ in range(6):
                pt = {s: sp.Rational(rnd.randint(2, 19), rnd.randint(1, 5)) for s in syms}
                x, y = complex(a.subs(pt).evalf()), complex(b.subs(pt).evalf())
                if abs(x - y) > 1e-8 * max(1, abs(x)):
                    return False
            return True
        x, y = complex(sp.N(a)), complex(sp.N(b))
        tol = 1e-9 if places == 0 else 0.51 * 10 ** (-places) + 1e-12
        return abs(x - y) <= tol * (1 if places else max(1, abs(x)))
    except (TypeError, ValueError, ZeroDivisionError):
        return False


def _realness(v):
    try:
        if v != NO_REAL and not v.free_symbols and sp.im(sp.N(v)) != 0:
            return NO_REAL
    except (TypeError, ValueError):
        pass
    return v

# ------------------------------------------------------------------ relations

_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "="}
_SP_REL = {"=": sp.Eq, "<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}


def _solution_set(r, subs=None):
    """(variable or None, set of real solutions). A relation with no variable is all-or-nothing."""
    if isinstance(r, AnyOf):
        parts = [_solution_set(x, subs) for x in r.rels]
        if any(p is None for p in parts):
            return None
        vs = {p[0] for p in parts if p[0] is not None}
        if len(vs) > 1:
            return None
        return (next(iter(vs)) if vs else None, sp.Union(*[p[1] for p in parts]))
    lhs, rhs = _value(r.lhs, subs), _value(r.rhs, subs)
    if NO_REAL in (lhs, rhs):
        return None
    syms = (lhs - rhs).free_symbols
    if not syms:
        truth = bool(_SP_REL[r.rel](lhs, rhs))
        return (None, sp.S.Reals if truth else sp.S.EmptySet)
    if len(syms) != 1:
        return None
    x = next(iter(syms))
    return (x, sp.solveset(_SP_REL[r.rel](lhs, rhs), x, domain=sp.S.Reals))


def _sets_close(a, b, places):
    if a is None or b is None:
        return False
    (va, a), (vb, b) = a, b
    if va is not None and vb is not None and va != vb:
        return False
    if (va is None) != (vb is None) and not ({a, b} <= {sp.S.Reals, sp.S.EmptySet}):
        return False
    if a == b:
        return True
    tol = 1e-9 if places == 0 else 0.51 * 10 ** (-places) + 1e-12
    try:
        if isinstance(a, sp.FiniteSet) and isinstance(b, sp.FiniteSet) and len(a) == len(b):
            return all(abs(complex(sp.N(p)) - complex(sp.N(q))) <= tol for p, q in zip(sorted(a, key=sp.default_sort_key), sorted(b, key=sp.default_sort_key)))
        if isinstance(a, sp.Interval) and isinstance(b, sp.Interval):
            def end(e):
                return e if e.is_infinite else complex(sp.N(e)).real
            ends = [(end(a.start), end(b.start)), (end(a.end), end(b.end))]
            for p, q in ends:
                if (p in (sp.oo, -sp.oo) or q in (sp.oo, -sp.oo)):
                    if p != q:
                        return False
                elif abs(p - q) > tol:
                    return False
            return a.left_open == b.left_open and a.right_open == b.right_open
    except (TypeError, ValueError):
        return False
    return False


def _terms(n: Node, sign=1):
    if n.op == "add":
        return _terms(n.args[0], sign) + _terms(n.args[1], sign)
    if n.op == "sub":
        return _terms(n.args[0], sign) + _terms(n.args[1], -sign)
    return [(sign, n)]


def _build(terms):
    if not terms:
        return num(0)
    s, n = terms[0]
    out = n if s > 0 else mk("neg", n)
    for s, n in terms[1:]:
        out = mk("add" if s > 0 else "sub", out, n)
    return out


def _has_var(n: Node):
    return any(m.op == "var" for _, m in walk(n))


def _relation_candidates(r: Relation):
    """Yield (rule_id, candidate Relation, where-text)."""
    sides = [("lhs", r.lhs, r.rhs), ("rhs", r.rhs, r.lhs)]
    for name, side, other in sides:
        ts, os = _terms(side), _terms(other)
        for i, (s, t) in enumerate(ts):
            rest = ts[:i] + ts[i + 1:]
            moved = os + [(s, t)]          # keeps its sign: the bug
            new_side, new_other = _build(rest), _build(moved)
            cand = Relation(new_side, r.rel, new_other) if name == "lhs" else Relation(new_other, r.rel, new_side)
            yield "move_term_keep_sign", cand, to_text(t)
            if _has_var(t) and len(ts) > 0:
                dropped = Relation(_build(rest), r.rel, other) if name == "lhs" else Relation(other, r.rel, _build(rest))
                if rest:
                    yield "cancel_across_equals", dropped, to_text(t)
                # removing a variable term from one side only (3x = 2x + 3 -> 3x = 3)
            if t.op == "mul" and t.args[0].op == "num" and t.args[0].value not in (0, 1) and _has_var(t.args[1]):
                c = t.args[0]
                new_ts = ts[:i] + [(s, t.args[1])] + ts[i + 1:]
                cand2_side, cand2_other = _build(new_ts), mk("div", other, c)
                cand2 = Relation(cand2_side, r.rel, cand2_other) if name == "lhs" else Relation(cand2_other, r.rel, cand2_side)
                yield "divide_one_term_only", cand2, to_text(t)
    # moving several terms at once, all keeping their signs (3x + 2 = 2x + 7 -> 5x = 9)
    lt, rt = _terms(r.lhs), _terms(r.rhs)
    var_l = [t for t in lt if _has_var(t[1])] + [t for t in rt if _has_var(t[1])]
    const_r = [t for t in rt if not _has_var(t[1])] + [t for t in lt if not _has_var(t[1])]
    if var_l and const_r and (any(not _has_var(t[1]) for t in lt) or any(_has_var(t[1]) for t in rt)):
        yield "move_term_keep_sign", Relation(_build(var_l), r.rel, _build(const_r)), "every term that changed side"
    if r.rel != "=":
        yield "inequality_not_flipped", Relation(r.lhs, _FLIP[r.rel], r.rhs), f"{_txt(r)}"
    if r.lhs.op == "abs" and r.rel == "=":
        try:
            v = to_sympy(r.rhs)
            if v.is_number and v < 0:
                yield "absolute_value_equals_negative", Relation(r.lhs.args[0], "=", num(-v)), to_text(r.lhs)
        except Exception:
            pass
    # node-level malrules applied inside either side of the relation
    for side_name in ("lhs", "rhs"):
        side = getattr(r, side_name)
        for rule_, path, cand, _mode in _node_candidates(side):
            new = Relation(cand, r.rel, r.rhs) if side_name == "lhs" else Relation(r.lhs, r.rel, cand)
            yield rule_.id, new, to_text(_at(side, path)) if path is not None else to_text(side)


def _txt(r: Relation):
    return f"{to_text(r.lhs)} {r.rel} {to_text(r.rhs)}"

# ------------------------------------------------------------------ expression candidates

def _at(n: Node, path):
    for i in path:
        n = n.args[i]
    return n


def _node_candidates(root: Node):
    """Single application at one place, and 'consistent' application everywhere it fits."""
    for r in RULES:
        if r.kind != "node":
            continue
        hits = []
        for path, sub in walk(root):
            for cand in r.fn(sub):
                hits.append((path, cand))
                yield r, path, replace_at(root, path, cand), "one"
        if len(hits) > 1:
            # apply first rewrite at every matching place (deepest first so paths stay valid)
            new = root
            done = set()
            for path, cand in sorted(hits, key=lambda h: -len(h[0])):
                if path in done:
                    continue
                done.add(path)
                try:
                    new = replace_at(new, path, cand if _at(new, path) == _at(root, path) else r.fn(_at(new, path))[0])
                except (IndexError, ValueError):
                    pass
            yield r, None, new, "all"


def _strip_decimals(text: str) -> str:
    return re.sub(r"(\d+)\.(\d+)", lambda m: m.group(1) + m.group(2), text)

# ------------------------------------------------------------------ public API

@dataclass
class Match:
    rule_id: str
    name: str
    wrong: str
    right: str
    location: str          # the part of the previous line the misconception acted on
    buggy_step: str        # what applying the misconception produces


@dataclass
class Diagnosis:
    step_ok: bool
    matches: list = field(default_factory=list)
    note: str = ""

    def to_dict(self):
        return {"step_ok": self.step_ok, "note": self.note, "matches": [asdict(m) for m in self.matches]}


def _student_value(text: str, subs):
    t = re.sub(r"\s*\((prime|cannot|not factorable)[^)]*\)\s*$", "", text.strip(), flags=re.I)
    if _NO_REAL_WORDS.search(t):
        return NO_REAL, None
    if re.search(r"[=<>≤≥]", t):
        obj = parse_line(t)               # parse_line turns "x = ±3" into "x = 3 or x = -3"
        return obj, False
    pm = "±" in t or "+/-" in t
    t = t.replace("±", "").replace("+/-", "")
    obj = parse_line(t)
    if isinstance(obj, (Relation, AnyOf)):
        return obj, pm
    return _realness(_value(obj, subs)), pm


def diagnose_step(prev: str, cur: str, subs: dict | None = None, final_factor: bool = False) -> Diagnosis:
    """Is `cur` a correct next step after `prev`? If not, which malrules explain it?"""
    places = _decimals_in(cur)
    prev_obj = parse_line(prev)
    cur_val, pm = _student_value(cur, subs)
    matches: list[Match] = []
    seen = set()

    def add(rule_id, location, buggy):
        if rule_id in seen:
            return
        seen.add(rule_id)
        r = BY_ID[rule_id]
        matches.append(Match(r.id, r.name, r.wrong, r.right, location, buggy))

    # ----- relations (equations / inequalities)
    if isinstance(prev_obj, AnyOf):
        prev_obj = prev_obj  # handled by _solution_set
    if isinstance(prev_obj, (Relation, AnyOf)):
        prev_set = _solution_set(prev_obj, subs)
        if isinstance(cur_val, (Relation, AnyOf)):
            cur_set = _solution_set(cur_val, subs)
        elif cur_val == NO_REAL:
            cur_set = (None, sp.S.EmptySet)
        else:
            return Diagnosis(False, [], "The step changed an equation into an expression.")
        if _sets_close(prev_set, cur_set, places):
            return Diagnosis(True)
        for rid, cand, where in (_relation_candidates(prev_obj) if isinstance(prev_obj, Relation) else []):
            try:
                if _sets_close(_solution_set(cand, subs), cur_set, places):
                    add(rid, where, _txt(cand))
            except Exception:
                continue
        # lost a solution, e.g. x^2 = 9 -> x = 3 (only the positive root)
        try:
            (pv, ps), (cv, cs) = prev_set, cur_set
            if (isinstance(ps, sp.FiniteSet) and isinstance(cs, sp.FiniteSet) and 0 < len(cs) < len(ps)
                    and all(any(abs(complex(sp.N(a)) - complex(sp.N(b))) < 1e-6 for b in ps) for a in cs)):
                matches.insert(0, Match("dropped_solution", "Keeping only one solution",
                                        "x² = 9 gives x = 3 only (the negative root is forgotten)",
                                        "x² = 9 has two solutions, x = 3 and x = -3. Check whether a negative value also works.",
                                        _txt(prev_obj) if isinstance(prev_obj, Relation) else "", _txt(cur_val) if isinstance(cur_val, Relation) else str(cur_val)))
                return Diagnosis(False, matches)
        except Exception:
            pass
        # (x + 2)(x + 3) = 0 -> x = 2 or x = 3 : solutions with the signs flipped
        try:
            (pv, ps), (cv, cs) = prev_set, cur_set
            if (isinstance(ps, sp.FiniteSet) and isinstance(cs, sp.FiniteSet) and len(ps) == len(cs) > 0
                    and ps != cs and sp.FiniteSet(*[-v for v in ps]) == cs):
                matches.insert(0, Match("roots_sign_flipped", "Reading the solutions straight from the brackets",
                                        "(x + 2)(x + 3) = 0 gives x = 2 or x = 3",
                                        "Each bracket is zero when x makes it zero: x + 2 = 0 gives x = -2.",
                                        _txt(prev_obj) if isinstance(prev_obj, Relation) else "", _txt(cur_val) if isinstance(cur_val, Relation) else str(cur_val)))
                return Diagnosis(False, matches)
        except Exception:
            pass
        # a variable read as its position in the alphabet (a = 1, b = 2 ...)
        if isinstance(cur_val, Relation) and cur_val.lhs.op == "var":
            v = cur_val.lhs.value.lower()
            try:
                if to_sympy(cur_val.rhs) == ord(v) - 96:
                    matches.append(Match("letter_has_value", "A letter stands for its place in the alphabet",
                                         "a = 1, b = 2, ...", "A letter is an unknown number; solve for it.",
                                         cur_val.lhs.value, _txt(cur_val)))
            except Exception:
                pass
        return _rank(Diagnosis(False, matches))

    # ----- expressions
    prev_val = _realness(_value(prev_obj, subs))
    if pm is False or pm is None:
        if _close(prev_val, cur_val, places):
            note = _incomplete_factoring_note(prev_obj, cur, subs)
            if note and final_factor:
                return Diagnosis(False, [Match("incomplete_factoring", "Stopping before the factoring is complete",
                                               "A factor such as a common number, a -1, or a difference of squares is left unfactored.",
                                               "Factor completely: take out common factors first, then check every bracket again.",
                                               cur, note)])
            return Diagnosis(True, note=note)
    elif pm and not (cur_val == NO_REAL) and _close(prev_val, cur_val, places):
        matches.append(Match("root_has_two_values", "√ gives both + and - answers",
                             "√361 = ±19", "The √ symbol means the positive root only: √361 = 19.",
                             to_text(prev_obj), f"±{to_text(prev_obj)}"))
        return Diagnosis(False, matches)

    for rule_, path, cand, mode in _node_candidates(prev_obj):
        try:
            v = _realness(_value(cand, subs))
        except Exception:
            continue
        if _close(v, cur_val, places):
            loc = to_text(_at(prev_obj, path)) if path is not None else "every place it applies"
            add(rule_.id, loc, to_text(cand))
    if final_factor and not isinstance(cur_val, str):
        try:
            f = sp.factor(prev_val)
            flipped = f.replace(lambda e: e.is_Add and len(e.free_symbols) == 1,
                                lambda e: sp.Add(*[t if t.free_symbols else -t for t in e.args]))
            if flipped != f and _close(sp.expand(flipped), sp.expand(cur_val), places):
                matches.append(Match("factoring_sign_error", "Sign error in the factors",
                                     "x² + 10x + 24 = (x - 4)(x - 6)", "Check the signs by expanding: the factors must multiply back to the original.",
                                     to_text(prev_obj), str(flipped)))
        except Exception:
            pass
    for r in RULES:
        try:
            if r.kind == "parse":
                cand = parse(prev, r.table, ignore_parens=r.ignore_parens)
                if cand == prev_obj:
                    continue
            elif r.kind == "number":
                if "." not in prev:
                    continue
                cand = parse(_strip_decimals(prev))
            else:
                continue
            v = _realness(_value(cand, subs))
        except Exception:
            continue
        if _close(v, cur_val, places):
            add(r.id, to_text(prev_obj), to_text(cand))
    return _rank(Diagnosis(False, matches))


def _factors(n: Node):
    if n.op == "mul":
        return _factors(n.args[0]) + _factors(n.args[1])
    if n.op == "neg":
        return _factors(n.args[0])
    if n.op == "pow" and n.args[1].op == "num":
        return _factors(n.args[0])
    return [n]


def _incomplete_factoring_note(prev_obj, cur: str, subs) -> str:
    """Equal to the original, but a factor could still be split further."""
    try:
        cur_obj = parse_line(cur)
        if isinstance(cur_obj, Relation) or not to_sympy(cur_obj).free_symbols:
            return ""
        for f in _factors(cur_obj):
            fs = to_sympy(f)
            if not fs.free_symbols:
                continue
            c, fl = sp.factor_list(fs)
            if abs(c) != 1 or len(fl) > 1 or any(m > 1 for _, m in fl):
                return f"Correct, but it can be factored further: {sp.factor(to_sympy(cur_obj))}"
    except Exception:
        pass
    return ""


def _rank(d: Diagnosis) -> Diagnosis:
    d.matches.sort(key=lambda m: -(BY_ID[m.rule_id].specificity if m.rule_id in BY_ID else 2))
    if not d.matches:
        d.note = "This step is wrong, but it doesn't match any misconception in the library."
    return d


@dataclass
class StepReport:
    lines: list
    first_wrong: int | None
    diagnosis: dict | None
    parse_errors: dict


def check_solution(lines: list[str], subs: dict | None = None, final_factor: bool = False) -> StepReport:
    """lines[0] is the problem; each later line is the student's next step.

    Blank lines are skipped but line numbers always refer to the input as given.
    An unreadable line stops the check there, so no later step is passed unchecked.
    """
    lines = [x.strip() for x in lines]
    idx = [i for i, l in enumerate(lines) if l]
    errors = {}
    for i in idx:
        l = lines[i]
        try:
            parse_line(l) if re.search(r"[=<>≤≥]", l) else parse_line(l.replace("±", ""))
        except Exception as e:
            if not _NO_REAL_WORDS.search(l):
                errors[i] = str(e)
    last = idx[-1] if idx else None
    for k in range(1, len(idx)):
        prev_i, i = idx[k - 1], idx[k]
        stop = next((j for j in (prev_i, i) if j in errors), None)
        if stop is not None:
            note = f"Line {stop + 1} couldn't be read, so the steps after it weren't checked."
            return StepReport(lines, stop, {"step_ok": False, "note": note, "matches": []}, errors)
        try:
            d = diagnose_step(lines[prev_i], lines[i], subs, final_factor=final_factor and i == last)
        except Exception as e:
            errors[i] = f"couldn't check this step: {e}"
            note = f"Line {i + 1} couldn't be checked ({e}), so the steps after it weren't checked."
            return StepReport(lines, i, {"step_ok": False, "note": note, "matches": []}, errors)
        if not d.step_ok:
            return StepReport(lines, i, d.to_dict(), errors)
    if idx and idx[0] in errors:
        return StepReport(lines, idx[0], {"step_ok": False, "note": f"Line {idx[0] + 1} couldn't be read.", "matches": []}, errors)
    return StepReport(lines, None, None, errors)
