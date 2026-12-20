"""Tiny math expression parser that keeps the student's structure.

SymPy evaluates `2 + 6` to `8` as soon as it parses it, which destroys the very
structure a misconception acts on. So we parse into our own tree first, apply
(buggy) rewrites to that tree, and only then hand it to SymPy to evaluate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sympy as sp

# ---------------------------------------------------------------- tree

@dataclass(frozen=True)
class Node:
    op: str                      # num var add sub mul div pow neg sqrt abs
    args: tuple = ()
    value: object = None         # sympy number for 'num', name for 'var'

    def __str__(self) -> str:    # pragma: no cover - convenience
        return to_text(self)


def num(v) -> Node:
    return Node("num", (), sp.nsimplify(v) if not isinstance(v, sp.Basic) else v)


def var(name: str) -> Node:
    return Node("var", (), name)


def mk(op: str, *args: Node) -> Node:
    return Node(op, tuple(args))


BIN = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^"}

# ---------------------------------------------------------------- tokenizer

_SUP = {"²": "^2", "³": "^3", "⁴": "^4", "¹": "^1", "⁰": "^0"}
_REPL = [("−", "-"), ("–", "-"), ("×", "*"), ("·", "*"), ("÷", "/"), ("**", "^"),
         ("[", "("), ("]", ")"), ("{", "("), ("}", ")"), ("\\cdot", "*"),
         ("\\times", "*"), ("\\div", "/"), ("sqrt", "√")]
_TOKEN = re.compile(r"\s*(?:(sin|cos|tan|log|ln|exp)(?=\s*[(\d√a-zA-Z])|(\d+/\d+(?![\d.]))|(\d+\.\d*|\d*\.\d+|\d+)|([a-zA-Z])|(.))")
FUNCS = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": lambda x: sp.log(x, 10), "ln": sp.log, "exp": sp.exp}


class ParseError(ValueError):
    pass


def tokenize(text: str) -> list[tuple[str, str]]:
    s = text.strip()
    for k, v in _SUP.items():
        s = s.replace(k, v)
    for k, v in _REPL:
        s = s.replace(k, v)
    # mixed numbers: "2 3/7" -> "(2+3/7)"
    s = re.sub(r"(?<![\d./])(\d+)\s+(\d+/\d+)(?![\d./])", r"(\1+\2)", s)
    out = []
    for m in _TOKEN.finditer(s):
        fn, f, n, v, o = m.groups()
        if fn is not None:
            out.append(("fn", fn))
        elif f is not None:
            out.append(("frac", f))
        elif n is not None:
            out.append(("num", n))
        elif v is not None:
            out.append(("var", v))
        elif o is not None and not o.isspace():
            if o not in "+-*/^()|√":
                raise ParseError(f"unexpected symbol {o!r}")
            out.append(("op", o))
    return out

# ---------------------------------------------------------------- parser

# precedence tables: op -> (precedence, right_assoc)
STANDARD = {"+": (1, False), "-": (1, False), "*": (2, False), "/": (2, False), "^": (4, True)}
LEFT_TO_RIGHT = {"+": (1, False), "-": (1, False), "*": (1, False), "/": (1, False), "^": (4, True)}
ADD_BEFORE_SUB = {"+": (2, False), "-": (1, False), "*": (3, False), "/": (3, False), "^": (4, True)}
MUL_BEFORE_DIV = {"+": (1, False), "-": (1, False), "*": (3, False), "/": (2, False), "^": (4, True)}
UNARY_PREC = 2  # -a*b == (-a)*b, -a^2 == -(a^2)

_OPNODE = {"+": "add", "-": "sub", "*": "mul", "/": "div", "^": "pow"}


class _Parser:
    def __init__(self, toks, table):
        self.t, self.i, self.table, self.abs_depth = toks, 0, table, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def starts_atom(self, tok):
        k, v = tok
        if k in ("num", "var", "frac", "fn"):
            return True
        if k == "op" and v in ("(", "√"):
            return True
        if k == "op" and v == "|" and self.abs_depth == 0:
            return True
        return False

    def parse(self):
        node = self.expr(0)
        if self.i != len(self.t):
            raise ParseError(f"unexpected {self.peek()[1]!r}")
        return node

    def expr(self, min_prec):
        left = self.unary()
        while True:
            k, v = self.peek()
            implicit = self.starts_atom((k, v))
            if implicit:
                op = "*"
            elif k == "op" and v in self.table:
                op = v
            else:
                break
            prec, right = self.table[op]
            if prec < min_prec:
                break
            if not implicit:
                self.take()
            rhs = self.expr(prec if right else prec + 1)
            left = mk(_OPNODE[op], left, rhs)
        return left

    def unary(self):
        k, v = self.peek()
        if k == "op" and v == "-":
            self.take()
            return mk("neg", self.expr(UNARY_PREC + 1) if False else self._unary_operand())
        if k == "op" and v == "+":
            self.take()
            return self._unary_operand()
        return self.power()

    def _unary_operand(self):
        # operand of unary minus binds tighter than * but looser than ^
        node = self.unary()
        return node

    def power(self):
        base = self.atom()
        k, v = self.peek()
        if k == "op" and v == "^":
            prec, _ = self.table["^"]
            self.take()
            exp = self.unary_for_power()
            return mk("pow", base, exp)
        return base

    def unary_for_power(self):
        k, v = self.peek()
        if k == "op" and v == "-":
            self.take()
            return mk("neg", self.unary_for_power())
        return self.power()

    def atom(self):
        k, v = self.take()
        if k == "num":
            return num(sp.Rational(v))
        if k == "fn":
            return Node("fn", (self.atom(),), v)
        if k == "frac":
            a, b = v.split("/")
            return mk("div", num(sp.Rational(a)), num(sp.Rational(b)))
        if k == "var":
            if v == "e" and self.peek() == ("op", "^"):
                return Node("num", (), sp.E)
            return var(v)
        if k == "op" and v == "(":
            node = self.expr(0)
            if self.take() != ("op", ")"):
                raise ParseError("missing )")
            return node
        if k == "op" and v == "|":
            self.abs_depth += 1
            node = self.expr(0)
            self.abs_depth -= 1
            if self.take() != ("op", "|"):
                raise ParseError("missing |")
            return mk("abs", node)
        if k == "op" and v == "√":
            return mk("sqrt", self.atom_or_power_base())
        raise ParseError(f"unexpected {v!r}")

    def atom_or_power_base(self):
        return self.atom()


def parse(text: str, table=STANDARD, ignore_parens=False) -> Node:
    toks = tokenize(text)
    if ignore_parens:
        toks = [t for t in toks if t not in (("op", "("), ("op", ")"))]
    if not toks:
        raise ParseError("empty")
    return _Parser(toks, table).parse()

# ---------------------------------------------------------------- relations

REL = re.compile(r"(<=|>=|≤|≥|=|<|>)")
_RELNORM = {"≤": "<=", "≥": ">="}


@dataclass(frozen=True)
class Relation:
    lhs: Node
    rel: str
    rhs: Node


@dataclass(frozen=True)
class AnyOf:
    """Several relations joined by 'or' (e.g. x = 2 or x = 3)."""
    rels: tuple


def parse_line(text: str):
    """Parse a line into a Node (expression) or Relation (equation/inequality)."""
    t = text.strip().rstrip(".")
    t = re.sub(r"^(answer|result|ans)\s*[:=]\s*", "", t, flags=re.I)
    # x = ±3  ->  x = 3 or x = -3
    m = re.match(r"^\s*([a-zA-Z])\s*=\s*(?:±|\+/-)\s*(.+)$", t)
    if m:
        return AnyOf((parse_line(f"{m.group(1)} = {m.group(2)}"), parse_line(f"{m.group(1)} = -({m.group(2)})")))
    # x = -3, 3  ->  x = -3 or x = 3
    m = re.match(r"^\s*([a-zA-Z])\s*=\s*([^=<>]+?(?:,[^=<>]+)+)$", t)
    if m:
        return AnyOf(tuple(parse_line(f"{m.group(1)} = {v}") for v in m.group(2).split(",")))
    pieces = re.split(r"\s+or\s+|\s*,\s*|\s+OR\s+", t)
    if len(pieces) > 1 and all(REL.search(p) for p in pieces):
        rels = tuple(parse_line(p) for p in pieces)
        lhs_vars = {r.lhs.value for r in rels if isinstance(r, Relation) and r.lhs.op == "var"}
        if len(lhs_vars) == 1:          # "x = 2 or x = 3"; not "y = 2x + 1, x = 3"
            return AnyOf(rels)
        raise ParseError("write one equation per line")
    parts = REL.split(t)
    if len(parts) == 1:
        return parse(t)
    if len(parts) == 3 and parts[0].strip() and parts[2].strip():
        rel = _RELNORM.get(parts[1], parts[1])
        return Relation(parse(parts[0]), rel, parse(parts[2]))
    if len(parts) == 3 and not parts[0].strip() and parts[1] == "=":
        return parse(parts[2])           # "= 547.18"
    raise ParseError("only one relation per line is supported")

# ---------------------------------------------------------------- evaluation

_SYMS: dict[str, sp.Symbol] = {}


def sym(name):
    if name not in _SYMS:
        _SYMS[name] = sp.Symbol(name, real=True)
    return _SYMS[name]


def to_sympy(n: Node):
    op, a = n.op, n.args
    if op == "num":
        return n.value
    if op == "var":
        return sym(n.value)
    if op == "neg":
        return -to_sympy(a[0])
    if op == "sqrt":
        return sp.sqrt(to_sympy(a[0]))
    if op == "abs":
        return sp.Abs(to_sympy(a[0]))
    if op == "floor":
        return sp.floor(to_sympy(a[0]))
    if op == "fn":
        return FUNCS[n.value](to_sympy(a[0]))
    x, y = to_sympy(a[0]), to_sympy(a[1])
    if op == "add":
        return x + y
    if op == "sub":
        return x - y
    if op == "mul":
        return x * y
    if op == "div":
        if y == 0:
            raise ZeroDivisionError
        return x / y
    if op == "pow":
        if y.is_number and ((abs(y) > 60 and x.is_Add) or abs(y) > 5000):
            raise ParseError("numbers too large to check")
        return x ** y
    raise ValueError(op)

# ---------------------------------------------------------------- printing

_PREC = {"add": 1, "sub": 1, "mul": 2, "div": 2, "neg": 3, "pow": 4}


def to_text(n: Node, parent_prec=0, right=False, parent_op=None) -> str:
    op, a = n.op, n.args
    if op == "num":
        v = n.value
        s = str(v) if not (isinstance(v, sp.Rational) and v.q != 1) else _dec(v)
        return s if v >= 0 or parent_prec == 0 else f"({s})"
    if op == "var":
        return n.value
    if op == "sqrt":
        inner = to_text(a[0])
        return f"√{inner}" if a[0].op in ("num", "var") else f"√({inner})"
    if op == "abs":
        return f"|{to_text(a[0])}|"
    if op == "floor":
        return f"floor({to_text(a[0])})"
    if op == "fn":
        return f"{n.value}({to_text(a[0])})"
    if op == "neg":
        s = "-" + to_text(a[0], 3)
        return f"({s})" if parent_prec >= 2 else s
    if op == "div" and a[0].op == "num" and a[1].op == "num" and a[0].value >= 0 and a[1].value > 0 \
            and a[0].value.is_Integer and a[1].value.is_Integer:
        s = f"{a[0].value}/{a[1].value}"
        return f"({s})" if parent_prec >= 4 else s
    if op == "mul" and a[0].op == "num" and a[0].value >= 0 and (a[1].op == "var" or (a[1].op == "pow" and a[1].args[0].op == "var")):
        s = to_text(a[0], 2, False, op) + to_text(a[1], 4, True, op)
        return f"({s})" if parent_prec > 2 else s
    p = _PREC[op]
    sym_ = {"add": " + ", "sub": " - ", "mul": " × ", "div": " ÷ ", "pow": "^"}[op]
    if op == "pow":
        s = to_text(a[0], p + 1, False, op) + "^" + to_text(a[1], p, True, op)
    else:
        s = to_text(a[0], p, False, op) + sym_ + to_text(a[1], p, True, op)
    need = p < parent_prec or (right and p == parent_prec and parent_op in ("sub", "div"))
    return f"({s})" if need else s


def _dec(v: sp.Rational) -> str:
    f = float(v)
    s = f"{f:.6f}".rstrip("0").rstrip(".")
    if sp.Rational(s) == v:
        return s
    return f"{v.p}/{v.q}"


def walk(n: Node, path=()):
    """Yield (path, node) for every node, outermost first."""
    yield path, n
    for i, c in enumerate(n.args):
        yield from walk(c, path + (i,))


def replace_at(n: Node, path, new: Node) -> Node:
    if not path:
        return new
    i = path[0]
    args = list(n.args)
    args[i] = replace_at(args[i], path[1:], new)
    return Node(n.op, tuple(args), n.value)
