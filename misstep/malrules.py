"""Executable misconceptions ("malrules").

Each malrule is a small, deliberately *wrong* rewrite that a student with that
misconception would apply. Diagnosis = search for the malrule whose rewrite of
the previous line reproduces the student's next line exactly.

The idea of modelling student errors as executable buggy procedures goes back
to Brown & Burton's BUGGY (Cognitive Science, 1978); the misconception list is
grounded in the maths-education literature collected by MalruleLib
(Chen, Liu & Sonkar, ACL 2026). The rewrites below are our own code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import sympy as sp

from .expr import Node, mk, num, STANDARD, LEFT_TO_RIGHT, ADD_BEFORE_SUB, MUL_BEFORE_DIV


@dataclass
class Malrule:
    id: str
    name: str
    wrong: str            # the belief, in the student's words
    right: str            # the correct rule
    kind: str             # 'node' | 'parse' | 'number' | 'relation'
    fn: Callable | None = None
    table: dict | None = None
    ignore_parens: bool = False
    maps_to: tuple = ()   # MalruleLib ids this rule corresponds to (for evaluation only)
    specificity: int = 1


RULES: list[Malrule] = []


def rule(**kw):
    def deco(fn):
        RULES.append(Malrule(fn=fn, kind=kw.pop("kind", "node"), **kw))
        return fn
    return deco


def _is_num(n: Node) -> bool:
    return n.op == "num" or (n.op == "neg" and n.args[0].op == "num")


def _val(n: Node):
    return n.value if n.op == "num" else -n.args[0].value


def _is_negnum(n: Node) -> bool:
    return (n.op == "neg" and n.args[0].op == "num") or (n.op == "num" and n.value < 0)


def _abs_of(n: Node) -> Node:
    return n.args[0] if n.op == "neg" else num(-n.value) if n.op == "num" and n.value < 0 else n

# ------------------------------------------------------------------ absolute value

@rule(id="abs_distributes", name="Absolute value distributes over + and -",
      wrong="|a + b| = |a| + b (or |a| + |b|)", right="Work out what is inside the bars first, then take the absolute value.",
      maps_to=("absolute_value.absolute_value_distributes",), specificity=3)
def _(n):
    if n.op == "abs" and n.args[0].op in ("add", "sub"):
        a, b = n.args[0].args
        op = n.args[0].op
        return [mk(op, mk("abs", a), b), mk(op, mk("abs", a), mk("abs", b))]
    return []

# ------------------------------------------------------------------ exponents

@rule(id="exponent_distributes_over_addition", name="Exponent distributes over + and -",
      wrong="(a + b)^n = a^n + b^n", right="(a + b)^n has cross terms, e.g. (a + b)^2 = a^2 + 2ab + b^2. Add first, or expand fully.",
      maps_to=("exponents.distribute_exponent_over_addition", "algebra.distribute_over_non_distributive"), specificity=3)
def _(n):
    if n.op == "pow" and n.args[0].op in ("add", "sub"):
        a, b = n.args[0].args
        e = n.args[1]
        return [mk(n.args[0].op, mk("pow", a, e), mk("pow", b, e))]
    return []


@rule(id="power_of_power_adds", name="Power of a power: adding exponents",
      wrong="(a^m)^n = a^(m+n)", right="(a^m)^n = a^(m×n): multiply the exponents.",
      maps_to=("exponents.add_exponents_for_power_of_power",), specificity=3)
def _(n):
    if n.op == "pow" and n.args[0].op == "pow":
        a, m = n.args[0].args
        return [mk("pow", a, mk("add", m, n.args[1]))]
    return []


@rule(id="product_of_powers_multiplies", name="Product of powers: multiplying exponents",
      wrong="a^m × a^n = a^(m×n)", right="a^m × a^n = a^(m+n): add the exponents.",
      maps_to=("exponents.multiply_exponents_when_multiplying_powers",), specificity=3)
def _(n):
    if n.op == "mul" and n.args[0].op == "pow" and n.args[1].op == "pow" and n.args[0].args[0] == n.args[1].args[0]:
        a, m = n.args[0].args
        return [mk("pow", a, mk("mul", m, n.args[1].args[1]))]
    return []


@rule(id="coefficient_not_raised", name="Forgetting to raise the coefficient",
      wrong="(c·x^m)^n = c·x^(m×n)", right="Every factor inside the brackets is raised: (c·x^m)^n = c^n·x^(m×n).",
      maps_to=("exponents.forget_exponent_on_coefficient",), specificity=3)
def _(n):
    if n.op == "pow" and n.args[0].op == "mul" and _is_num(n.args[0].args[0]):
        c, x = n.args[0].args
        return [mk("mul", c, mk("pow", x, n.args[1]))]
    return []


@rule(id="power_is_multiplication", name="Exponent read as multiplication",
      wrong="a^n = a × n", right="a^n means a multiplied by itself n times.",
      maps_to=("exponents.multiply_base_by_exponent",), specificity=1)
def _(n):
    if n.op == "pow":
        return [mk("mul", *n.args)]
    return []


@rule(id="negative_exponent_negative", name="Negative exponent makes the number negative",
      wrong="a^(-n) = -a^n", right="a^(-n) = 1 / a^n. A negative exponent means a reciprocal, not a negative number.",
      maps_to=("exponents.negative_exponent_makes_negative",), specificity=3)
def _(n):
    if n.op == "pow" and n.args[1].op == "neg":
        return [mk("neg", mk("pow", n.args[0], n.args[1].args[0]))]
    return []


@rule(id="zero_exponent_zero", name="Anything to the power 0 is 0",
      wrong="a^0 = 0", right="a^0 = 1 for any non-zero a.",
      maps_to=("exponents.zero_exponent_equals_zero",), specificity=3)
def _(n):
    if n.op == "pow" and n.args[1].op == "num" and n.args[1].value == 0:
        return [num(0)]
    return []

@rule(id="negative_base_squared", name="Squaring the minus sign too",
      wrong="-3^2 = 9", right="The power applies only to the 3: -3^2 = -(3^2) = -9. Write (-3)^2 if you mean to square -3.",
      maps_to=(), specificity=3)
def _(n):
    if n.op == "neg" and n.args[0].op == "pow":
        a, e = n.args[0].args
        return [mk("pow", mk("neg", a), e)]
    return []


@rule(id="like_terms_multiply_variable", name="Adding like terms multiplies the variable",
      wrong="2x + 3x = 5x^2", right="Adding like terms adds the coefficients only: 2x + 3x = 5x.",
      maps_to=(), specificity=3)
def _(n):
    def split(t):
        if t.op == "mul" and t.args[0].op == "num":
            return t.args[0].value, t.args[1]
        return 1, t
    if n.op == "add":
        (c, x), (d, y) = split(n.args[0]), split(n.args[1])
        if x == y and x.op in ("var", "pow"):
            out = [mk("mul", num(c + d), mk("pow", x, num(2)))]
            if c == 1 and d == 1:
                out.append(mk("pow", x, num(2)))     # x + x = x^2
            return out
    return []


# ------------------------------------------------------------------ radicals

@rule(id="root_distributes_over_addition", name="Square root distributes over + and -",
      wrong="√(a + b) = √a + √b", right="Add inside the root first: √(a + b) is not √a + √b.",
      maps_to=("radicals.distribute_square_root_over_addition", "algebra.distribute_over_non_distributive"), specificity=3)
def _(n):
    if n.op == "sqrt" and n.args[0].op in ("add", "sub"):
        a, b = n.args[0].args
        return [mk(n.args[0].op, mk("sqrt", a), mk("sqrt", b))]
    return []


@rule(id="roots_add_under_one_root", name="Adding roots under one root",
      wrong="√a + √b = √(a + b)", right="Work out each root separately, then add.",
      maps_to=("radicals.add_under_common_root",), specificity=3)
def _(n):
    if n.op in ("add", "sub") and n.args[0].op == "sqrt" and n.args[1].op == "sqrt":
        return [mk("sqrt", mk(n.op, n.args[0].args[0], n.args[1].args[0]))]
    return []


@rule(id="root_is_halving", name="Square root read as halving",
      wrong="√a = a ÷ 2", right="√a is the number that times itself gives a (√49 = 7 because 7 × 7 = 49).",
      maps_to=("radicals.square_root_is_divide_by_two",), specificity=2)
def _(n):
    if n.op == "sqrt":
        half = mk("div", n.args[0], num(2))
        return [half, mk("floor", half)]
    return []


@rule(id="negative_moves_inside_root", name="A minus outside the root goes inside",
      wrong="-√a = √(-a)", right="-√a means 'the negative of √a': -√25 = -5.",
      maps_to=("radicals.negative_outside_same_as_inside",), specificity=3)
def _(n):
    if n.op == "neg" and n.args[0].op == "sqrt":
        return [mk("sqrt", mk("neg", n.args[0].args[0]))]
    return []

# ------------------------------------------------------------------ fractions

def _fracs(n):
    if n.op in ("add", "sub", "mul") and n.args[0].op == "div" and n.args[1].op == "div":
        (a, b), (c, d) = n.args[0].args, n.args[1].args
        return a, b, c, d
    return None


@rule(id="fraction_add_across", name="Adding tops and bottoms",
      wrong="a/b + c/d = (a + c)/(b + d)", right="Use a common denominator, then add only the numerators.",
      maps_to=("fractions.add_numerators_denominators", "fractions.common_denominator_numerator"), specificity=3)
def _(n):
    f = _fracs(n)
    if f and n.op == "add":
        a, b, c, d = f
        return [mk("div", mk("add", a, c), mk("add", b, d))]
    return []


@rule(id="fraction_subtract_across", name="Subtracting tops and bottoms",
      wrong="a/b - c/d = (a - c)/(b - d)", right="Use a common denominator, then subtract only the numerators.",
      maps_to=("fractions.subtract_across",), specificity=3)
def _(n):
    f = _fracs(n)
    if f and n.op == "sub":
        a, b, c, d = f
        return [mk("div", mk("sub", a, c), mk("sub", b, d))]
    return []


@rule(id="fraction_ignore_denominators", name="Ignoring denominators",
      wrong="a/b + c/d = a + c", right="Denominators matter: rewrite both fractions over a common denominator first.",
      maps_to=("fractions.ignore_denominators",), specificity=3)
def _(n):
    f = _fracs(n)
    if f and n.op in ("add", "sub"):
        a, b, c, d = f
        return [mk(n.op, a, c)]
    return []


@rule(id="fraction_multiply_to_add", name="Using the multiplication rule to add fractions",
      wrong="a/b + c/d = (a × c)/(b × d)", right="Multiplying tops and bottoms is for ×, not +.",
      maps_to=("fractions.multiply_rule_for_addition",), specificity=3)
def _(n):
    f = _fracs(n)
    if f and n.op == "add":
        a, b, c, d = f
        return [mk("div", mk("mul", a, c), mk("mul", b, d))]
    return []


@rule(id="fraction_keep_denominator_when_multiplying", name="Keeping the denominator when multiplying",
      wrong="a/b × c/b = (a × c)/b", right="When multiplying, multiply the denominators too.",
      maps_to=("fractions.keep_common_denominator_for_multiplication",), specificity=3)
def _(n):
    f = _fracs(n)
    if f and n.op == "mul":
        a, b, c, d = f
        return [mk("div", mk("mul", a, c), b)]
    return []


@rule(id="fraction_divide_across", name="Dividing fractions by multiplying straight across",
      wrong="(a/b) ÷ (c/d) = (a × c)/(b × d)", right="Dividing by c/d means multiplying by its reciprocal d/c.",
      maps_to=("fractions.multiply_across_for_division",), specificity=3)
def _(n):
    if n.op == "div" and n.args[0].op == "div" and n.args[1].op == "div":
        (a, b), (c, d) = n.args[0].args, n.args[1].args
        return [mk("div", mk("mul", a, c), mk("mul", b, d))]
    return []

# ------------------------------------------------------------------ negative numbers

@rule(id="negative_times_negative_negative", name="Negative times negative is negative",
      wrong="(-a) × (-b) = -(a × b)", right="Two negatives multiplied or divided give a positive.",
      maps_to=("negative_numbers.negative_times_negative_negative", "negative_numbers.larger_absolute_value_always_wins"), specificity=3)
def _(n):
    if n.op in ("mul", "div") and _is_negnum(n.args[0]) and _is_negnum(n.args[1]):
        return [mk("neg", mk(n.op, _abs_of(n.args[0]), _abs_of(n.args[1])))]
    return []


@rule(id="two_negatives_make_positive_in_addition", name="Two negatives make a positive (in addition)",
      wrong="(-a) + (-b) = a + b", right="'Two negatives make a positive' is a rule for × and ÷. Adding two negatives gives a more negative number.",
      maps_to=("negative_numbers.multiplication_rule_for_addition",), specificity=3)
def _(n):
    if n.op == "add" and _is_negnum(n.args[0]) and _is_negnum(n.args[1]):
        return [mk("add", _abs_of(n.args[0]), _abs_of(n.args[1]))]
    return []


@rule(id="adding_negative_adds", name="Adding a negative as if it were positive",
      wrong="a + (-b) = a + b", right="Adding a negative number is the same as subtracting: a + (-b) = a - b.",
      maps_to=("negative_numbers.negative_swaps_operation",), specificity=3)
def _(n):
    if n.op == "add" and _is_negnum(n.args[1]):
        return [mk("add", n.args[0], _abs_of(n.args[1]))]
    return []


@rule(id="subtracting_negative_subtracts", name="Subtracting a negative as if it were positive",
      wrong="a - (-b) = a - b", right="Subtracting a negative is adding: a - (-b) = a + b.",
      maps_to=("negative_numbers.two_negatives_always_positive",), specificity=3)
def _(n):
    if n.op == "sub" and _is_negnum(n.args[1]):
        return [mk("sub", n.args[0], _abs_of(n.args[1]))]
    return []

# ------------------------------------------------------------------ multiplication and division

@rule(id="divide_bigger_by_smaller", name="Always dividing the bigger number by the smaller",
      wrong="a ÷ b with a < b is worked out as b ÷ a", right="Division is not commutative: 11 ÷ 44 = 0.25, not 4.",
      maps_to=("multiplication_division.divide_larger_by_smaller_always",), specificity=2)
def _(n):
    if n.op == "div" and _is_num(n.args[0]) and _is_num(n.args[1]) and abs(_val(n.args[0])) < abs(_val(n.args[1])):
        return [mk("div", n.args[1], n.args[0])]
    return []


@rule(id="multiplying_makes_bigger", name="Multiplication always makes bigger",
      wrong="0.7 × 0.8 must be bigger than both, so it is treated as 0.7 + 0.8", right="Multiplying by a number less than 1 makes the result smaller.",
      maps_to=("multiplication_division.multiplication_makes_bigger",), specificity=1)
def _(n):
    if n.op == "mul" and _is_num(n.args[0]) and _is_num(n.args[1]) and (abs(_val(n.args[0])) < 1 or abs(_val(n.args[1])) < 1):
        return [mk("add", *n.args)]
    return []


@rule(id="division_makes_smaller", name="Division always makes smaller",
      wrong="a ÷ 0.1 must be smaller, so it is treated as a × 0.1", right="Dividing by a number less than 1 makes the result bigger: 11.1 ÷ 0.1 = 111.",
      maps_to=("multiplication_division.division_makes_smaller",), specificity=2)
def _(n):
    if n.op == "div" and _is_num(n.args[1]) and 0 < abs(_val(n.args[1])) < 1:
        return [mk("mul", *n.args)]
    return []

# ------------------------------------------------------------------ distribution and cancelling

@rule(id="distribute_to_first_term_only", name="Multiplying only the first term in the brackets",
      wrong="a(b + c) = ab + c", right="Multiply every term inside the brackets: a(b + c) = ab + ac.",
      maps_to=(), specificity=2)
def _(n):
    out = []
    if n.op == "mul" and n.args[1].op in ("add", "sub"):
        a, (b, c) = n.args[0], n.args[1].args
        out.append(mk(n.args[1].op, mk("mul", a, b), c))
    if n.op == "mul" and n.args[0].op in ("add", "sub"):
        (b, c), a = n.args[0].args, n.args[1]
        out.append(mk(n.args[0].op, mk("mul", b, a), c))
    return out


@rule(id="minus_to_first_term_only", name="Minus sign applied to the first term only",
      wrong="a - (b + c) = a - b + c", right="The minus applies to every term in the brackets: a - (b + c) = a - b - c.",
      maps_to=(), specificity=2)
def _(n):
    if n.op == "sub" and n.args[1].op in ("add", "sub"):
        a, (b, c) = n.args[0], n.args[1].args
        inner = n.args[1].op
        return [mk(inner, mk("sub", n.args[0], b), c)]
    if n.op == "neg" and n.args[0].op in ("add", "sub"):
        b, c = n.args[0].args
        return [mk(n.args[0].op, mk("neg", b), c)]
    return []


@rule(id="negative_times_bracket_sign", name="Not changing the second sign when multiplying out a minus",
      wrong="6 - 2(x - 1) = 6 - 2x - 2", right="The minus multiplies every term: -2 × (-1) = +2, so 6 - 2(x - 1) = 6 - 2x + 2.",
      maps_to=(), specificity=3)
def _(n):
    if n.op == "sub" and n.args[1].op == "mul" and n.args[1].args[1].op in ("add", "sub"):
        a, (b, br) = n.args[0], n.args[1].args
        c, d = br.args
        return [mk(br.op, mk("sub", a, mk("mul", b, c)), mk("mul", b, d))]
    return []


@rule(id="cancel_terms_in_fraction", name="Cancelling a term instead of a factor",
      wrong="(a + b)/a = b, or (ax + b)/a = x + b", right="You can only cancel common factors, not terms: divide every term on top.",
      maps_to=(), specificity=2)
def _(n):
    out = []
    if n.op == "div" and n.args[0].op in ("add", "sub"):
        top, den = n.args[0], n.args[1]
        a, b = top.args
        if a == den:
            out.append(b if top.op == "add" else mk("neg", b))
        if b == den:
            out.append(a)
        if a.op == "mul" and a.args[0] == den:
            out.append(mk(top.op, a.args[1], b))
    return out

# ------------------------------------------------------------------ factoring

@rule(id="sum_of_squares_factors", name="Factoring a sum of squares",
      wrong="x² + b² = (x + b)²", right="(x + b)² = x² + 2bx + b². A sum of two squares does not factor over the reals.",
      maps_to=("factoring.sum_of_squares_factors",), specificity=3)
def _(n):
    if n.op == "add" and n.args[0].op == "pow" and n.args[0].args[1].op == "num" and n.args[0].args[1].value == 2 and n.args[1].op == "num":
        r = sp.sqrt(n.args[1].value)
        if r.is_Rational:
            return [mk("pow", mk("add", n.args[0].args[0], num(r)), num(2))]
    return []

# ------------------------------------------------------------------ order of operations (re-parse the line)

for _id, _name, _wrong, _right, _table, _ign, _maps in [
    ("left_to_right_ignoring_precedence", "Working strictly left to right",
     "10 + 10 × 3 = 20 × 3", "× and ÷ come before + and -.", LEFT_TO_RIGHT, False,
     ("order_of_operations.strict_left_to_right",)),
    ("addition_before_subtraction", "Doing all additions before subtractions",
     "38 - 33 + 29 = 38 - 62", "+ and - have equal priority: work left to right.", ADD_BEFORE_SUB, False,
     ("order_of_operations.addition_before_subtraction_always",)),
    ("multiplication_before_division", "Doing all multiplications before divisions",
     "12 ÷ 4 × 4 = 12 ÷ 16", "× and ÷ have equal priority: work left to right.", MUL_BEFORE_DIV, False,
     ("order_of_operations.multiplication_before_division_always", "order_of_operations.pemdas_strictly_sequential")),
    ("adding_before_multiplying", "Adding before multiplying",
     "2 × 3 + 4 = 2 × 7", "× and ÷ come before + and -.", {"+": (3, False), "-": (3, False), "*": (2, False), "/": (2, False), "^": (4, True)}, False,
     ()),
    ("ignoring_brackets", "Ignoring brackets",
     "57 ÷ (82 - 51) worked as 57 ÷ 82 - 51", "Brackets come first.", None, True,
     ("order_of_operations.ignore_parentheses",)),
]:
    RULES.append(Malrule(id=_id, name=_name, wrong=_wrong, right=_right, kind="parse",
                         table=_table or STANDARD, ignore_parens=_ign, maps_to=_maps, specificity=1))

# ------------------------------------------------------------------ decimals (rewrite numbers)

def _decimal_digits(v):
    t = f"{float(v):.10f}".rstrip("0")
    whole, _, frac = t.partition(".")
    return int(whole), frac


@rule(id="decimal_parts_added_as_whole_numbers", name="Adding the decimal parts as whole numbers",
      wrong="0.5 + 0.25 = 0.30 (5 + 25 = 30)", right="Line up the decimal points: 0.5 is 0.50, so 0.50 + 0.25 = 0.75.",
      maps_to=(), specificity=2)
def _(n):
    if n.op == "add" and n.args[0].op == "num" and n.args[1].op == "num":
        (w1, f1), (w2, f2) = _decimal_digits(n.args[0].value), _decimal_digits(n.args[1].value)
        if f1 and f2 and len(f1) != len(f2):
            k = max(len(f1), len(f2))
            return [num(sp.Rational(w1 + w2) + sp.Rational(int(f1) + int(f2), 10 ** k))]
    return []



RULES.append(Malrule(id="decimals_as_whole_numbers", name="Ignoring the decimal point",
                     wrong="50.2 × 10.9 worked as 502 × 109", right="Keep track of the decimal point; estimate first (50 × 11 ≈ 550).",
                     kind="number", maps_to=("decimals.ignore_decimal_point", "decimals.whole_number_thinking"), specificity=1))

# ------------------------------------------------------------------ equations and inequalities

RELATION_RULES = [
    Malrule(id="move_term_keep_sign", name="Moving a term across '=' without changing its sign",
            wrong="a + b = c becomes a = c + b (the term keeps its sign)", right="Moving a term to the other side flips its sign (you subtract it from both sides).",
            kind="relation", maps_to=("algebra.change_side_change_sign",), specificity=3),
    Malrule(id="cancel_across_equals", name="Cancelling a term across '='",
            wrong="a = b + c becomes a = c (a term removed from one side only)", right="Whatever you remove from one side you must remove from the other: 3x - 2x = 3.",
            kind="relation", maps_to=("algebra.cancel_across_equals",), specificity=3),
    Malrule(id="divide_one_term_only", name="Dividing only one term",
            wrong="ax + b = c becomes x + b = c ÷ a", right="Divide every term on both sides, or move the constant first.",
            kind="relation", maps_to=("algebra.divide_one_term_only",), specificity=3),
    Malrule(id="inequality_not_flipped", name="Not flipping the inequality when dividing by a negative",
            wrong="-ax < b becomes x < b ÷ (-a), with the sign left as it was", right="Multiplying or dividing an inequality by a negative number flips its direction.",
            kind="relation", maps_to=("algebra.forget_negative_division",), specificity=3),
    Malrule(id="absolute_value_equals_negative", name="Absolute value equal to a negative",
            wrong="|x| = -a becomes x = a", right="An absolute value is never negative, so |x| = -25 has no solution.",
            kind="relation", maps_to=("absolute_value.absolute_value_makes_positive",), specificity=3),
]

ANSWER_CHECKS = [
    Malrule(id="letter_has_value", name="A letter stands for its place in the alphabet", wrong="a = 1, b = 2, ...",
            right="A letter is an unknown number; solve for it.", kind="answer", maps_to=("algebra.variable_letter_has_value",)),
    Malrule(id="root_has_two_values", name="√ gives both + and - answers", wrong="√361 = ±19",
            right="The √ symbol means the positive root only: √361 = 19.", kind="answer", maps_to=("radicals.square_root_equals_plus_minus",)),
    Malrule(id="incomplete_factoring", name="Stopping before the factoring is complete",
            wrong="A common number, a -1 or a difference of squares is left unfactored.",
            right="Factor completely: take out common factors first, then check every bracket again.", kind="answer",
            maps_to=("factoring.incomplete_factoring", "factoring.negative_one_factor_forgotten", "factoring.forget_gcf_first")),
    Malrule(id="factoring_sign_error", name="Sign error in the factors", wrong="x² + 10x + 24 = (x - 4)(x - 6)",
            right="Check the signs by expanding: the factors must multiply back to the original.", kind="answer",
            maps_to=("factoring.sign_errors_in_factoring",)),
    Malrule(id="dropped_solution", name="Keeping only one solution", wrong="x² = 9 gives x = 3 only",
            right="x² = 9 has two solutions, x = 3 and x = -3.", kind="answer"),
    Malrule(id="roots_sign_flipped", name="Reading the solutions straight from the brackets",
            wrong="(x + 2)(x + 3) = 0 gives x = 2 or x = 3", right="x + 2 = 0 gives x = -2.", kind="answer"),
]

BY_ID = {r.id: r for r in RULES + RELATION_RULES + ANSWER_CHECKS}
