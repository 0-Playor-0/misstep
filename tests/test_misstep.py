import pytest

from misstep.diagnose import diagnose_step, check_solution
from misstep.expr import parse, to_sympy, LEFT_TO_RIGHT

CASES = [
    ("|x + 6|", "14", {"x": -8}, "abs_distributes"),
    ("(2 + 6)^3", "224", None, "exponent_distributes_over_addition"),
    ("(x+9)²", "x² + 81", None, "exponent_distributes_over_addition"),
    ("(x^5)^2", "x^7", None, "power_of_power_adds"),
    ("x^4 × x^5", "x^20", None, "product_of_powers_multiplies"),
    ("(3x^3)^4", "3x^12", None, "coefficient_not_raised"),
    ("3^-2", "-9", None, "negative_exponent_negative"),
    ("8^0", "0", None, "zero_exponent_zero"),
    ("√(11² + 9²)", "20", None, "root_distributes_over_addition"),
    ("√16 + √4", "4.47", None, "roots_add_under_one_root"),
    ("-√25", "No real solution", None, "negative_moves_inside_root"),
    ("2/5 + 1/4", "1/3", None, "fraction_add_across"),
    ("4/12 × 4/12", "4/3", None, "fraction_keep_denominator_when_multiplying"),
    ("(8/4) ÷ (7/5)", "14/5", None, "fraction_divide_across"),
    ("(-15) × (-20)", "-300", None, "negative_times_negative_negative"),
    ("26 - (-15)", "11", None, "subtracting_negative_subtracts"),
    ("10 + 10 × 3", "60", None, "left_to_right_ignoring_precedence"),
    ("57 ÷ (82 - 51)", "-50.3", None, "ignoring_brackets"),
    ("50.2 × 10.9", "54718", None, "decimals_as_whole_numbers"),
    ("3x + 16 = 1x + 18", "4x + 16 = 18", None, "move_term_keep_sign"),
    ("3x = 2x + 3", "x = 1", None, "cancel_across_equals"),
    ("-3x < -17", "x < 5.67", None, "inequality_not_flipped"),
    ("2(x + 3)", "2x + 3", None, "distribute_to_first_term_only"),
    ("-3^2", "9", None, "negative_base_squared"),
    ("2x + 3x", "5x^2", None, "like_terms_multiply_variable"),
    ("0.5 + 0.25", "0.30", None, "decimal_parts_added_as_whole_numbers"),
    ("2 × 3 + 4", "14", None, "adding_before_multiplying"),
]


@pytest.mark.parametrize("prev,cur,subs,expected", CASES)
def test_names_the_misconception(prev, cur, subs, expected):
    d = diagnose_step(prev, cur, subs)
    assert not d.step_ok
    assert d.matches and d.matches[0].rule_id == expected


@pytest.mark.parametrize("prev,cur", [
    ("(x + 3)^2", "x^2 + 6x + 9"),
    ("2/5 + 1/4", "13/20"),
    ("3x + 16 = x + 18", "2x = 2"),
    ("-3x < -17", "x > 17/3"),
    ("√16 + √4", "6"),
    ("2 3/7 × 2 2/7", "272/49"),
])
def test_accepts_correct_steps(prev, cur):
    assert diagnose_step(prev, cur).step_ok


def test_unknown_mistake_is_flagged_without_a_made_up_reason():
    d = diagnose_step("2x + 3x", "8x")
    assert not d.step_ok and d.matches == []


def test_first_wrong_line_is_found():
    rep = check_solution(["2(x + 3) - 4", "2x + 6 - 4", "2x + 3", "2x + 3"])
    assert rep.first_wrong == 2


def test_parser_keeps_structure_for_order_of_operations():
    assert to_sympy(parse("10 + 10 × 3")) == 40
    assert to_sympy(parse("10 + 10 × 3", LEFT_TO_RIGHT)) == 60


@pytest.mark.parametrize("lines,first_wrong", [
    (["4/0", "undefined"], None),
    (["sin(x)^2 + cos(x)^2", "1"], None),
    (["log(100)", "2"], None),
    (["x + 1 = x + 1", "0 = 0"], None),
    (["x + 2 = x + 3", "no solution"], None),
    (["x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0", "x = 2 or x = 3"], None),
    (["x = 2", "y = 2"], 1),
    (["x^2 - 5x + 6 = 0", "x = 2 or x = 4"], 1),
    (["x^2 = 9", "x = ±3"], None),
    (["x² − 9 = 0", "x = ±3"], None),
    (["x^2 = 9", "x = -3, 3"], None),
    (["e^x = 1", "x = 0"], None),
])
def test_edge_cases_from_review(lines, first_wrong):
    assert check_solution(lines).first_wrong == first_wrong


def test_factoring_completeness_only_when_asked():
    assert check_solution(["3x^2 - 48", "3(x^2 - 16)"]).first_wrong is None
    rep = check_solution(["3x^2 - 48", "3(x^2 - 16)"], final_factor=True)
    assert rep.first_wrong == 1 and rep.diagnosis["matches"][0]["rule_id"] == "incomplete_factoring"


def test_dropped_root_is_named():
    rep = check_solution(["x^2 - 4 = 0", "x = 2"])
    assert rep.first_wrong == 1 and rep.diagnosis["matches"][0]["rule_id"] == "dropped_solution"


def test_two_terms_moved_keeping_signs():
    rep = check_solution(["3x + 2 = 2x + 7", "5x = 9"])
    assert rep.diagnosis["matches"][0]["rule_id"] == "move_term_keep_sign"


def test_x_plus_x_is_not_x_squared():
    rep = check_solution(["x + x", "x^2"])
    assert rep.diagnosis["matches"][0]["rule_id"] == "like_terms_multiply_variable"


def test_practice_answer_for_equation_reads_cleanly():
    from misstep.practice import practice_like
    p = practice_like("2x + 5 = 11")
    assert p["answer"].startswith("x = ")


def test_batch_api_for_platforms():
    from fastapi.testclient import TestClient
    from misstep.app import app
    c = TestClient(app)
    r = c.post("/api/check_batch", json={"items": [
        {"id": "s1", "lines": ["(x + 3)^2", "x^2 + 9"]},
        {"id": "s2", "lines": ["2(x + 3)", "2x + 6"]},
    ]}).json()["results"]
    assert r[0]["first_wrong_line"] == 1 and r[0]["misconception"] == "exponent_distributes_over_addition"
    assert r[1]["first_wrong_line"] is None


def test_expression_followed_by_equation_does_not_crash():
    rep = check_solution(["(x + 3)^2", "x = 2"])
    assert rep.first_wrong == 1


def test_latex_from_the_handwriting_reader_converts():
    from misstep.handwriting import latex_to_text
    assert latex_to_text(r"\frac{x^{2}}{4}+\sqrt{9}=1") == "(x^2)/(4)+√(9)=1"
    assert latex_to_text(r"(x+3)^{2}-2x") == "(x+3)^2-2x"


def test_line_splitter_finds_each_line():
    import numpy as np
    from PIL import Image
    from misstep.handwriting import split_lines
    page = np.full((200, 300), 255, np.uint8)
    page[30:70, 20:200] = 0
    page[120:160, 20:150] = 0
    assert len(split_lines(Image.fromarray(page))) == 2


@pytest.mark.parametrize("lines,first_wrong,rule", [
    (["x^100 / x^98", "x^2"], None, None),
    (["2x + 4 = 10", "2x = 6 =", "x = 7"], 1, None),
    (["2(x+3)", "", "2x+3"], 2, "distribute_to_first_term_only"),
    (["6 - 2(x - 1)", "6 - 2x - 2"], 1, "negative_times_bracket_sign"),
    (["(x+2)(x+3) = 0", "x = 2 or x = 3"], 1, "roots_sign_flipped"),
])
def test_third_review_cases(lines, first_wrong, rule):
    rep = check_solution(lines)
    assert rep.first_wrong == first_wrong
    if rule:
        assert rep.diagnosis["matches"][0]["rule_id"] == rule


def test_huge_powers_do_not_crash_the_api():
    from fastapi.testclient import TestClient
    from misstep.app import app
    r = TestClient(app).post("/api/check_batch", json={"items": [{"id": "a", "lines": ["(x+1)^100", "(x+1)^100"]}]})
    assert r.status_code == 200


def test_library_lists_every_misconception():
    from misstep.malrules import BY_ID
    assert len(BY_ID) == 50
