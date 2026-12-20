# Misstep

**A checking engine that finds the step where a student's maths went wrong, and the exact misconception behind it.**

Students who get an algebra problem wrong usually see only a red cross on the
final answer. Misstep reads the working line by line, finds the first step that
does not follow from the one before, and names the misconception that turns the
previous line into *exactly* the line the student wrote.

```
(x + 3)^2 - 2x
x^2 + 9 - 2x        ✗  Exponent distributes over + and -
x^2 - 2x + 9           applied to (x + 3)^2, the rule (a + b)^n = a^n + b^n
                       gives x^2 + 3^2 - 2x, which matches your line 2.
```

## Who it's for

Few students will type several lines of algebra just to get feedback. So
Misstep is built to sit behind tools where the working already exists:

1. **Homework and practice platforms** that already ask for step-by-step
   answers send each student's working to Misstep in the background
   (`POST /api/check_batch`) and get back the first wrong line and the
   misconception, for instant feedback or a teacher's class summary ("12
   students squared a bracket term by term"). The student types nothing new.
2. **Handwritten working (experimental):** an image of written working is
   split into lines and read by a small handwriting model trained for this
   project, then checked. See "Reading handwriting" below for how well it
   works, which is the honest limit of this feature.
3. **A web page** where a student or tutor can paste working directly.

## Reading handwriting (experimental)

An off-the-shelf open maths OCR model (pix2tex/LaTeX-OCR, MIT) read **1 of
100** real handwritten expressions correctly in our test, because it was
trained on printed formulas. So we trained our own small reader for this
project:

- **Model:** a CNN encoder with 2D positional encoding and a 3-layer
  Transformer decoder (3.8 M parameters), trained from scratch on a 4-core CPU
  for 2.6 hours (`hw/train.py`).
- **Data:** Google's MathWriting dataset (CC BY-NC-SA 4.0), restricted to
  school-algebra symbols: 46,390 human-written and 46,465 synthetic training
  inks. The model was chosen on the validation split.
- **Test:** the 839 human-written MathWriting test inks in that symbol set,
  run once with the chosen model.

| Test (839 unseen human-written expressions) | Result |
|---|---|
| Read exactly right | 31.3% |
| Read as the same maths (equal expression or same solutions) | 33.7% |
| Pages of 2-4 lines split into the right number of lines | 90.0% |
| Pages where every line was read right | 5.3% |

That is not good enough to check working without a human look, so the web
page shows what it read and asks the student to fix any line before checking.
These inks were written with a digital pen or finger and drawn as images; we
have **not** tested camera photos of paper, which will likely do worse.
The model weights in `hw_model/` are trained on CC BY-NC-SA 4.0 data and are
shared under the same licence (non-commercial, share-alike).

## Why not just ask a chatbot?

Large language models are poor at locating the first wrong step in a chain of
reasoning, even when they can fix it once told where it is (Tyen et al., 2024,
*LLMs cannot find reasoning errors, but can correct them given the error
location*, arXiv:2311.08516). MalruleLib (Chen, Liu & Sonkar, ACL 2026,
arXiv:2601.03217) reports that models from 4B to 120B parameters drop from
about 66% accuracy when solving problems to about 40% when predicting the
answer a student with a given misconception would give.

Misstep takes the opposite approach. Each misconception is a small,
deliberately wrong rewrite rule (an idea that goes back to Brown and Burton's
BUGGY, 1978). Misstep:

1. parses each line into its own expression tree, keeping the structure the
   student wrote (SymPy alone would turn `2 + 6` into `8` immediately);
2. checks each step against the previous one symbolically (expressions) or by
   comparing solution sets (equations and inequalities), allowing the rounding
   the student showed;
3. at the first wrong step, applies every wrong rule at every place in the
   previous line, evaluates the result correctly, and keeps the rules whose
   output matches the student's line;
4. shows the rule, the part of the line it acted on, the correct rule, and a
   fresh practice problem with new numbers.

If no wrong rule reproduces the step, Misstep says the step is wrong and does
not invent a reason.

## What it covers

50 misconceptions (44 rewrite rules and 6 answer-level checks, all listed in
`misstep/malrules.py` and by `GET /api/misconceptions`) across absolute value,
exponents, radicals, fractions, negative numbers, like terms, order of
operations, decimals, factoring, distribution, and linear equations and
inequalities. Tick "Final answer must be fully factored" to also check that a
factorisation is complete.

## Closest existing work

- **Cognitive Tutor / MATHia** (Carnegie Learning): the classic approach.
  Model tracing checks each step against correct and buggy production rules,
  but only inside problems authored for the tutor. Misstep checks free-form
  working that the student types for any problem it can parse.
- **Feldman et al., CHI 2018** (Microsoft Research), *Automatic Diagnosis of
  Students' Misconceptions in K-8 Mathematics*: matches a wrong final answer
  to buggy procedures for arithmetic. Misstep works line by line on
  algebra, compares equations and inequalities by solution set, allows for
  the rounding a student shows, and generates a practice problem.
- **CheckMySteps** (Skycak, 2019): flags wrong algebra steps with SymPy and
  coarse mistake classes. Misstep names the specific misconception and the
  part of the line it acted on.
- **MalruleLib** (ACL 2026): a benchmark of executable misconceptions for
  testing LLMs, not a tutor. We use it only to measure Misstep.

## How well it works

This benchmark tests one step: from a problem straight to a wrong final
answer. Finding the first wrong line in longer working uses the same engine
and is covered by unit tests (`tests/`), but is not measured on a benchmark.

Measured on the public MalruleLib benchmark file (`data/raw_data.csv`), which
pairs generated problems with the answer a student holding a known
misconception would give. Misstep sees only the problem and that wrong answer.
It also sees the correct answer, to measure false alarms.

Rows with `problem_hash % 10 < 3` were used while writing the rules (dev);
the numbers below are on the remaining rows (test), run once after the rules
were frozen.

| Test split | Result |
|---|---|
| Rows with a wrong answer | 3,501 |
| Rows Misstep can read (no word problems or comparisons) | 1,134 (32%) |
| Wrong answers flagged as wrong | 99.9% |
| Correct answers accepted as correct | 94.4% |
| Misconception named correctly (top 1), all readable rows | 52.1% |
| Misconception named correctly, readable rows whose misconception is in the library | 67.0% (591 of 882) |
| When Misstep names a misconception, it is the right one | 90.5% |
| Misconception named correctly, as a share of all 3,501 rows | 16.9% |

Limitations, honestly:

- **Synthetic students.** MalruleLib answers are generated by code, not
  collected from real students. Real working is messier.
- **Word problems are out of scope.** Two thirds of the benchmark rows are
  word problems, comparisons or statistics questions that Misstep cannot read.
- **False alarms.** 5.6% of the benchmark's correct answers are flagged as
  wrong. In the dev split, the ones we looked at came from the benchmark
  rounding its own intermediate steps, and a few listed "correct" answers
  that don't check out (for example 28 - (-1) + (-1) given as 29).
- **One mistake per step.** If a single line hides two different
  misconceptions, Misstep flags the line but usually cannot name both.
- **Some answers are ambiguous.** `24 - (-35) = -11` can come from more than
  one misconception; Misstep lists every rule that reproduces the step.
- **The rules were written with the MalruleLib list of misconception names in
  view**, and the dev split was used to fix parsing and label mapping. The test
  split was not used for any change. After an independent review we fixed
  input bugs and added four misconceptions, then reran both splits; the
  numbers above are from that rerun.
- The LLM figures quoted above are from the cited papers, not measured here,
  and the MalruleLib task (predicting a student's answer) is not the same task
  as Misstep's (naming the misconception from the answer).

Reproduce:

```bash
pip install -r requirements.txt
git clone https://github.com/sonkar-lab/malrulelib /tmp/malrulelib
python eval/run_malrulelib.py --csv /tmp/malrulelib/data/raw_data.csv --split test --out eval/results_test.json
```

No MalruleLib code or data is included in this repository; the script only
reads the CSV. MalruleLib is under its own non-commercial licence.

## API for platforms

```bash
curl -s localhost:8000/api/check_batch -H 'Content-Type: application/json' -d '{
  "items": [
    {"id": "student-17", "lines": ["(x + 3)^2", "x^2 + 9"]},
    {"id": "student-18", "lines": ["2(x + 3)", "2x + 6"]}
  ]}'
# {"results": [
#   {"id": "student-17", "first_wrong_line": 1, "misconception": "exponent_distributes_over_addition", ...},
#   {"id": "student-18", "first_wrong_line": null, "misconception": null, ...}]}
```

`POST /api/check` returns the full explanation and a practice problem for one
piece of working; `GET /api/misconceptions` lists the library.

## Run it

```bash
pip install -r requirements.txt
pip install -r requirements-handwriting.txt   # optional, for photo input
uvicorn misstep.app:app --port 8000
# open http://localhost:8000
python -m pytest -q
```

Runs on a laptop CPU with no API keys or GPU. Run locally, a student's
working never leaves their machine.

## How it was built

Built from 20 December 2026 with Claude (Anthropic) as an AI coding assistant,
which the ForgeHacks rules allow. Misstep is entered in ForgeHacks December 2026
and in Arbiter Hacks V1. The checking engine is symbolic AI (search over
executable student models); the handwriting reader is a neural network we
trained. It makes no LLM calls.

## Licence

MIT for the code in this repository (see `LICENSE`). The handwriting model
weights in `hw_model/` are CC BY-NC-SA 4.0, because they were trained on
MathWriting data (Google, CC BY-NC-SA 4.0).
