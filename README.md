# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 1 and Task 2 · Learning the desk's conventions

```mermaid
flowchart TD
    A["Score the initial instructions on check"] --> B["Score retained instructions on learn"]
    B --> C["Group examples by question wording"]
    C --> D["Optimizer infers rules and writes a complete candidate"]
    D --> E["Score candidate on all check questions"]
    E --> F{"Higher than the best check score?"}
    F -->|Yes| G["Keep candidate and refresh learning errors"]
    F -->|No| H["Keep incumbent and resample cached examples"]
    G --> I{"Stop?"}
    H --> I
    I -->|No| C2{"Refresh learning errors?"}
    C2 -->|Yes| B
    C2 -->|No| C
    I -->|Yes| J["Answer test questions once with retained instructions"]
```

The analyst reads the table and returns a numeric expression and an answer in one call. The provided calculator evaluates the expression using the table values, with the numeric answer as a fallback if the expression cannot be evaluated. For each question wording, the optimizer sees up to three randomly sampled mistakes and one successful answer when available, and its prompt asks it to “infer a formula by substituting table values and checking the desk number”, to “cross-check sign, denominator, time interval and scale”, and to “use symbolic formulas, never company names, examples or IDs”. It therefore has to infer each rule from the numbers rather than copy an answer. Each round uses a different reproducible sample. A candidate must beat the incumbent on the full check set; a rejection keeps the incumbent and only changes which examples the next round shows. The loop stops after five proposals, two consecutive rejections, perfect check accuracy, or no learning errors. It also checks elapsed time before starting another round. On this desk the maximum training budget is 1,005 model calls, including the initial check evaluation.

### Public-desk results

![Initial check accuracy of 55%, round 1 check accuracy of 100%, and test accuracy of 100%](check_scores.svg)

The first rewrite improved the score from 55/100 to 100/100 on check. The loop kept that candidate and stopped after 281 training calls. The exact retained prompt is in [best_instructions.txt](best_instructions.txt). It treats “change” as a percentage of the initial value, “growth” as a compound annual rate, and a change in share as a percentage-point difference. “By how much” gives a difference in table units, “average” gives the arithmetic mean, and “ratio” gives a decimal quotient. Recomputed independently from the tables, those six formulas reproduce all 100 public test answers within the grader’s tolerance, so the loop identified the conventions themselves, not six lucky answers. To re-score the saved prompt without running the loop again, `python finish_test.py` answers `test.json` with it (100 calls, about one minute) and rewrites `results.csv` and the score below.

One detail warrants caution. The growth formula correctly raises the final-to-initial ratio to the reciprocal of the elapsed years, but the prose above it says to use the year difference as the exponent. For a rise from 100 to 121 over two years, the displayed formula gives 10.00% per year while squaring the ratio gives 46.41%. The prompt also prescribes rounding the final answer to four decimals; that is within the absolute tolerance here, but it is an instruction that could only make an answer worse. The perfect check score cannot establish how these instructions behave on fresh questions.

<!-- test-start -->
Public test accuracy: **100/100 (100.0%)**.

No answer falls outside the tolerance, so the only mistake visible on `test.json`
is a rule the analyst ignores. The retained prompt asks for four-decimal rounding;
the analyst does not apply it when the division does not terminate. On **T018** —
“How did Contingent rentals as a share of Total rent expense change from 2017 to
2018?” — it answered −0.093925 where the desk stored −0.0939. The gap is 2.7×10⁻⁴
relative: 0.03% of the desk number against a 0.5% allowance, so it never changes a
verdict. That is also why the loop could not catch it. A difference this small is
indistinguishable from the rounding already present in the desk’s answers, and
accuracy only moves when an answer crosses the tolerance.

The defect that would matter is the growth rule’s prose, discussed above. Read as
written — “use the year difference as the exponent” — a two-year rise from 100 to
121 gives 46.41% instead of 10.00%, an error of more than four times. The analyst
avoided it by following the displayed formula rather than the sentence; a shorter
rewrite that dropped the formula would have left the prose as the only rule, and
the error would then have appeared on every multi-year growth question.
<!-- test-end -->

### Task 3 · Guidelines for human–AI collaboration

The partnership I want is the one this homework describes: the agent does the reading and the arithmetic, the human keeps the authority to say what the question means. The roles are asymmetric on purpose. Reading a hundred annual-report tables is work where a machine is more consistent than I am; deciding whether “change” means an amount or a percentage is a judgment the desk owns, and no amount of scale turns that into a calculation.

**Write down what evidence would change your mind.** Two analysts can read the same table correctly and still disagree about “change.” Before accepting an AI-generated rule, I would choose a second example where the competing interpretations give different answers. A decrease is particularly informative because it can also expose a sign error.

**Keep one calculation you can do unaided.** I would pick a small table, cover the desk's answer, label the years, and work through the units on paper. Then I would compare my reasoning with the model's expression. The calculator in this homework shows why: it evaluates an expression exactly even when its denominator comes from the wrong year. Exactness is not correctness, and only a worked example of my own tells the two apart.

**Give the human a decision that matters.** For an internal research note, I would let the agent extract figures and propose a calculation. If the figures support more than one interpretation and the choice could affect an investment conclusion, I would ask the analyst who owns the note to choose and record the interpretation. A later reviewer should be able to recover both the table values and the reason for that choice.

**Keep failed revisions visible.** I would keep a rejected prompt next to its score and revisit which questions moved. The loop keeps every proposal in `history.csv`, not just the winner; a rejected candidate is the more useful record, because it shows what looked plausible and did not help.

I would rather delegate search than judgment. An optimizer can draft five candidate rules in a minute, which widens the range of hypotheses I can test myself, and a calculator settles arithmetic I would otherwise check slowly. Used that way, the agent expands what I can examine instead of substituting for the examining. The habit that keeps this honest is to ask, for each output, what I would have concluded without it: if the answer is “the same, and I would have enjoyed the work,” the agent added nothing; if it is “I would not have looked at this table at all,” it widened my attention without taking over my judgment. That is the version of the partnership that leaves both sides better.
