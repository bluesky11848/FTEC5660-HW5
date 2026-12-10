#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Read the row labels, year headers, signs and table units before computing.
Return JSON only: {"formula": "<numeric arithmetic expression>", "answer": <number>}.
Substitute the actual values into the expression. Use +, -, *, /, **, abs and
parentheses. Preserve precision throughout. Use table units for amounts and
12.5 for 12.5%. Follow the desk instructions for the requested quantity."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer one question: one call, then the provided calculator.

    The model returns the expression it used, so calc() evaluates the numbers
    at full precision instead of trusting the model's arithmetic. The numeric
    field is only a fallback for a reply whose expression does not parse.
    """
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT,
                item["report"] + "\n\nQUESTION: " + item["question"])
    data = parse_json(reply)
    value = calc(data.get("formula", ""))
    return to_float(data.get("answer")) if value is None else value


def examples(rows: list[dict], round_no: int) -> list[str]:
    """The evidence one round shows the optimizer.

    Rows are grouped by question wording, so the optimizer sees a few mistakes
    of each kind instead of ten of the same kind, and one correct answer per
    kind so it knows which rules already work. The sample is seeded with the
    round number: reproducible, but a different slice in every round.
    """
    groups = {}
    for row in rows:
        words = row["question"].lower().split()
        kind = " ".join(words[:4]) if words[:2] == ["what", "was"] else words[0]
        groups.setdefault(kind, []).append(row)
    rng = random.Random(round_no)
    selected = []
    for group in groups.values():
        wrong = [r for r in group if not r["correct"]]
        right = [r for r in group if r["correct"]]
        selected.extend(rng.sample(wrong, min(3, len(wrong))))
        if right:
            selected.append(rng.choice(right))
    return [mistake_text(row) for row in selected]


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Hill-climb the analyst's instructions against the desk's own answers.

    One round: score the incumbent on learn to find its mistakes, show the
    optimizer a balanced sample of them, and pay for one full score of the new
    candidate on check. The candidate is kept only if it beats the incumbent
    there; a rejection keeps the incumbent and only changes the sample. Two
    consecutive rejections, perfect check accuracy, no learning mistakes, or
    18 minutes end the loop. Worst case is about 1,005 model calls, below the
    1,500 the runner allows.
    """
    best = INITIAL_INSTRUCTIONS
    best_score, _ = score(llm, best, check)      # the baseline: 100 calls
    history = []
    learn_rows = None                            # cached incumbent predictions
    misses = 0
    baseline = best_score
    started = time.monotonic()
    for n in range(1, max_rounds + 1):
        if best_score == 100 or time.monotonic() - started > 18 * 60:
            break
        if learn_rows is None:
            _, learn_rows = score(llm, best, learn)      # 80 calls
        if all(r["correct"] for r in learn_rows):
            break
        evidence = "\n\n".join(examples(learn_rows, n))
        # One optimizer call; it must return the whole prompt, not a patch.
        proposal = ask(llm_creative,
            "Write concise standalone analyst instructions. For each recurring question "
            "wording infer a formula by substituting table values and checking the desk "
            "number. Cross-check sign, denominator, time interval and scale. Correct "
            "examples constrain revisions. Keep supported rules and full precision. "
            "Use symbolic formulas, never company names, examples or IDs. Output only "
            "the complete revised instructions.",
            f"Current instructions:\n{best}\n\nAnswered learning examples:\n{evidence}").strip()
        evaluated = bool(proposal and proposal != best)
        candidate_score = score(llm, proposal, check)[0] if evaluated else None
        kept = evaluated and candidate_score > best_score
        if kept:
            best, best_score = proposal, candidate_score
            learn_rows = None        # the next round must re-measure on learn
            misses = 0
        else:
            misses += 1
        history.append(dict(round=n, baseline=baseline, check_score=candidate_score,
                            best_score=best_score, kept=kept, instructions=proposal))
        if misses == 2:
            break
    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
