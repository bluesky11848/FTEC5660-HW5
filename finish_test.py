"""Evaluate the saved instructions and update the public-test report."""
from pathlib import Path

import hw5


def main():
    hw5.load_env_file()
    desk = hw5.load_desk(Path("public_desk"))
    prompt = Path("best_instructions.txt").read_text(encoding="utf-8")
    llm, _ = hw5.make_llms(5 * len(desk["test"]))
    accuracy, rows = hw5.score(llm, prompt, desk["test"])
    if not any(r["model_answer"] is not None for r in rows):
        raise SystemExit("No numeric answers returned. Check the API key and connection.")
    hw5.write_results(rows, Path("results.csv"))
    summary = f"{sum(r['correct'] for r in rows)}/{len(rows)} ({accuracy:.1f}%)"
    detail = [f"Public test accuracy: **{summary}**."]
    wrong = next((r for r in rows if not r["correct"]), None)
    if wrong:
        detail.extend(["", f"**{wrong['id']}** — {wrong['question']}", "",
                       f"Analyst answer: {wrong['model_answer']}. Desk answer: {wrong['correct_answer']}.",
                       "", "Source report:", "", "```text", wrong["report"], "```", "",
                       "Review the table and explain the discrepancy here."])
    else:
        detail.append("All public test questions passed the grading tolerance.")
    file = Path("README.md")
    original = file.read_text(encoding="utf-8")
    before, rest = original.split("<!-- test-start -->", 1)
    _, after = rest.split("<!-- test-end -->", 1)
    file.write_text(before + "<!-- test-start -->\n" + "\n".join(detail)
                    + "\n<!-- test-end -->" + after, encoding="utf-8")
    print("Public test:", summary)


if __name__ == "__main__":
    main()
