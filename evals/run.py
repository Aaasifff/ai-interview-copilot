"""Check how well a model marks answers, against answers marked by hand.

    uv run python evals/run.py ollama:qwen2.5:7b ollama:llama3.2

"Agreement" is the share of key points where the model and the hand marking match. "Too kind"
counts points credited wrongly, and "too strict" counts points that were missed.
"""

import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from interview_copilot.config import Settings
from interview_copilot.graph import evaluate_answer, mark
from interview_copilot.mcp_server import QUESTIONS
from interview_copilot.service import make_llm

CASES = json.loads(Path(__file__).with_name("marking_cases.json").read_text("utf8"))


async def check(model: str) -> None:
    llm = make_llm(replace(Settings(), llm_model=model))
    await llm.ainvoke("Say ok.")  # load the model, so that loading is not timed
    total = kind = strict = 0
    started = time.perf_counter()
    for case in CASES:
        question = QUESTIONS[case["question_id"]]
        points = question["key_points"]
        result = await evaluate_answer(llm, question["question"], points, case["answer"])
        _, marked = mark(result, points, case["answer"])
        got = {i for i, p in enumerate(marked, 1) if p["covered"]}
        want = set(case["covered"])
        total, kind, strict = total + len(points), kind + len(got - want), strict + len(want - got)
        flag = "ok " if got == want else "BAD"
        print(f"  {flag} {case['question_id']:20} want {sorted(want)} got {sorted(got)}")
    seconds = (time.perf_counter() - started) / len(CASES)
    agreement = 1 - (kind + strict) / total
    print(
        f"{model}: agreement {agreement:.0%} of {total} points, "
        f"too kind {kind}, too strict {strict}, {seconds:.1f}s per answer\n"
    )


async def main() -> None:
    for model in sys.argv[1:] or [Settings().llm_model]:
        await check(model)


if __name__ == "__main__":
    asyncio.run(main())
