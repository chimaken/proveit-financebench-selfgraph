#!/usr/bin/env python3
"""Cross-platform entry point for the benchmark.

`make eval` is the documented command on Linux and macOS. On Windows, where
`make` is often not installed, this script does the same thing with no extra
tooling:

    python run_eval.py            # everything
    python run_eval.py retrieval  # retrieval only, no API key needed
    python run_eval.py answers    # the answer arm, needs OPENROUTER_API_KEY
    python run_eval.py test       # the test suite
    python run_eval.py corpus     # download the filings, cut the passages
    python run_eval.py graph      # build the SelfGraph knowledge graph
    python run_eval.py site       # regenerate the live results site

It prints how long each stage took and exits non-zero if a stage fails, so it
can be used in CI as well as by hand.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
PYTHON = sys.executable

STAGES: dict[str, list[str]] = {
    "retrieval": [
        "{python}", "-m", "proveit.bakeoff", "run",
        "--split", "{split}", "--docs", "{docs}",
        "--systems", "vector,graph",
        "--output", "results/{split}_retrieval.json",
    ],
    "answers": [
        "{python}", "-m", "proveit.answer_eval",
        "--split", "{split}", "--docs", "{docs}",
        "--model", "{model}",
        "--output", "results/{split}_answers.json",
    ],
    "site": [
        "{python}", "_research/write_results.py",
    ],
}

SITE_STEPS = [
    ["{python}", "_research/write_results.py"],
    ["{python}", "_research/write_site.py"],
]


def run(label: str, command: list[str], env: dict[str, str] | None = None) -> float:
    """Run one command, streaming its output. Returns the seconds it took."""
    print(f"\n=== {label} ===", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=WORKSPACE, env=env)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")
    print(f"--- {label} finished in {elapsed:.0f}s", flush=True)
    return elapsed


def main() -> None:
    args = sys.argv[1:]
    stage = args[0] if args else "all"

    split = os.environ.get("SPLIT", "dev")
    docs = os.environ.get("DOCS", "6")
    model = os.environ.get("MODEL", "openai/gpt-4o-mini")

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")

    def expand(template: list[str]) -> list[str]:
        return [part.format(python=PYTHON, split=split, docs=docs, model=model) for part in template]

    if stage == "test":
        run("test", [PYTHON, "-m", "pytest", "tests/", "-q", "--basetemp=.pytest_tmp"])
        return

    if stage == "corpus":
        run("corpus", [PYTHON, "-m", "proveit.bakeoff", "prepare", "--split", split])
        return

    if stage == "graph":
        run("graph", [PYTHON, "-m", "proveit.bakeoff", "build-graph", "--split", split, "--reset"])
        return

    if stage == "site":
        total = 0.0
        for step in SITE_STEPS:
            total += run(step[-1], expand(step), env)
        print(f"\nsite regenerated in {total:.0f}s")
        return

    stages = ["retrieval", "answers", "site"] if stage == "all" else [stage]
    if stage not in STAGES and stage != "all":
        raise SystemExit(f"unknown stage {stage!r}; choose from all, {', '.join(STAGES)}, test, corpus, graph, site")

    if stage == "answers" or stage == "all":
        if not os.environ.get("OPENROUTER_API_KEY"):
            print(
                "OPENROUTER_API_KEY is not set.\n"
                "The answer arm needs it. The retrieval arm does not: "
                "run `python run_eval.py retrieval` for that.",
                file=sys.stderr,
            )
            if stage == "answers":
                raise SystemExit(2)
            stages = ["retrieval", "site"]

    timings = {}
    for name in stages:
        timings[name] = run(name, expand(STAGES[name]), env)

    print("\n=== timings ===")
    for name, seconds in timings.items():
        print(f"  {name:12s} {seconds:7.0f}s")
    print(f"  {'total':12s} {sum(timings.values()):7.0f}s")


if __name__ == "__main__":
    main()
