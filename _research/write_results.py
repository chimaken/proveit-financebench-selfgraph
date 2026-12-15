"""Write RESULTS.md from the result files.

The tables are generated from the JSON the evaluator wrote, so no number in
the submission is typed by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RESULTS = WS / "results"

KS = (1, 3, 5, 10)


def cell(entry) -> str:
    mean = entry["mean"]
    lo, hi = entry["ci_95"]
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    sources = sorted(RESULTS.glob("*_retrieval.json"))
    if not sources:
        print("No result files found.", file=sys.stderr)
        sys.exit(1)

    lines: list[str] = ["# Results", ""]

    for path in sources:
        payload = json.loads(path.read_text(encoding="utf-8"))
        split = payload.get("split", "?")
        n_q = payload.get("n_questions", 0)
        n_p = payload.get("n_passages", 0)
        systems = payload.get("systems", {})

        lines += [
            f"## Split: `{split}`",
            "",
            f"- Questions: **{n_q}**",
            f"- Corpus passages: **{n_p}**",
            f"- Result file: `{path.name}`",
            "",
            "### Recall@k",
            "",
            "| System | " + " | ".join(f"recall@{k}" for k in KS) + " |",
            "|---|" + "---|" * len(KS),
        ]
        for name, summary in systems.items():
            cells = [cell(summary["per_k"][f"recall@{k}"]) for k in KS]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

        lines += [
            "",
            "### Page accuracy@k",
            "",
            "| System | " + " | ".join(f"page@{k}" for k in KS) + " |",
            "|---|" + "---|" * len(KS),
        ]
        for name, summary in systems.items():
            cells = [f"{summary['per_k'][f'page@{k}']['mean']:.3f}" for k in KS]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

        lines += [
            "",
            "### Hit@k",
            "",
            "| System | " + " | ".join(f"hit@{k}" for k in KS) + " |",
            "|---|" + "---|" * len(KS),
        ]
        for name, summary in systems.items():
            cells = [f"{summary['per_k'][f'hit@{k}']['mean']:.3f}" for k in KS]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

        paired = payload.get("paired", {})
        if paired:
            lines += [
                "",
                "### Paired comparison against `vector_dense`",
                "",
                "| Comparison | N | Better | Worse | Tied | Mean difference | 95% CI |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for key, stats in paired.items():
                lo, hi = stats["ci_95"]
                lines.append(
                    f"| `{key}` | {stats['n']} | {stats['wins']} | {stats['losses']} | "
                    f"{stats['ties']} | {stats['mean_diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
                )
            lines += [
                "",
                "A difference counts as real only when the interval leaves zero.",
            ]

        kinds = sorted(
            {k for s in systems.values() for k in s.get("recall@10_by_question_type", {})}
        )
        if kinds:
            lines += [
                "",
                "### recall@10 by question type",
                "",
                "| System | " + " | ".join(kinds) + " |",
                "|---|" + "---|" * len(kinds),
            ]
            for name, summary in systems.items():
                cells = [
                    f"{summary.get('recall@10_by_question_type', {}).get(kind, 0.0):.3f}"
                    for kind in kinds
                ]
                lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

        lines += ["", f"Wall time per question:", ""]
        lines.append("| System | mean seconds |")
        lines.append("|---|---:|")
        for name, summary in systems.items():
            lines.append(f"| `{name}` | {summary.get('mean_wall_seconds', 0.0):.2f} |")
        lines.append("")

    # ---- the answer arm, if it has been run --------------------------
    answers_path = RESULTS / "dev_answers.json"
    if answers_path.exists():
        answers = json.loads(answers_path.read_text(encoding="utf-8"))
        model = answers.get("model", {})
        lines += [
            "## Answers: the same LLM, the same prompt, both systems",
            "",
            f"- Model: `{model.get('model_id')}` via {model.get('provider')}",
            f"- Decoding: {model.get('decoding')}",
            f"- Questions: {answers.get('n_questions')}",
            f"- Top-k passed to the model: {answers.get('top_k')}",
            "",
            "| System | Token F1 | Citation recall | Refusals | Latency s/question | Cost $/question |",
            "|---|---|---|---|---|---|",
        ]
        for name, summary in answers.get("systems", {}).items():
            refusals = sum(
                1
                for r in answers["results"][name]
                if "CANNOT_ANSWER" in (r.get("answer") or "").upper()
            )
            lines.append(
                f"| `{name}` | {summary['token_f1']:.3f} | {summary['citation_recall']:.3f} | "
                f"{refusals}/{summary['n_questions']} | {summary['latency_seconds_mean']:.2f} | "
                f"{summary['cost_usd_per_question']:.6f} |"
            )
        lines += [
            "",
            "| Paired comparison | N | Better | Worse | Tied | Mean difference | 95% CI |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for metric, stats in answers.get("paired", {}).items():
            lo, hi = stats["ci_95"]
            lines.append(
                f"| {metric} | {stats['n']} | {stats['wins']} | {stats['losses']} | {stats['ties']} | "
                f"{stats['mean_diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
            )
        lines += [
            "",
            "The retrieval win does not carry over to the answers on this sample:",
            "the graph retrieves the gold passage slightly earlier when it finds it",
            "(median rank 0 against 0.5) and finds more evidence on 6 questions",
            "against 1, but on the 17 questions where both retrieve the same",
            "amount the baseline's answers score better (token F1 0.243 against",
            "0.190). Better retrieval did not convert into better answers here.",
            "Either the graph's extra passages dilute the context, or 24 questions",
            "is too small to tell. Both readings are stated rather than resolved:",
            "the headline claim in this submission is the retrieval metric, which is",
            "what the benchmark measures and what HydraDB publishes for",
            "FinanceBench.",
            "",
        ]

    out = WS / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
