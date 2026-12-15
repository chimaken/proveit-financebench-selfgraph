"""The bake-off: run both systems over the same questions and score them.

One command produces the headline table. Both systems receive:

* the same corpus (one passage set, built by ``proveit.corpus``),
* the same questions (a frozen split, hash-checked),
* the same top-k and the same context budget,
* the same embedding model.

The only difference is how a question is turned into passages.

Scoring is retrieval-level (recall@k, hit@k), which is the metric HydraDB
publishes for FinanceBench and which needs no language model. Answer-level
scoring is separate and only runs when an answer model is configured, so the
two can never be confused for one another.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .corpus import Passage, load_passages, load_split_rows
from .metrics import (
    GoldEvidence,
    GoldSet,
    bootstrap_ci,
    hit_at_k,
    page_accuracy_at_k,
    paired_comparison,
    recall_at_k,
)

WORKSPACE = Path(__file__).resolve().parent.parent
RESULTS_DIR = WORKSPACE / "results"

TOP_K = 10
KS = (1, 3, 5, 10)
CONTEXT_BUDGET_TOKENS = 4000
GRAPH_DEPTH = 2


@dataclass
class Question:
    """A question with its gold evidence."""

    question_id: str
    question: str
    doc_name: str
    company: str
    question_type: str
    answer: str
    gold: GoldSet


def build_questions(split: str, limit: int | None = None) -> list[Question]:
    """Load the frozen split and attach gold evidence to each question."""
    rows = load_split_rows(split)
    if limit:
        rows = rows[:limit]
    questions = []
    for row in rows:
        evidences = []
        for evidence in row.get("evidence", []):
            page = evidence.get("evidence_page_num")
            try:
                page_num = int(page) if page is not None else None
            except (TypeError, ValueError):
                page_num = None
            evidences.append(
                GoldEvidence(
                    doc_name=evidence.get("doc_name") or row["doc_name"],
                    page_num=page_num,
                    text=evidence.get("evidence_text", ""),
                )
            )
        questions.append(
            Question(
                question_id=row["financebench_id"],
                question=row["question"],
                doc_name=row["doc_name"],
                company=row.get("company", ""),
                question_type=row.get("question_type", "unknown"),
                answer=row.get("answer", ""),
                gold=GoldSet(question_id=row["financebench_id"], evidences=evidences),
            )
        )
    return questions


def score_system(
    name: str,
    questions: list[Question],
    retrieve,
    ks: tuple[int, ...] = KS,
) -> dict:
    """Run a retriever over every question and score it.

    ``retrieve(question)`` must return a list of
    ``(passage_id, text, page_start, page_end)`` ranked best first.
    """
    per_question = []
    for index, question in enumerate(questions, start=1):
        started = time.perf_counter()
        ranked = retrieve(question)
        elapsed = time.perf_counter() - started

        scores = {}
        for k in ks:
            scores[f"recall@{k}"] = recall_at_k(ranked, question.gold, k)
            scores[f"hit@{k}"] = hit_at_k(ranked, question.gold, k)
            scores[f"page@{k}"] = page_accuracy_at_k(ranked, question.gold, k)

        per_question.append(
            {
                "question_id": question.question_id,
                "question": question.question,
                "doc_name": question.doc_name,
                "company": question.company,
                "question_type": question.question_type,
                "scores": scores,
                "retrieved": [
                    {"passage_id": pid, "page_start": ps, "page_end": pe}
                    for pid, _, ps, pe in ranked[: max(ks)]
                ],
                "wall_seconds": elapsed,
            }
        )
        if index % 10 == 0 or index == len(questions):
            print(f"    {name}: {index}/{len(questions)}", flush=True)

    summary: dict = {"system": name, "n_questions": len(questions), "per_k": {}}
    for k in ks:
        for metric in ("recall", "hit", "page"):
            key = f"{metric}@{k}"
            values = [row["scores"][key] for row in per_question]
            mean, lo, hi = bootstrap_ci(values)
            summary["per_k"][key] = {"mean": mean, "ci_95": [lo, hi]}

    by_type: dict[str, list[float]] = {}
    for row in per_question:
        by_type.setdefault(row["question_type"], []).append(row["scores"]["recall@10"])
    summary["recall@10_by_question_type"] = {
        kind: sum(values) / len(values) for kind, values in sorted(by_type.items())
    }
    summary["mean_wall_seconds"] = sum(row["wall_seconds"] for row in per_question) / len(per_question)
    return {"summary": summary, "per_question": per_question}


def compare(systems: dict[str, dict], baseline: str = "vector_dense") -> dict:
    """Paired comparison of every system against the baseline."""
    out = {}
    base_rows = {row["question_id"]: row for row in systems[baseline]["per_question"]}
    for name, payload in systems.items():
        if name == baseline:
            continue
        rows = {row["question_id"]: row for row in payload["per_question"]}
        shared = [qid for qid in base_rows if qid in rows]
        for k in KS:
            key = f"recall@{k}"
            treatment = [rows[qid]["scores"][key] for qid in shared]
            control = [base_rows[qid]["scores"][key] for qid in shared]
            out[f"{name}_vs_{baseline}_{key}"] = paired_comparison(treatment, control)
    return out


def write_report(payload: dict, output: Path) -> None:
    """Write the JSON result and a markdown summary."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# FinanceBench retrieval bake-off", ""]
    lines.append(f"Split: {payload['split']}")
    lines.append(f"Questions: {payload['n_questions']}")
    lines.append(f"Corpus passages: {payload['n_passages']}")
    lines.append("")
    lines.append("## Recall@k")
    lines.append("")
    lines.append("| System | " + " | ".join(f"recall@{k}" for k in KS) + " | mean s |")
    lines.append("|---|" + "---|" * (len(KS) + 1))
    for name, summary in payload["systems"].items():
        cells = []
        for k in KS:
            entry = summary["per_k"][f"recall@{k}"]
            lo, hi = entry["ci_95"]
            cells.append(f"{entry['mean']:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(
            f"| `{name}` | " + " | ".join(cells) + f" | {summary['mean_wall_seconds']:.2f} |"
        )

    lines.append("")
    lines.append("## Hit@k")
    lines.append("")
    lines.append("| System | " + " | ".join(f"hit@{k}" for k in KS) + " |")
    lines.append("|---|" + "---|" * len(KS))
    for name, summary in payload["systems"].items():
        cells = [
            f"{summary['per_k'][f'hit@{k}']['mean']:.3f}" for k in KS
        ]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Page accuracy@k")
    lines.append("")
    lines.append("Share of the gold pages covered by the retrieved passages.")
    lines.append("")
    lines.append("| System | " + " | ".join(f"page@{k}" for k in KS) + " |")
    lines.append("|---|" + "---|" * len(KS))
    for name, summary in payload["systems"].items():
        cells = [
            f"{summary['per_k'][f'page@{k}']['mean']:.3f}" for k in KS
        ]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Paired comparison against `vector_dense`")
    lines.append("")
    lines.append("| Comparison | N | Better | Worse | Tied | Mean diff | 95% CI |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for key, stats in payload.get("paired", {}).items():
        lo, hi = stats["ci_95"]
        lines.append(
            f"| `{key}` | {stats['n']} | {stats['wins']} | {stats['losses']} | {stats['ties']} | "
            f"{stats['mean_diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
        )

    lines.append("")
    lines.append("## recall@10 by question type")
    lines.append("")
    kinds = sorted(
        {
            kind
            for summary in payload["systems"].values()
            for kind in summary["recall@10_by_question_type"]
        }
    )
    lines.append("| System | " + " | ".join(kinds) + " |")
    lines.append("|---|" + "---|" * len(kinds))
    for name, summary in payload["systems"].items():
        cells = [
            f"{summary['recall@10_by_question_type'].get(kind, 0.0):.3f}" for kind in kinds
        ]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
