"""The answer bake-off: same LLM, same prompt, different passages.

This is the arm that answers "does finding the evidence change the answer?".

For every question, both systems' retrieved passages are put through the
**same** prompt and the **same** local model, and the answers are scored with
the standard FinanceBench metrics (exact match, token F1, citation recall).

The output is the table the submission needs: accuracy, cost per question and
latency per question for each system.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from .answering import (
    DEFAULT_ANSWER_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    AnswerResult,
    LocalAnswerModel,
    build_answer_model,
    build_context,
    score_answer,
)
from .corpus import load_documents, load_passages
from .evaluator import build_questions
from .graph_system import GraphSystem
from .metrics import bootstrap_ci, paired_comparison
from .vector_baseline import VectorBaseline

WORKSPACE = Path(__file__).resolve().parent.parent
GRAPH_DIR = WORKSPACE / "data" / "graph"


# The evaluation subset: the filings with the most dev questions. It is
# pinned here rather than recomputed, so the subset that the published
# numbers were measured on cannot drift when the corpus is rebuilt.
EVAL_SUBSET = (
    "AMD_2022_10K",
    "AMERICANEXPRESS_2022_10K",
    "BESTBUY_2024Q2_10Q",
    "BOEING_2022_10K",
    "PEPSICO_2022_10K",
    "Pfizer_2023Q2_10Q",
)


def _pick_questions(questions, docs: int):
    """Take the questions whose filings are in the evaluation subset.

    Returns the questions, the filings they use, and the filing list.
    """
    if not docs:
        return questions, None, None
    keep = list(EVAL_SUBSET)[:docs]
    return [q for q in questions if q.doc_name in set(keep)], keep, keep


def run(
    split: str = "dev",
    docs: int = 6,
    model_name: str = DEFAULT_ANSWER_MODEL,
    limit: int | None = None,
    out_path: Path | None = None,
    k: int = 10,
    provider: str = "auto",
) -> dict:
    """Run the answer bake-off and write the results."""
    all_passages = load_passages(split)
    documents = load_documents(split)
    questions = build_questions(split)
    questions, keep, keep_docs = _pick_questions(questions, docs)
    if limit:
        questions = questions[:limit]

    # The corpus is the subset the questions are drawn from, so the embedding
    # index covers only what is actually searched.
    if keep_docs:
        passages = [p for p in all_passages if p.doc_id in set(keep_docs)]
        documents = {d: documents[d] for d in keep_docs if d in documents}
    else:
        passages = all_passages
    print(f"questions: {len(questions)} | corpus: {len(passages)} passages", flush=True)

    # --- vector index (shared) --------------------------------------------
    baseline = VectorBaseline(passages)
    baseline.build_index()
    print("vector index ready", flush=True)

    # --- graph ------------------------------------------------------------
    # The graph is the subset graph, built from the same passages.
    graph_path = GRAPH_DIR / "mini_graph.kuzu"
    index_path = GRAPH_DIR / "mini_passage_index.json"
    if not graph_path.exists() or not index_path.exists():
        print(
            "The evaluation graph is missing. Run: make graph", file=sys.stderr
        )
        sys.exit(1)
    system = GraphSystem(passages, graph_path=graph_path, documents=documents)
    system.passage_index = json.loads(index_path.read_text(encoding="utf-8"))
    print(f"graph ready ({len(system.passage_index)} passages indexed)", flush=True)

    # --- answer model -----------------------------------------------------
    model = build_answer_model(model_name, provider=provider)
    print(f"loading the answer model ({model_name}) ...", flush=True)
    if hasattr(model, "_load"):
        model._load()
    model_info = model.describe()
    print(f"model ready: {model_info}", flush=True)

    results: dict[str, list[AnswerResult]] = {"vector_dense": [], "graph_synonyms": []}

    for index, question in enumerate(questions, start=1):
        # vector passages
        vector_ranked = baseline.retrieve(question.question_id, question.question, k=k).ranked
        # graph passages
        graph_ranked = system.retrieve(
            question.question_id, question.question, k=k, depth=2, budget_tokens=4000, passage_k=40
        ).ranked

        for label, ranked in (("vector_dense", vector_ranked), ("graph_synonyms", graph_ranked)):
            context = build_context(ranked, limit=k)
            try:
                text, prompt_tokens, completion_tokens, seconds, cost = model.answer(
                    question.question, context
                )
                error = None
            except Exception as exc:  # noqa: BLE001 - one failure must not kill the run
                text, prompt_tokens, completion_tokens, seconds, cost = "", 0, 0, 0.0, 0.0
                error = f"{type(exc).__name__}: {exc}"
            scores = score_answer(text, question.answer)
            results[label].append(
                AnswerResult(
                    question_id=question.question_id,
                    system=label,
                    answer=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                    seconds=seconds,
                    error=error,
                    passages=[p[0] for p in ranked[:k]],
                    **scores,
                )
            )

        if index % 5 == 0 or index == len(questions):
            v = results["vector_dense"][-1]
            g = results["graph_synonyms"][-1]
            print(
                f"  {index}/{len(questions)} "
                f"vector em={v.exact_match:.0f} f1={v.token_f1:.2f} | "
                f"graph em={g.exact_match:.0f} f1={g.token_f1:.2f} "
                f"({v.seconds + g.seconds:.1f}s)",
                flush=True,
            )

    system.close()

    # --- summary ----------------------------------------------------------
    payload = {
        "split": split,
        "documents": keep_docs,
        "n_questions": len(questions),
        "n_passages": len(passages),
        "top_k": k,
        "model": model_info,
        "systems": {},
        "results": {},
    }

    for label, rows in results.items():
        em = [r.exact_match for r in rows]
        f1 = [r.token_f1 for r in rows]
        cite = [r.citation_recall for r in rows]
        em_mean, em_lo, em_hi = bootstrap_ci(em)
        f1_mean, f1_lo, f1_hi = bootstrap_ci(f1)
        cite_mean, cite_lo, cite_hi = bootstrap_ci(cite)
        latencies = [r.seconds for r in rows]
        prompt_tokens = sum(r.prompt_tokens for r in rows)
        completion_tokens = sum(r.completion_tokens for r in rows)
        payload["systems"][label] = {
            "n_questions": len(rows),
            "exact_match": em_mean,
            "exact_match_ci_95": [em_lo, em_hi],
            "token_f1": f1_mean,
            "token_f1_ci_95": [f1_lo, f1_hi],
            "citation_recall": cite_mean,
            "citation_recall_ci_95": [cite_lo, cite_hi],
            "latency_seconds_mean": statistics.mean(latencies) if latencies else 0.0,
            "latency_seconds_p95": sorted(latencies)[int(0.95 * len(latencies)) - 1] if latencies else 0.0,
            "prompt_tokens_total": prompt_tokens,
            "completion_tokens_total": completion_tokens,
            "tokens_per_question": (prompt_tokens + completion_tokens) / len(rows) if rows else 0.0,
            "cost_usd_total": sum(r.cost_usd for r in rows),
            "cost_usd_per_question": sum(r.cost_usd for r in rows) / len(rows) if rows else 0.0,
            "errors": sum(1 for r in rows if r.error),
        }
        payload["results"][label] = [
            {
                "question_id": r.question_id,
                "answer": r.answer,
                "exact_match": r.exact_match,
                "token_f1": r.token_f1,
                "citation_recall": r.citation_recall,
                "seconds": r.seconds,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost_usd": r.cost_usd,
                "error": r.error,
                "passages": r.passages,
            }
            for r in rows
        ]

    # paired comparison on exact match and token F1
    payload["paired"] = {}
    for metric in ("exact_match", "token_f1", "citation_recall"):
        treatment = [getattr(r, metric) for r in results["graph_synonyms"]]
        control = [getattr(r, metric) for r in results["vector_dense"]]
        payload["paired"][metric] = paired_comparison(treatment, control)

    out_path = out_path or (WORKSPACE / "results" / f"{split}_answers.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_path}")
    for label, summary in payload["systems"].items():
        print(
            f"{label:16s} EM={summary['exact_match']:.3f} "
            f"F1={summary['token_f1']:.3f} "
            f"cite={summary['citation_recall']:.3f} "
            f"latency={summary['latency_seconds_mean']:.2f}s/question "
            f"cost=${summary['cost_usd_per_question']:.6f}/question"
        )
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Answer bake-off: same LLM, same prompt")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--docs", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=DEFAULT_OPENROUTER_MODEL)
    parser.add_argument(
        "--provider",
        choices=["auto", "openrouter", "local"],
        default="auto",
        help="auto uses OpenRouter when OPENROUTER_API_KEY is set, else a local model",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    run(
        split=args.split,
        docs=args.docs,
        model_name=args.model,
        limit=args.limit,
        out_path=Path(args.output) if args.output else None,
        k=args.top_k,
        provider=args.provider,
    )


if __name__ == "__main__":
    main()
