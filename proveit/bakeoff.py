"""Command line entry point for the FinanceBench retrieval bake-off.

    # 1. build the corpus (downloads the filings, no API calls)
    python -m proveit.bakeoff prepare --split dev

    # 2. build the SelfGraph knowledge graph (deterministic, no LLM)
    python -m proveit.bakeoff build-graph --split dev

    # 3. run the bake-off
    python -m proveit.bakeoff run --split dev --output results/dev.json

The test split refuses to run unless --final is passed, so a test result can
only be produced after the configuration has been locked.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .corpus import build_corpus, load_documents, load_passages
from .evaluator import CONTEXT_BUDGET_TOKENS, GRAPH_DEPTH, TOP_K, build_questions, compare, score_system, write_report

WORKSPACE = Path(__file__).resolve().parent.parent
RESULTS_DIR = WORKSPACE / "results"
GRAPH_DIR = WORKSPACE / "data" / "graph"


def _restrict_to_subset(passages, questions, docs: int):
    """Restrict the corpus and the questions to the evaluation subset.

    The subset is the filings with the most dev questions, pinned in
    ``proveit.answer_eval.EVAL_SUBSET`` so the published numbers cannot drift
    when the corpus is rebuilt.
    """
    if not docs:
        return passages, questions, None
    from .answer_eval import EVAL_SUBSET

    keep = list(EVAL_SUBSET)[:docs]
    keep_set = set(keep)
    subset_passages = [p for p in passages if p.doc_id in keep_set]
    subset_questions = [q for q in questions if q.doc_name in keep_set]
    return subset_passages, subset_questions, keep


def cmd_prepare(args: argparse.Namespace) -> None:
    """Build the canonical passage corpus."""
    build_corpus(args.split, args.limit)


def passage_index_path(split: str) -> Path:
    """Where the chunk-id to corpus-passage index is written."""
    return GRAPH_DIR / f"{split}_passage_index.json"


def load_passage_index(split: str) -> dict[str, str]:
    """Read the chunk-id to corpus-passage index, if it has been built."""
    path = passage_index_path(split)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_build_graph(args: argparse.Namespace) -> None:
    """Insert the corpus into a SelfGraph knowledge graph."""
    from .graph_system import GraphSystem

    passages = load_passages(args.split)
    documents = load_documents(args.split)
    system = GraphSystem(
        passages,
        graph_path=GRAPH_DIR / f"{args.split}_graph.kuzu",
        level=args.level,
        seeds_tier=args.seeds,
        documents=documents,
    )
    print(f"Building graph from {len(passages)} passages (level={args.level}, seeds={args.seeds})")
    stats = system.build(reset=args.reset)
    print(json.dumps(stats, indent=2))
    index_path = passage_index_path(args.split)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index = system.export_passage_index()
    index_path.write_text(json.dumps(index), encoding="utf-8")
    print(f"Passage index: {len(index)} entries -> {index_path}")


def cmd_run(args: argparse.Namespace) -> None:
    """Run the bake-off and write the report."""
    if args.split == "test" and not args.final:
        print(
            "Refusing to run the test split without --final.\n"
            "The test split is only used once, after the configuration is locked.",
            file=sys.stderr,
        )
        sys.exit(2)

    all_passages = load_passages(args.split)
    all_questions = build_questions(args.split, args.limit)
    passages, questions, keep = _restrict_to_subset(all_passages, all_questions, args.docs)
    print(f"Corpus: {len(passages)} passages | Questions: {len(questions)}")
    if keep:
        print(f"Evaluation subset: {', '.join(keep)}")

    systems: dict[str, dict] = {}

    # --- vector baseline -------------------------------------------------
    # The index is built once and shared: the graph system ranks with the same
    # vectors, so both arms must see identical embeddings.
    baseline = None
    if "vector" in args.systems or "hybrid" in args.systems or "graph" in args.systems:
        from .vector_baseline import VectorBaseline

        baseline = VectorBaseline(passages)
        print("Building the dense vector index...")
        started = time.perf_counter()
        baseline.build_index()
        print(f"  index ready in {time.perf_counter() - started:.1f}s")

    if "vector" in args.systems:

        def retrieve_vector(question):
            return baseline.retrieve(question.question_id, question.question, k=TOP_K).ranked

        print("\nScoring vector_dense...")
        systems["vector_dense"] = score_system("vector_dense", questions, retrieve_vector)

    if "hybrid" in args.systems:

        def retrieve_hybrid(question):
            return baseline.retrieve_hybrid(question.question_id, question.question, k=TOP_K).ranked

        print("\nScoring vector_hybrid (dense + BM25)...")
        systems["vector_hybrid"] = score_system("vector_hybrid", questions, retrieve_hybrid)

    # --- selfgraph --------------------------------------------------------
    if "graph" in args.systems:
        from .graph_system import GraphSystem

        graph_path = GRAPH_DIR / f"{args.split}_graph.kuzu"
        index_path = passage_index_path(args.split)
        if args.docs:
            # The subset graph is the one built from the evaluation subset.
            graph_path = GRAPH_DIR / "mini_graph.kuzu"
            index_path = GRAPH_DIR / "mini_graph_passage_index.json"
        if not graph_path.exists():
            print(
                f"No graph at {graph_path}. Run: python -m proveit.bakeoff build-graph --split {args.split}",
                file=sys.stderr,
            )
            sys.exit(1)
        passage_index = load_passage_index(args.split)
        if args.docs:
            passage_index = (
                json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
            )
        if not passage_index:
            print(
                f"No passage index at {index_path}. Re-run build-graph for this split.",
                file=sys.stderr,
            )
            sys.exit(1)

        system = GraphSystem(
            passages,
            graph_path=graph_path,
            level=args.level,
            seeds_tier=args.seeds,
            passage_index=passage_index,
        )
        system.passage_index = passage_index

        def retrieve_graph(question):
            result = system.retrieve(
                question.question_id,
                question.question,
                k=TOP_K,
                depth=GRAPH_DEPTH,
                budget_tokens=CONTEXT_BUDGET_TOKENS,
                passage_k=max(TOP_K * 4, 40),
            )
            # GraphSystem.retrieve already resolves stored chunk ids back to
            # corpus passages, so these are directly scorable.
            return result.ranked

        print(f"\nScoring graph_{args.seeds} (SelfGraph)...")
        systems[f"graph_{args.seeds}"] = score_system(
            f"graph_{args.seeds}", questions, retrieve_graph
        )
        system.close()

    payload = {
        "split": args.split,
        "n_questions": len(questions),
        "n_passages": len(passages),
        "documents": keep,
        "top_k": TOP_K,
        "context_budget_tokens": CONTEXT_BUDGET_TOKENS,
        "graph_depth": GRAPH_DEPTH,
        "systems": {name: payload["summary"] for name, payload in systems.items()},
        "paired": compare(systems) if "vector_dense" in systems else {},
        "results": systems,
    }

    output = Path(args.output) if args.output else RESULTS_DIR / f"{args.split}_retrieval.json"
    write_report(payload, output)
    print(f"\nResults written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FinanceBench retrieval bake-off: SelfGraph vs vector RAG"
    )
    sub = parser.add_subparsers(dest="command")

    prep = sub.add_parser("prepare", help="Build the canonical passage corpus")
    prep.add_argument("--split", choices=["dev", "test"], default="dev")
    prep.add_argument("--limit", type=int, default=None)

    build = sub.add_parser("build-graph", help="Build the SelfGraph knowledge graph")
    build.add_argument("--split", choices=["dev", "test"], default="dev")
    build.add_argument("--level", default="balanced", choices=["light", "balanced", "max"])
    build.add_argument("--seeds", default="synonyms", choices=["bm25", "synonyms", "embeddings"])
    build.add_argument("--reset", action="store_true")

    run = sub.add_parser("run", help="Run the bake-off")
    run.add_argument("--split", choices=["dev", "test"], default="dev")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--output", default=None)
    run.add_argument("--systems", default="vector,hybrid,graph")
    run.add_argument("--level", default="balanced", choices=["light", "balanced", "max"])
    run.add_argument("--seeds", default="synonyms", choices=["bm25", "synonyms", "embeddings"])
    run.add_argument("--final", action="store_true", help="Required to run the test split")
    run.add_argument(
        "--docs",
        type=int,
        default=0,
        help="limit to the first N filings of the evaluation subset (0 = the whole split)",
    )

    args = parser.parse_args()
    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "build-graph":
        cmd_build_graph(args)
    elif args.command == "run":
        cmd_run(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
