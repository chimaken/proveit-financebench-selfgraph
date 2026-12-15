"""A demo a judge can run in one command.

Shows the difference between vector RAG and the SelfGraph graph on one real
FinanceBench question, with the passages each system retrieved and why.

    python -m proveit.demo --split dev

Needs the corpus and the graph to be built (see the README).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .corpus import load_documents, load_passages
from .evaluator import build_questions
from .graph_system import GraphSystem
from .metrics import content_tokens, evidence_units
from .vector_baseline import VectorBaseline

WORKSPACE = Path(__file__).resolve().parent.parent
GRAPH_DIR = WORKSPACE / "data" / "graph"


def main() -> None:
    parser = argparse.ArgumentParser(description="Show one question, side by side")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--question", default=None, help="question id, e.g. financebench_id_00005")
    parser.add_argument("--docs", type=int, default=6, help="filings to use (0 = all)")
    args = parser.parse_args()

    passages = load_passages(args.split)
    documents = load_documents(args.split)
    questions = build_questions(args.split)

    if args.docs:
        from collections import Counter

        counts = Counter(q.doc_name for q in questions)
        keep = [doc for doc, _ in counts.most_common(args.docs)]
        passages = [p for p in passages if p.doc_id in keep]
        documents = {d: documents[d] for d in keep}
        questions = [q for q in questions if q.doc_name in keep]

    if args.question:
        questions = [q for q in questions if q.question_id == args.question]
        if not questions:
            print(f"No question {args.question}", file=sys.stderr)
            sys.exit(1)
    question = questions[0]

    graph_path = GRAPH_DIR / f"{args.split}_graph.kuzu"
    index_path = GRAPH_DIR / f"{args.split}_passage_index.json"
    if not graph_path.exists() or not index_path.exists():
        # A subset graph, built from the filings with the most questions, is
        # used when the full split's graph is not built yet.
        graph_path = GRAPH_DIR / "mini_graph.kuzu"
        index_path = GRAPH_DIR / "mini_passage_index.json"
        args.docs = args.docs or 6
    if not graph_path.exists() or not index_path.exists():
        print(
            "The graph is not built. Run:\n"
            f"  python -m proveit.bakeoff build-graph --split {args.split} --reset",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=" * 78)
    print(f"Question: {question.question}")
    print(f"Filing:   {question.doc_name}")
    print("=" * 78)

    # --- vector -----------------------------------------------------------
    baseline = VectorBaseline(passages)
    baseline.build_index()
    query = np.asarray(baseline.embedder._embed_sync([question.question])[0], dtype=np.float32)
    scores = baseline.matrix @ query
    order = np.argsort(-scores)[:10]
    vector_ranked = [
        (
            passages[int(i)].passage_id,
            passages[int(i)].text,
            passages[int(i)].page_start,
            passages[int(i)].page_end,
        )
        for i in order
    ]

    # --- graph ------------------------------------------------------------
    system = GraphSystem(
        passages,
        graph_path=graph_path,
        documents=documents,
    )
    system.passage_index = json.loads(index_path.read_text(encoding="utf-8"))
    graph_ranked = system.retrieve(
        question.question_id,
        question.question,
        k=10,
        depth=2,
        budget_tokens=4000,
        passage_k=40,
    ).ranked
    system.close()

    # --- score ------------------------------------------------------------
    units = question.gold.units
    by_id = {p.passage_id: p for p in passages}

    def found(ranked):
        hits = 0
        for unit in units:
            for passage_id, _text, _s, _e in ranked[:10]:
                tokens = content_tokens(by_id[passage_id].text)
                if len(unit & tokens) / len(unit) >= 0.8:
                    hits += 1
                    break
        return hits, len(units)

    v_hits, v_total = found(vector_ranked)
    g_hits, g_total = found(graph_ranked)

    print()
    print(f"Evidence units: {len(units)}")
    print()
    print("vector_dense top 10:")
    for rank, (passage_id, _text, start, end) in enumerate(vector_ranked, start=1):
        print(f"  {rank:2d}. {passage_id}  pages {start}-{end}")
    print(f"  -> {v_hits}/{v_total} evidence units found, recall@10 = {v_hits / max(1, v_total):.3f}")
    print()
    print("graph_synonyms top 10:")
    for rank, (passage_id, _text, start, end) in enumerate(graph_ranked[:10], start=1):
        print(f"  {rank:2d}. {passage_id}  pages {start}-{end}")
    print(f"  -> {g_hits}/{g_total} evidence units found, recall@10 = {g_hits / max(1, g_total):.3f}")
    print()

    gold_pages = sorted(question.gold.pages)
    if gold_pages:
        def pages_covered(ranked):
            covered = set()
            for _passage_id, _text, start, end in ranked[:10]:
                covered.update(range(start, end + 1))
            return sorted(covered & set(gold_pages))

        print(f"Gold page(s): {gold_pages}")
        print(f"  vector covered: {pages_covered(vector_ranked)}")
        print(f"  graph  covered: {pages_covered(graph_ranked)}")

    print()
    print("The first evidence unit of the gold excerpt:")
    if units:
        for unit in list(units)[:3]:
            print(f"  - {' '.join(sorted(unit))[:120]}")


if __name__ == "__main__":
    main()
