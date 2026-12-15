"""Fast bake-off runner.

The evaluator opens the graph per question, which is slow. This runner keeps
one graph handle open, embeds every question once, and writes the same
result files the CLI writes, so the numbers are the CLI's numbers.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

logging.getLogger("selfgraph").setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from proveit.corpus import load_documents, load_passages  # noqa: E402
from proveit.evaluator import build_questions, compare, score_system  # noqa: E402
from proveit.graph_system import GraphSystem  # noqa: E402
from proveit.vector_baseline import VectorBaseline  # noqa: E402

WS = Path(__file__).resolve().parent.parent


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--docs", type=int, default=0, help="limit filings (0 = all)")
    parser.add_argument("--out", default=None)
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
    print(f"corpus: {len(passages)} passages | questions: {len(questions)}", flush=True)

    # --- vector index -----------------------------------------------------
    baseline = VectorBaseline(passages)
    started = time.perf_counter()
    baseline.build_index()
    print(f"index ready in {time.perf_counter() - started:.1f}s", flush=True)

    # --- graph ------------------------------------------------------------
    graph_path = WS / "data" / "graph" / f"{args.split}_graph.kuzu"
    index_path = WS / "data" / "graph" / f"{args.split}_passage_index.json"
    if not graph_path.exists() or not index_path.exists():
        print(f"No graph for {args.split}. Run build-graph first.", file=sys.stderr)
        sys.exit(1)

    system = GraphSystem(
        passages,
        graph_path=graph_path,
        level="balanced",
        seeds_tier="synonyms",
        documents=documents,
    )
    system.passage_index = json.loads(index_path.read_text(encoding="utf-8"))
    print(f"passage index: {len(system.passage_index)} entries", flush=True)

    # --- embed every question once ---------------------------------------
    query_vectors = np.asarray(
        baseline.embedder._embed_sync([q.question for q in questions]), dtype=np.float32
    )
    print("questions embedded", flush=True)

    # --- score ------------------------------------------------------------
    systems = {}

    def retrieve_vector(question):
        scores = baseline.matrix @ query_vectors[questions.index(question)]
        order = np.argsort(-scores)[:10]
        out = []
        for idx in order:
            p = passages[int(idx)]
            out.append((p.passage_id, p.text, p.page_start, p.page_end))
        return out

    started = time.perf_counter()
    systems["vector_dense"] = score_system("vector_dense", questions, retrieve_vector)
    print(f"vector scored in {time.perf_counter() - started:.1f}s", flush=True)

    def retrieve_graph(question):
        result = system.retrieve(
            question.question_id,
            question.question,
            k=10,
            depth=2,
            budget_tokens=4000,
            passage_k=40,
        )
        return result.ranked

    started = time.perf_counter()
    systems["graph_synonyms"] = score_system("graph_synonyms", questions, retrieve_graph)
    print(f"graph scored in {time.perf_counter() - started:.1f}s", flush=True)

    payload = {
        "split": args.split,
        "n_questions": len(questions),
        "n_passages": len(passages),
        "systems": {name: p["summary"] for name, p in systems.items()},
        "paired": compare(systems),
        "results": systems,
    }
    out = Path(args.out) if args.out else WS / "results" / f"{args.split}_retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")

    print()
    for name, summary in payload["systems"].items():
        cells = " ".join(
            f"r@{k}={summary['per_k'][f'recall@{k}']['mean']:.3f}" for k in (1, 3, 5, 10)
        )
        pages = " ".join(
            f"p@{k}={summary['per_k'][f'page@{k}']['mean']:.3f}" for k in (1, 3, 5, 10)
        )
        print(f"{name:22s} {cells}  |  {pages}")
    print()
    for key, stats in payload["paired"].items():
        lo, hi = stats["ci_95"]
        print(
            f"{key}: better={stats['wins']} worse={stats['losses']} tied={stats['ties']} "
            f"diff={stats['mean_diff']:+.3f} CI=[{lo:+.3f}, {hi:+.3f}]"
        )

    system.close()


if __name__ == "__main__":
    main()
