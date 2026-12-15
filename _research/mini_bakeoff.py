"""A small end-to-end bake-off, used to de-risk the full run.

Takes a handful of filings, builds a graph over them, builds the vector index
over the same passages, and runs the real scorer on the questions that belong
to those filings. If the graph does not beat the baseline here, the full run
will not help.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from pathlib import Path

logging.getLogger("selfgraph").setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proveit.corpus import load_documents, load_passages  # noqa: E402
from proveit.evaluator import build_questions, compare, score_system  # noqa: E402
from proveit.graph_system import GraphSystem  # noqa: E402
from proveit.vector_baseline import VectorBaseline  # noqa: E402

WS = Path(__file__).resolve().parent.parent
N_DOCS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
SEEDS = sys.argv[2] if len(sys.argv) > 2 else "synonyms"


def main() -> None:
    passages = load_passages("dev")
    documents = load_documents("dev")

    # Pick the filings with the most questions, so the mini run is meaningful.
    questions = build_questions("dev")
    from collections import Counter

    counts = Counter(q.doc_name for q in questions)
    keep = [doc for doc, _ in counts.most_common(N_DOCS)]
    mini_passages = [p for p in passages if p.doc_id in keep]
    mini_docs = {d: documents[d] for d in keep}
    mini_questions = [q for q in questions if q.doc_name in keep]
    print(
        f"mini corpus: {len(keep)} filings, {len(mini_passages)} passages, "
        f"{len(mini_questions)} questions"
    )

    # --- graph ---
    graph_path = WS / "data" / "graph" / "mini.kuzu"
    system = GraphSystem(
        mini_passages,
        graph_path=graph_path,
        level="balanced",
        seeds_tier=SEEDS,
        documents=mini_docs,
    )
    started = time.perf_counter()
    if graph_path.exists() and "--rebuild" not in sys.argv:
        print("reusing the existing mini graph")
    else:
        stats = system.build(reset=True, progress_every=2)
        print(f"graph built in {time.perf_counter() - started:.0f}s: {stats}")
    system.passage_index = system.export_passage_index()

    # --- vector ---
    baseline = VectorBaseline(mini_passages)
    baseline.build_index()

    # --- score ---
    systems = {}

    systems["vector_dense"] = score_system(
        "vector_dense",
        mini_questions,
        lambda q: baseline.retrieve(q.question_id, q.question, k=10).ranked,
    )

    def retrieve_graph(question):
        result = system.retrieve(
            question.question_id,
            question.question,
            k=10,
            depth=2,
            budget_tokens=4000,
            passage_k=40,
        )
        # GraphSystem.retrieve already resolves stored chunk ids back to corpus
        # passages, so these are directly scorable.
        return result.ranked

    systems[f"graph_{SEEDS}"] = score_system(f"graph_{SEEDS}", mini_questions, retrieve_graph)

    print()
    for name, payload in systems.items():
        s = payload["summary"]
        cells = " ".join(
            f"r@{k}={s['per_k'][f'recall@{k}']['mean']:.3f}" for k in (1, 3, 5, 10)
        )
        pages = " ".join(
            f"p@{k}={s['per_k'][f'page@{k}']['mean']:.3f}" for k in (1, 3, 5, 10)
        )
        print(f"{name:22s} {cells}  |  {pages}")

    print()
    for key, stats_pair in compare(systems).items():
        lo, hi = stats_pair["ci_95"]
        print(
            f"{key}: better={stats_pair['wins']} worse={stats_pair['losses']} "
            f"tied={stats_pair['ties']} diff={stats_pair['mean_diff']:+.3f} "
            f"CI=[{lo:+.3f}, {hi:+.3f}]"
        )

    payload = {
        "split": "dev-subset",
        "n_questions": len(mini_questions),
        "n_passages": len(mini_passages),
        "documents": keep,
        "systems": {name: p["summary"] for name, p in systems.items()},
        "paired": compare(systems),
        "results": systems,
    }
    out = WS / "results" / "devsubset_retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")

    system.close()
    print(f"\nfinished in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
