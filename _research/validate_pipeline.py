"""End-to-end validation of the graph retrieval path on a small corpus.

Builds a graph over a handful of filings, then checks that:
  1. the stored chunks map 1:1 onto the corpus passages,
  2. retrieve() returns passages (not only graph records),
  3. enough passages survive the context budget for a recall@10 measurement,
  4. the retrieved passages are the corpus passages, with their page ranges.

Run this before trusting a long build.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

logging.getLogger("selfgraph").setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proveit.corpus import load_documents, load_passages  # noqa: E402
from proveit.graph_system import GraphSystem  # noqa: E402

WS = Path(__file__).resolve().parent.parent
DOCS = 3


def main() -> None:
    passages = load_passages("dev")
    documents = load_documents("dev")

    keep = sorted(documents)[:DOCS]
    small_passages = [p for p in passages if p.doc_id in keep]
    small_docs = {d: documents[d] for d in keep}
    print(f"small corpus: {len(keep)} filings, {len(small_passages)} passages")

    graph_path = WS / "data" / "graph" / "validate.kuzu"
    system = GraphSystem(
        small_passages,
        graph_path=graph_path,
        level="balanced",
        seeds_tier="embeddings",
        documents=small_docs,
    )
    stats = system.build(reset=True, progress_every=1)
    print("build stats:", json.dumps(stats, indent=2)[:600])

    index = system.export_passage_index()
    print(f"passage index: {len(index)} entries (corpus has {len(small_passages)})")

    # --- retrieval ---------------------------------------------------------
    question = "What was Corning's working capital in fiscal 2022?"
    for budget in (4000, 12000, 24000):
        result = system.retrieve(
            "probe", question, k=10, depth=2, budget_tokens=budget, passage_k=60
        )
        passages_returned = sum(1 for r in result.ranked)
        print(
            f"budget={budget:6d} -> {passages_returned:3d} passages, "
            f"reason={result.reason}, tiers={result.tiers}"
        )
        if passages_returned:
            first = result.ranked[0]
            print(f"    first: {first[0]} pages {first[2]}-{first[3]}")
            print(f"    text:  {first[1][:110]}")

    # --- map back to corpus ------------------------------------------------
    result = system.retrieve("probe", question, k=10, depth=2, budget_tokens=24000, passage_k=60)
    mapped = []
    for chunk_id, text, page_start, page_end in result.ranked:
        corpus_id = index.get(chunk_id)
        if corpus_id is None:
            print("UNMAPPED CHUNK:", chunk_id)
            continue
        mapped.append(corpus_id)
    print(f"\nmapped {len(mapped)}/{len(result.ranked)} chunks back to corpus passages")
    known = {p.passage_id for p in small_passages}
    print("all mapped ids exist in corpus:", set(mapped) <= known)
    system.close()


if __name__ == "__main__":
    main()
