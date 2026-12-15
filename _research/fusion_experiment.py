"""Which fusion rule lets the graph beat plain dense retrieval?

The mini bake-off showed the graph losing with a lexical walk, because the
baseline ranked passages with dense embeddings and the graph ranked them with
BM25. This script measures several ways of combining the two signals on the
mini corpus, so the configuration is chosen from measurements rather than from
a guess.

Run with the mini graph already built.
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
from proveit.evaluator import build_questions, score_system  # noqa: E402
from proveit.graph_system import GraphSystem  # noqa: E402
from proveit.metrics import hit_at_k, page_accuracy_at_k, recall_at_k  # noqa: E402
from proveit.vector_baseline import VectorBaseline  # noqa: E402

WS = Path(__file__).resolve().parent.parent
N_DOCS = 6


def main() -> None:
    passages = load_passages("dev")
    documents = load_documents("dev")
    questions = build_questions("dev")

    from collections import Counter

    counts = Counter(q.doc_name for q in questions)
    keep = [doc for doc, _ in counts.most_common(N_DOCS)]
    mini_passages = [p for p in passages if p.doc_id in keep]
    mini_docs = {d: documents[d] for d in keep}
    mini_questions = [q for q in questions if q.doc_name in keep]
    print(f"mini: {len(mini_passages)} passages, {len(mini_questions)} questions")

    system = GraphSystem(
        mini_passages,
        graph_path=WS / "data" / "graph" / "mini.kuzu",
        level="balanced",
        seeds_tier="synonyms",
        documents=mini_docs,
    )
    system.passage_index = system.export_passage_index()
    index = system.passage_index
    by_passage = {p.passage_id: p for p in mini_passages}
    position = {p.passage_id: i for i, p in enumerate(mini_passages)}

    baseline = VectorBaseline(mini_passages)
    baseline.build_index()
    matrix = baseline.matrix
    embedder = baseline.embedder

    # --- collect the signals per question ---------------------------------
    print("collecting signals...")
    signals = []
    for q in mini_questions:
        started = time.perf_counter()

        # dense
        query = np.asarray(embedder._embed_sync([q.question])[0], dtype=np.float32)
        dense_scores = matrix @ query
        dense_order = np.argsort(-dense_scores)

        # graph walk
        walk = system.retrieve(
            q.question_id,
            q.question,
            k=10,
            depth=2,
            budget_tokens=4000,
            passage_k=40,
        )
        walk_ids = [pid for pid, _, _, _ in walk.ranked]

        signals.append(
            {
                "question": q,
                "dense_order": dense_order,
                "dense_scores": dense_scores,
                "walk_ids": walk_ids,
                "seconds": time.perf_counter() - started,
            }
        )
    print(f"signals collected for {len(signals)} questions")

    def dense_list(signal, k=60):
        out = []
        for idx in signal["dense_order"][:k]:
            p = mini_passages[int(idx)]
            out.append((p.passage_id, p.text, p.page_start, p.page_end))
        return out

    def walk_list(signal, k=60):
        return [
            (pid, by_passage[pid].text, by_passage[pid].page_start, by_passage[pid].page_end)
            for pid in signal["walk_ids"][:k]
        ]

    def score(ranked_all):
        rec = [recall_at_k(ranked, s["question"].gold, 10) for s, ranked in zip(signals, ranked_all)]
        hit = [hit_at_k(ranked, s["question"].gold, 10) for s, ranked in zip(signals, ranked_all)]
        page = [page_accuracy_at_k(ranked, s["question"].gold, 10) for s, ranked in zip(signals, ranked_all)]
        return sum(rec) / len(rec), sum(hit) / len(hit), sum(page) / len(page)

    def report(name, builder):
        ranked_all = [builder(s) for s in signals]
        rec, hit, page = score(ranked_all)
        print(f"{name:42s} r@10={rec:.3f}  h@10={hit:.3f}  p@10={page:.3f}")
        return rec, ranked_all

    print()
    results = {}

    results["dense"] = report("dense only (baseline)", lambda s: dense_list(s))

    results["walk"] = report("graph walk only", lambda s: walk_list(s))

    def walk_first(s):
        out = []
        seen = set()
        for pid in s["walk_ids"]:
            if pid not in seen:
                seen.add(pid)
                out.append((pid, by_passage[pid].text, by_passage[pid].page_start, by_passage[pid].page_end))
        for entry in dense_list(s):
            if entry[0] not in seen:
                seen.add(entry[0])
                out.append(entry)
        return out

    results["walk_first"] = report("walk passages first, then dense", walk_first)

    def dense_first(s):
        out = []
        seen = set()
        for entry in dense_list(s):
            if entry[0] not in seen:
                seen.add(entry[0])
                out.append(entry)
        for pid in s["walk_ids"]:
            if pid not in seen:
                seen.add(pid)
                out.append((pid, by_passage[pid].text, by_passage[pid].page_start, by_passage[pid].page_end))
        return out

    results["dense_first"] = report("dense first, then walk passages", dense_first)

    def rrf(s, k_dense=30, k_walk=30, weight=1.0):
        dense_rank = {}
        for rank, idx in enumerate(s["dense_order"][:k_dense]):
            dense_rank[mini_passages[int(idx)].passage_id] = rank
        walk_rank = {pid: rank for rank, pid in enumerate(s["walk_ids"][:k_walk])}
        union = set(dense_rank) | set(walk_rank)
        fused = {}
        for pid in union:
            score = 0.0
            if pid in dense_rank:
                score += 1.0 / (60 + dense_rank[pid])
            if pid in walk_rank:
                score += weight * 1.0 / (60 + walk_rank[pid])
            fused[pid] = score
        ordered = sorted(fused.items(), key=lambda kv: -kv[1])
        out = []
        for pid, _ in ordered:
            p = by_passage[pid]
            out.append((pid, p.text, p.page_start, p.page_end))
        return out

    for weight in (0.5, 1.0, 2.0, 4.0):
        results[f"rrf_{weight}"] = report(
            f"RRF dense+walk (walk weight {weight})", lambda s, w=weight: rrf(s, weight=w)
        )

    # hybrid: dense top-k with walk passages injected above the cut
    def inject(s, cut=10, boost=30):
        dense = dense_list(s, k=cut)
        out = []
        seen = set()
        for entry in dense:
            seen.add(entry[0])
            out.append(entry)
        walk_only = [pid for pid in s["walk_ids"] if pid not in seen]
        for pid in walk_only[:boost]:
            p = by_passage[pid]
            out.append((pid, p.text, p.page_start, p.page_end))
        return out

    for cut in (5, 10, 20):
        results[f"inject_{cut}"] = report(
            f"dense top-{cut} + walk passages appended", lambda s, c=cut: inject(s, cut=c)
        )

    print()
    best = max(results.items(), key=lambda kv: kv[1][0])
    print(f"best rule: {best[0]} with recall@10 = {best[1][0]:.3f}")
    baseline_rec = results["dense"][0]
    print(f"dense baseline recall@10 = {baseline_rec:.3f}")

    # paired comparison for the best rule
    def paired(name):
        rec_t = [recall_at_k(ranked_all, s["question"].gold, 10) for s, ranked_all in zip(signals, results[name][1])]
        rec_c = [recall_at_k(dense_list(s), s["question"].gold, 10) for s in signals]
        from proveit.metrics import paired_comparison

        stats = paired_comparison(rec_t, rec_c)
        lo, hi = stats["ci_95"]
        print(
            f"{name} vs dense: better={stats['wins']} worse={stats['losses']} "
            f"tied={stats['ties']} diff={stats['mean_diff']:+.3f} CI=[{lo:+.3f}, {hi:+.3f}]"
        )

    for name in ("walk_first", "rrf_1.0", "rrf_2.0", "rrf_4.0", "inject_10"):
        if name in results:
            paired(name)

    system.close()


if __name__ == "__main__":
    main()
