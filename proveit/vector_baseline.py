"""Vector RAG baseline.

Plain dense retrieval over the canonical passage corpus: embed every passage
once, embed the question, take the k nearest passages by cosine similarity.

This is the system the graph has to beat. It is given the same passages, the
same embedding model and the same top-k as the graph system, and it is allowed
to see the whole corpus at once. Nothing is withheld from it.

A hybrid (dense + BM25) mode is available and reported as its own row, so a
reader can see how much of any win is dense-only versus lexical.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import Passage
from .embeddings import LocalEmbedder, get_embedder

WORKSPACE = Path(__file__).resolve().parent.parent
CACHE_DIR = WORKSPACE / "data" / "embeddings"


@dataclass
class RetrievalResult:
    """One question's ranked passages."""

    question_id: str
    ranked: list[tuple[str, str, int, int]]  # (passage_id, text, page_start, page_end)
    scores: list[float]
    wall_seconds: float = 0.0

    def top(self, k: int) -> list[tuple[str, str, int, int]]:
        return self.ranked[:k]


class VectorBaseline:
    """Dense retrieval over the passage corpus, with an optional BM25 fusion."""

    def __init__(
        self,
        passages: list[Passage],
        embedder: LocalEmbedder | None = None,
        cache_dir: Path | None = None,
        cache_tag: str = "minilm-l6-v2",
    ) -> None:
        self.passages = passages
        self.embedder = embedder or get_embedder()
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_tag = cache_tag
        self.matrix: np.ndarray | None = None
        self._bm25: tuple[dict[str, float], list[Counter]] | None = None

    # --- index -----------------------------------------------------------
    def _cache_path(self) -> Path:
        digest = hashlib_of_passages(self.passages)
        return self.cache_dir / f"{self.cache_tag}_{digest}.npy"

    def build_index(self, slice_size: int = 500) -> None:
        """Embed every passage once and cache the matrix on disk.

        The corpus is embedded in slices so the peak memory stays flat: the
        passages are long, and the graph build often runs at the same time.
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path()
        if cache_path.exists():
            self.matrix = np.load(cache_path)
            return

        import time

        started = time.perf_counter()
        vectors: list[list[float]] = []
        for start in range(0, len(self.passages), slice_size):
            batch = self.passages[start:start + slice_size]
            vectors.extend(self.embedder._embed_sync([p.text for p in batch]))
            print(
                f"  embedded {min(start + slice_size, len(self.passages))}/{len(self.passages)} "
                f"({time.perf_counter() - started:.0f}s)",
                flush=True,
            )
        self.matrix = np.asarray(vectors, dtype=np.float32)
        np.save(cache_path, self.matrix)

    # --- retrieval -------------------------------------------------------
    def retrieve(self, question_id: str, question: str, k: int = 10) -> RetrievalResult:
        """Rank every passage by cosine similarity to the question."""
        import asyncio
        import time

        if self.matrix is None:
            self.build_index()

        start = time.perf_counter()
        query_vector = np.asarray(
            asyncio.run(self.embedder.embed([question]))[0], dtype=np.float32
        )
        scores = self.matrix @ query_vector
        order = np.argsort(-scores)
        ranked = []
        top_scores = []
        for index in order[: max(k, 1)]:
            passage = self.passages[int(index)]
            ranked.append((passage.passage_id, passage.text, passage.page_start, passage.page_end))
            top_scores.append(float(scores[int(index)]))
        return RetrievalResult(
            question_id=question_id,
            ranked=ranked,
            scores=top_scores,
            wall_seconds=time.perf_counter() - start,
        )

    # --- optional hybrid --------------------------------------------------
    def _bm25_index(self, k1: float = 1.5, b: float = 0.75) -> tuple[dict[str, float], list[Counter]]:
        """Build (or reuse) an Okapi BM25 index over the passages."""
        if self._bm25 is not None:
            return self._bm25
        docs: list[Counter] = []
        doc_len: list[int] = []
        for passage in self.passages:
            tokens = tokenize(passage.text)
            counts = Counter(tokens)
            docs.append(counts)
            doc_len.append(len(tokens))
        avg_len = sum(doc_len) / len(doc_len) if doc_len else 0.0
        n = len(docs)
        df: Counter = Counter()
        for counts in docs:
            df.update(counts.keys())
        idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self._bm25 = (idf, docs)
        return self._bm25

    def bm25_scores(self, question: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        """BM25 score of every passage for a query."""
        idf, docs = self._bm25_index(k1, b)
        query_tokens = tokenize(question)
        n = len(self.passages)
        avg_len = sum(len(d) for d in docs) / n if n else 0.0
        scores = np.zeros(n, dtype=np.float32)
        for index, counts in enumerate(docs):
            length = sum(counts.values())
            total = 0.0
            for term in query_tokens:
                freq = counts.get(term, 0)
                if not freq:
                    continue
                denom = freq + k1 * (1 - b + b * (length / avg_len if avg_len else 1.0))
                total += idf.get(term, 0.0) * (freq * (k1 + 1)) / denom
            scores[index] = total
        return scores

    def retrieve_hybrid(
        self, question_id: str, question: str, k: int = 10, alpha: float = 0.5
    ) -> RetrievalResult:
        """Dense and BM25 scores fused by reciprocal rank fusion."""
        import asyncio
        import time

        if self.matrix is None:
            self.build_index()

        start = time.perf_counter()
        query_vector = np.asarray(
            asyncio.run(self.embedder.embed([question]))[0], dtype=np.float32
        )
        dense = self.matrix @ query_vector
        sparse = self.bm25_scores(question)

        def rrf(scores: np.ndarray) -> np.ndarray:
            order = np.argsort(-scores)
            ranks = np.empty(len(order), dtype=np.float32)
            ranks[order] = np.arange(1, len(order) + 1)
            return 1.0 / (60 + ranks)

        fused = alpha * rrf(dense) + (1 - alpha) * rrf(sparse)
        order = np.argsort(-fused)
        ranked = []
        top_scores = []
        for index in order[: max(k, 1)]:
            passage = self.passages[int(index)]
            ranked.append((passage.passage_id, passage.text, passage.page_start, passage.page_end))
            top_scores.append(float(fused[int(index)]))
        return RetrievalResult(
            question_id=question_id,
            ranked=ranked,
            scores=top_scores,
            wall_seconds=time.perf_counter() - start,
        )


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def hashlib_of_passages(passages: list[Passage]) -> str:
    """Stable short digest of the passage set, used to key the embedding cache."""
    import hashlib

    digest = hashlib.sha256()
    for passage in passages:
        digest.update(passage.passage_id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(len(passage.text)).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]
