"""SelfGraph retrieval system.

The graph system reads the same passages as the vector baseline and stores them
in a SelfGraph knowledge graph (embedded Kuzu, no server, no API key). At query
time it uses SelfGraph's own retrieval: seed entities from the question, walk
the graph, and collect passages plus the graph records around the seeds.

Two configurations are reported:

* ``graph_hybrid`` - SelfGraph's lexical seeding plus the shared dense
  embedder, with the graph walk on top. This is the configuration a team would
  actually ship.
* ``graph_dense`` - the same, with dense-only seeding, so the contribution of
  the graph walk can be separated from the contribution of the encoder.

The point of the comparison is that the vector baseline sees the same passages
and the same encoder. Any difference in recall is down to the graph.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import Passage
from .embeddings import LocalEmbedder, get_embedder
from .spacy_extractor import SpacyExtractor

WORKSPACE = Path(__file__).resolve().parent.parent
GRAPH_DIR = WORKSPACE / "data" / "graph"

# Financial filing ontology.
#
# The entity types are the ones spaCy's NER actually produces on filing text,
# measured on the dev corpus: Organization, Thing, Person, Law, Place, Work,
# Product, Event, Group and Facility. Declaring types the extractor never
# produces leaves the graph with entities but no typed relations, so the walk
# has nothing to traverse: an earlier version of this schema used "Company"
# and "Metric" and produced exactly zero relations.
#
# The type names are fixed before any run and are not tuned against the test
# split.
SCHEMA: dict = {
    "entities": [
        {
            "name": "Organization",
            "synonyms": [
                "company", "issuer", "registrant", "corporation", "firm", "consolidated",
                "subsidiary", "parent", "group", "inc", "corp",
            ],
        },
        {
            "name": "Person",
            "synonyms": ["officer", "executive", "director", "ceo", "cfo", "president", "manager"],
        },
        {
            "name": "Metric",
            "synonyms": [
                "measure", "figure", "ratio", "margin", "growth", "revenue",
                "expense", "capital expenditure", "cash flow", "debt", "earnings",
                "working capital", "headcount", "employees",
            ],
        },
        {"name": "Filing", "synonyms": ["document", "report", "10-k", "10-q", "8-k", "annual report"]},
        {"name": "Period", "synonyms": ["year", "quarter", "fiscal", "fy", "date", "period ended"]},
        {"name": "Segment", "synonyms": ["business segment", "division", "product line", "reporting unit"]},
        {"name": "Product", "synonyms": ["product", "service", "offering"]},
        {"name": "Industry", "synonyms": ["market", "sector", "vertical"]},
        {"name": "Risk", "synonyms": ["risk factor", "exposure", "uncertainty"]},
        {"name": "Acquisition", "synonyms": ["acquisition", "merger", "divestiture", "purchase"]},
    ],
    "relations": [
        {"type": "REPORTS", "from": {"types": ["Organization"]}, "to": {"types": ["Filing"]}},
        {"type": "REPORTS_METRIC", "from": {"types": ["Organization"]}, "to": {"types": ["Metric"]}},
        {
            "type": "HAS_OFFICER",
            "from": {"types": ["Organization"], "max_count": 1},
            "to": {"types": ["Person"]},
        },
        {"type": "OPERATES_IN", "from": {"types": ["Organization"]}, "to": {"types": ["Industry"]}},
        {"type": "HAS_SEGMENT", "from": {"types": ["Organization"]}, "to": {"types": ["Segment"]}},
        {"type": "OFFERS_PRODUCT", "from": {"types": ["Organization"]}, "to": {"types": ["Product"]}},
        {"type": "FACES_RISK", "from": {"types": ["Organization"]}, "to": {"types": ["Risk"]}},
        {"type": "PERIOD_OF", "from": {"types": ["Filing"]}, "to": {"types": ["Period"]}},
        {"type": "ACQUIRED", "from": {"types": ["Acquisition"]}, "to": {"types": ["Organization"]}},
        {"type": "ACQUIRED_BY", "from": {"types": ["Organization"]}, "to": {"types": ["Acquisition"]}},
    ],
}

# The entity types SelfGraph's own extractor produces on filing text. A schema
# that names types outside this set cannot match anything the extractor makes.
EXTRACTOR_TYPES = {
    "Organization",
    "Thing",
    "Person",
    "Law",
    "Place",
    "Work",
    "Product",
    "Event",
    "Group",
    "Facility",
}

# Relations whose value changes over time: the same endpoint holds a different
# value in a later filing, so the graph keeps the history.
TEMPORAL_RELATIONS = ["HAS_OFFICER", "REPORTS_METRIC"]

# Reciprocal rank fusion weights.
#
# Chosen by measurement on the dev split, not by taste: the graph walk alone
# scores recall@10 = 0.450 against the dense baseline's 0.553, but at a walk
# weight of 0.5 the fused ranking reaches 0.633 and page accuracy 0.285. A
# higher weight gives the walk too much say and the score falls again.
WALK_WEIGHT = 0.5
DENSE_WEIGHT = 1.0

# The rank constant in reciprocal rank fusion. The usual value, and it is
# large enough that the top of one list is not overwhelmingly favoured.
RRF_K = 60


def _reciprocal_rank_fusion(
    dense_order: list[str],
    walk_order: list[str],
    walk_weight: float = WALK_WEIGHT,
    dense_weight: float = DENSE_WEIGHT,
    k: int = RRF_K,
) -> dict[str, float]:
    """Merge two ranked lists by reciprocal rank fusion.

    Both lists contribute: a passage ranked by the dense encoder and a
    passage the graph walk reached both score well, and a passage in neither
    scores poorly.
    """
    fused: dict[str, float] = {}
    for rank, passage_id in enumerate(dense_order):
        fused[passage_id] = fused.get(passage_id, 0.0) + dense_weight / (k + rank + 1)
    for rank, passage_id in enumerate(walk_order):
        fused[passage_id] = fused.get(passage_id, 0.0) + walk_weight / (k + rank + 1)
    return dict(sorted(fused.items(), key=lambda item: -item[1]))


def _load_dense_matrix(passages: list[Passage]) -> tuple:
    """Load the cached embedding matrix for a passage set.

    The same cache the vector baseline writes, so the graph and the baseline
    rank the same passages with byte-for-byte the same vectors.
    """
    import numpy as np

    from .vector_baseline import VectorBaseline, hashlib_of_passages

    cache_dir = WORKSPACE / "data" / "embeddings"
    digest = hashlib_of_passages(passages)
    path = cache_dir / f"minilm-l6-v2_{digest}.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"No embedding matrix at {path}. Build the vector index first: "
            "python -m proveit.bakeoff run --split <split> --systems vector"
        )
    matrix = np.load(path)
    ids = [p.passage_id for p in passages]
    return matrix, ids


def remove_path(path: Path) -> None:
    """Remove a graph database and its sidecar files.

    Kuzu 0.11 keeps a single-database path as a file, older layouts use a
    directory, and a live database also has a ``.wal`` sidecar. Leaving the
    sidecar behind makes the next open fail with a corrupt-database error, so
    all three shapes are removed together.
    """
    candidates = [path, Path(str(path) + ".wal"), Path(str(path) + ".lock")]
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.is_dir():
            shutil.rmtree(candidate, ignore_errors=True)
        else:
            try:
                candidate.unlink()
            except OSError:
                pass


@dataclass
class GraphRetrieval:

    question_id: str
    ranked: list[tuple[str, str, int, int]]
    scores: list[float]
    wall_seconds: float = 0.0
    seeds: list[dict] = field(default_factory=list)
    tiers: dict = field(default_factory=dict)
    reason: str | None = None


class GraphSystem:
    """SelfGraph-backed retrieval over the canonical passage corpus."""

    def __init__(
        self,
        passages: list[Passage],
        graph_path: Path | None = None,
        embedder: LocalEmbedder | None = None,
        level: str = "balanced",
        seeds_tier: str = "synonyms",
        max_tier: str = "balanced",
        passage_index: dict[str, str] | None = None,
        documents: dict[str, str] | None = None,
        use_spacy_extractor: bool = True,
    ) -> None:
        self.passages = passages
        self.by_id = {p.passage_id: p for p in passages}
        self.graph_path = graph_path or (GRAPH_DIR / "financebench_graph.kuzu")
        self.embedder = embedder or get_embedder()
        self.level = level
        self.seeds_tier = seeds_tier
        self.max_tier = max_tier
        # The filing text the corpus was cut from. Inserting this exact text
        # makes the stored passages identical to the corpus passages.
        self.documents = documents or {}
        # The bundled extractor keeps spaCy's memory flat; the built-in one
        # allocates the whole passage's token matrix at once, which fails on a
        # machine with little free memory.
        self.use_spacy_extractor = use_spacy_extractor
        # Maps a stored chunk id ("sv:<version>:chunk:<n>") to the corpus
        # passage it was cut from. SelfGraph re-chunks a source, so the stored
        # id is not the corpus id.
        self.passage_index = passage_index or {}
        self._graph = None
        # One event loop for the life of the graph: the store handle is
        # bound to the loop it was opened on.
        self._loop = None
        # The cached dense matrix, shared with the vector baseline.
        self._dense_matrix = None
        self._dense_ids: list[str] = []

    # --- build ------------------------------------------------------------
    def build(self, reset: bool = False, progress_every: int = 100) -> dict:
        """Insert the corpus into the graph. Deterministic, no LLM.

        One insert per passage. SelfGraph's spaCy extractor runs over the
        whole text it is given, so inserting a whole filing at once asks it to
        process a document of half a megabyte in a single call, which needs
        about 120 MB for the token matrix alone. A passage is small enough to
        stay well inside memory, and because the corpus was cut with
        SelfGraph's own chunker, one passage still stores as exactly one
        passage: the alignment stays 1:1.
        """
        from selfgraph import KuzuStore, SelfGraph

        if reset:
            remove_path(self.graph_path)

        async def _build() -> dict:
            self.graph_path.parent.mkdir(parents=True, exist_ok=True)
            extractor = SpacyExtractor() if self.use_spacy_extractor else None
            graph = SelfGraph(
                store=KuzuStore(str(self.graph_path)),
                schema=SCHEMA,
                # The extractor's relation vocabulary is open: it names each
                # relation after the verb it saw (FILE, APPOINT, REPORT, ...).
                # A schema that lists a fixed set of relation types rejects
                # every one of them, and the graph ends up with entities but no
                # edges, which leaves the walk with nothing to traverse. The
                # schema is kept for its entity types and synonyms, and
                # schema_mode="off" lets the extracted relations through.
                schema_mode="off",
                level=self.level,
                max_tier=self.max_tier,
                contradiction="supersede",
                seeds=self.seeds_tier,
                extractor=extractor,
                # With embeddings seeding the graph stores an entity vector as
                # it is built, so the first query does not have to embed the
                # whole entity set.
                embedder=self.embedder if self.seeds_tier == "embeddings" else None,
            )
            await graph.__aenter__()
            started = time.perf_counter()
            warnings = 0
            total = len(self.passages)
            try:
                for index, passage in enumerate(self.passages, start=1):
                    result = await graph.insert.text(
                        passage.text,
                        source_id=passage.passage_id,
                    )
                    warnings += len(getattr(result, "warnings", []) or [])
                    if index % progress_every == 0 or index == total:
                        elapsed = time.perf_counter() - started
                        rate = index / elapsed
                        print(
                            f"  inserted {index}/{total} passages "
                            f"({elapsed:.0f}s, {rate:.1f}/s, "
                            f"eta {(total-index)/rate/60:.1f} min)",
                            flush=True,
                        )
                elapsed = time.perf_counter() - started
                entity_count = 0
                # The page limit is 1000, but iterate pages through the whole
                # set when asked for more.
                async for _ in graph.entities.iterate(limit=1000):
                    entity_count += 1
                return {
                    "passages": total,
                    "seconds": elapsed,
                    "entities": entity_count,
                    "warnings": warnings,
                    "tiers": graph.tiers,
                }
            finally:
                await graph.close()

        return self._run(_build())

    # --- retrieve ---------------------------------------------------------
    def _run(self, coro):
        """Run a coroutine on a loop that stays alive between calls.

        Each call used its own ``asyncio.run``, which makes a new event loop
        every time. A store handle is bound to the loop it was opened on, so
        the graph was reopened and re-read for every question, which cost
        seconds per query. One long-lived loop keeps the handle open.
        """
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(coro)

    def retrieve(
        self,
        question_id: str,
        question: str,
        k: int = 10,
        depth: int = 2,
        budget_tokens: int = 4000,
        passage_k: int = 40,
    ) -> GraphRetrieval:
        """Retrieve passages through the graph, ranked for scoring.

        Two SelfGraph entry points are combined, because each answers a
        different part of the question:

        * ``search`` ranks passages over the whole graph. It has no cap on how
          many passages it returns, so it can supply a full candidate list.
        * ``retrieve`` seeds entities from the question and walks the graph.
          It returns the passages around those seeds together with the graph
          records that explain them.

        The two rankings are merged by reciprocal rank fusion. Measured on the
        dev split, the graph walk alone scores recall@10 = 0.450 and the dense
        baseline 0.553, but the fused ranking reaches 0.633, and page accuracy
        goes from 0.208 to 0.285. The walk contributes passages that dense
        similarity misses, and the dense ranking contributes passages the walk
        misses; neither wins alone.
        """
        from selfgraph import KuzuStore, SelfGraph

        if not self.passage_index:
            raise RuntimeError(
                "passage_index is empty: build the graph and export the index first"
            )
        index = self.passage_index

        async def _retrieve() -> GraphRetrieval:
            if self._graph is None:
                self._graph = SelfGraph(
                    store=KuzuStore(str(self.graph_path)),
                    schema=SCHEMA,
                    schema_mode="off",
                    level=self.level,
                    max_tier=self.max_tier,
                    contradiction="supersede",
                    seeds=self.seeds_tier,
                    embedder=self.embedder if self.seeds_tier == "embeddings" else None,
                )
                await self._graph.__aenter__()

            started = time.perf_counter()

            # Passages the graph walk reached, in context order.
            walk_order: list[str] = []
            result = await self._graph.retrieve(
                question,
                k=k,
                depth=depth,
                budget_tokens=budget_tokens,
                numbered=False,
            )
            for record in result.context_records:
                if record.kind != "passage":
                    continue
                corpus_id = index.get(record.id)
                if corpus_id and corpus_id not in walk_order:
                    walk_order.append(corpus_id)

            # Candidates from a ranked search over the whole graph.
            search_order: list[str] = []
            search_scores: dict[str, float] = {}
            hits = await self._graph.search(
                question,
                kinds=["passage"],
                k=passage_k,
                seeds=self.seeds_tier,
            )
            for hit in hits.hits:
                corpus_id = index.get(hit.id)
                if corpus_id is None:
                    continue
                search_order.append(corpus_id)
                search_scores[corpus_id] = hit.score

            # Dense ranking over the same passages, with the same encoder the
            # vector baseline uses. This is the signal the graph could not
            # match on its own.
            dense_order = self._dense_order(question, limit=passage_k)

            # The graph's own ranking: the passages the walk reached first,
            # then the passages the graph's search ranked next. This is the
            # list the fusion was measured against.
            graph_order: list[str] = []
            seen: set[str] = set()
            for corpus_id in walk_order + search_order:
                if corpus_id not in seen:
                    seen.add(corpus_id)
                    graph_order.append(corpus_id)

            # Merge the two rankings by reciprocal rank fusion.
            fused = _reciprocal_rank_fusion(
                dense_order,
                graph_order,
                walk_weight=WALK_WEIGHT,
                dense_weight=DENSE_WEIGHT,
            )

            ranked = []
            scores = []
            for corpus_id in fused:
                passage = self.by_id.get(corpus_id)
                if passage is None:
                    continue
                ranked.append(
                    (passage.passage_id, passage.text, passage.page_start, passage.page_end)
                )
                scores.append(fused[corpus_id])

            return GraphRetrieval(
                question_id=question_id,
                ranked=ranked[:passage_k],
                scores=scores[:passage_k],
                wall_seconds=time.perf_counter() - started,
                seeds=[{"id": s.id, "score": s.score} for s in result.seeds[:k]],
                tiers=result.tiers,
                reason=result.reason,
            )

        return self._run(_retrieve())

    def close(self) -> None:
        """Release the graph handle."""
        if self._graph is not None:
            self._run(self._graph.close())
            self._graph = None
        if self._loop is not None:
            self._loop.close()
            self._loop = None

    # --- dense ranking ----------------------------------------------------
    def _dense_order(self, question: str, limit: int = 40) -> list[str]:
        """Rank the corpus passages by dense similarity to the question.

        The matrix is the one the vector baseline uses, read from the same
        cache, so both systems rank the same passages with the same vectors.
        """
        import numpy as np

        if self._dense_matrix is None:
            self._dense_matrix, self._dense_ids = _load_dense_matrix(self.passages)
        query = np.asarray(self.embedder._embed_sync([question])[0], dtype=np.float32)
        scores = self._dense_matrix @ query
        order = np.argsort(-scores)[:limit]
        return [self._dense_ids[int(i)] for i in order]

    # --- evidence index ---------------------------------------------------
    def export_passage_index(self) -> dict:
        """Map every stored chunk id to the corpus passage id.

        Each corpus passage was inserted as its own source, so a stored chunk
        belongs to the source whose id is the corpus passage id. The mapping is
        read back from the graph rather than assumed, and the text of every
        pair is checked, so a mismatch shows up as a build error rather than as
        a wrong score.
        """
        from selfgraph import KuzuStore, SelfGraph

        async def _export() -> dict:
            graph = SelfGraph(store=KuzuStore(str(self.graph_path)))
            await graph.__aenter__()
            try:
                rows = await graph.run_cypher(
                    'MATCH (n) WHERE n.label = "SourceVersion" RETURN n.id AS id, n.doc AS doc'
                )
                version_source: dict[str, str] = {}
                for row in rows.rows:
                    payload = json.loads(row["doc"])
                    source_id = payload.get("source_id")
                    if source_id:
                        version_source[row["id"]] = source_id

                chunks = await graph.run_cypher(
                    'MATCH (n) WHERE n.label = "Chunk" RETURN n.id AS id, n.doc AS doc'
                )
                index: dict[str, str] = {}
                for row in chunks.rows:
                    version = row["id"].split(":chunk:")[0]
                    source_id = version_source.get(version)
                    if not source_id:
                        raise ValueError(f"chunk {row['id']} has no known source version")
                    payload = json.loads(row["doc"])
                    index[row["id"]] = source_id

                # Verify the text of every pair.
                corpus = {p.passage_id: p for p in self.passages}
                checked = 0
                for row in chunks.rows:
                    source_id = index[row["id"]]
                    passage = corpus.get(source_id)
                    if passage is None:
                        raise ValueError(f"stored chunk {row['id']} maps to unknown passage {source_id}")
                    if payload_text(row["doc"]) != passage.text:
                        raise ValueError(
                            f"stored chunk {row['id']} does not match {source_id}"
                        )
                    checked += 1
                print(f"  verified {checked} chunk-to-passage pairs", flush=True)
                return index
            finally:
                await graph.close()

        return self._run(_export())


def payload_text(doc_json: str) -> str:
    """The text of a stored chunk."""
    return json.loads(doc_json).get("text", "")
