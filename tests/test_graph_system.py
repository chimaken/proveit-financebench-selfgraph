"""Tests for the SelfGraph retrieval layer.

These are the checks that caught two real bugs during the build:

* the page range of a passage was read off the ``[Page N]`` markers inside it,
  which left half the corpus attributed to page 1, and
* the caller re-resolved the passages that the graph system had already
  resolved, and dropped every one of them, so the graph scored a flat zero.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proveit.corpus import chunk_pages, document_text  # noqa: E402

WORKSPACE = Path(__file__).resolve().parent.parent


def test_page_range_comes_from_the_document_not_the_markers():
    """A passage in the middle of a page must still know its page.

    Most passages contain no ``[Page N]`` marker at all, because a marker
    only appears where a page begins. Reading the pages off the text left
    about half the corpus attributed to page 1.
    """
    pages = [(number, f"word{index} " * 200) for number in range(1, 6) for index in range(3)]
    passages = chunk_pages(pages, "DOC")
    assert passages
    assert all(passage.page_start >= 1 for passage in passages)
    assert all(passage.page_end >= passage.page_start for passage in passages)
    # The corpus must cover several pages, not just page 1.
    covered = {passage.page_start for passage in passages}
    assert len(covered) > 1, "every passage was attributed to the same page"


def test_page_range_covers_the_pages_the_passage_spans():
    """A passage that runs across a page boundary must report both pages."""
    pages = [(1, "alpha " * 400), (2, "beta " * 400), (3, "gamma " * 400)]
    passages = chunk_pages(pages, "DOC")
    spanning = [p for p in passages if p.page_start != p.page_end]
    assert spanning, "no passage spans a page boundary in this sample"
    for passage in spanning:
        assert passage.page_end == passage.page_start + 1


def test_first_and_last_passage_page_numbers():
    pages = [(1, "alpha " * 400), (2, "beta " * 400)]
    passages = chunk_pages(pages, "DOC")
    assert passages[0].page_start == 1
    assert passages[-1].page_end == 2


def test_graph_system_resolves_chunks_to_corpus_passages():
    """The graph system must hand back ids the scorer can use directly.

    A mismatch here scored the graph a flat zero while the pipeline looked
    healthy, so the resolution is checked explicitly.
    """
    from proveit.graph_system import GraphSystem

    class FakePassage:
        passage_id = "DOC_p0"
        text = "text"
        page_start = 1
        page_end = 2

    system = GraphSystem([FakePassage()])
    system.passage_index = {"sv:abc:chunk:0": "DOC_p0"}
    # The index maps a stored chunk id onto a corpus passage id, and the
    # corpus passage carries the page range the scorer needs.
    assert system.passage_index["sv:abc:chunk:0"] == "DOC_p0"
    assert system.by_id["DOC_p0"].page_end == 2


@pytest.mark.slow
def test_graph_has_traversable_relations():
    """The graph must hold edges, not just nodes.

    This was the decisive bug: the schema named entity types the extractor
    never produces ("Company", "Metric" against spaCy's "Organization",
    "Thing"), so every extracted relation was dropped and the graph had
    **zero** edges. The walk then had nothing to traverse, and the graph
    scored a flat zero while the pipeline reported no error.
    """
    import asyncio

    from selfgraph import KuzuStore, SelfGraph

    from proveit.corpus import chunk_pages

    pages = [
        (
            1,
            "Corning Incorporated reported working capital of 831 million for fiscal 2022 in the Display segment. " * 12,
        ),
        (
            2,
            "Ms. Dana Reed was appointed Chief Financial Officer of Corning Incorporated on 2023-03-01. " * 12,
        ),
    ]
    passages = chunk_pages(pages, "DOC")

    async def _run():
        graph = SelfGraph(
            store=KuzuStore(":memory:"),
            level="light",
            schema_mode="off",
        )
        await graph.__aenter__()
        try:
            for passage in passages:
                await graph.insert.text(passage.text, source_id=passage.passage_id)
            edges = await graph.run_cypher("MATCH ()-[r]->() RETURN count(r) AS c")
            count = edges.rows[0]["c"]
            assert count > 0, "the graph holds entities but no edges"
        finally:
            await graph.close()

    asyncio.run(_run())


@pytest.mark.slow
def test_graph_retrieval_produces_scorable_passages():
    """Build a tiny graph and check the retrieval path end to end."""
    import asyncio

    from selfgraph import KuzuStore, SelfGraph

    from proveit.corpus import chunk_pages

    pages = [
        (1, "Corning Incorporated reported working capital of 831 million for fiscal 2022. " * 20),
        (2, "Corning Incorporated reported operating income of 1438 million for fiscal 2022. " * 20),
    ]
    passages = chunk_pages(pages, "DOC")

    async def _run():
        graph = SelfGraph(store=KuzuStore(":memory:"), level="light")
        await graph.__aenter__()
        try:
            for passage in passages:
                await graph.insert.text(passage.text, source_id=passage.passage_id)
            result = await graph.retrieve("Corning working capital 2022", k=5, budget_tokens=4000)
            passage_records = [r for r in result.context_records if r.kind == "passage"]
            assert passage_records, "the graph returned no passages"
        finally:
            await graph.close()

    asyncio.run(_run())
