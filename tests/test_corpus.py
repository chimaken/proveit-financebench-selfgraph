"""Tests for the corpus layer: chunking, hashing, and the passage corpus shape.

No network: these use in-memory pages and the files the build already wrote.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proveit.corpus import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    chunk_pages,
)

WORKSPACE = Path(__file__).resolve().parent.parent


def test_chunk_pages_respects_window_and_overlap():
    """The corpus is cut with SelfGraph's chunker, so it must hold the same
    window and overlap the graph will use when it stores the filing.

    The window and overlap are counted in tokens, not words, so the assertion
    is that consecutive passages share a tail/head, not a word count.
    """
    pages = [(1, " ".join(f"word{i}" for i in range(2000)))]
    passages = chunk_pages(pages, "DOC")
    assert passages
    assert len(passages) > 1

    def shared_tail(first: str, second: str) -> int:
        a, b = first.split(), second.split()
        for size in range(min(len(a), len(b)), 0, -1):
            if a[-size:] == b[:size]:
                return size
        return 0

    assert shared_tail(passages[0].text, passages[1].text) > 0


def test_chunk_pages_records_page_ranges():
    pages = [(1, "alpha"), (2, "beta"), (3, "gamma")]
    passages = chunk_pages(pages, "DOC")
    assert passages[0].page_start == 1
    assert passages[-1].page_end == 3


def test_chunk_pages_handles_empty_input():
    assert chunk_pages([], "DOC") == []


def test_chunk_pages_on_empty_pages():
    assert chunk_pages([(1, "   ")], "DOC") == []


def test_document_text_keeps_page_markers():
    from proveit.corpus import document_text

    text = document_text([(1, "alpha"), (2, "beta")])
    assert "[Page 1]" in text
    assert "[Page 2]" in text


def test_document_text_drops_null_and_surrogates():
    """SelfGraph refuses a source that holds them.

    PDF extraction leaves NUL bytes and lone surrogates in the text, and a
    passage holding one cannot be inserted at all, which would fail the whole
    corpus build rather than one passage.
    """
    from proveit.corpus import clean_text, document_text

    dirty = "alpha\x00beta\ud800gamma"
    cleaned = clean_text(dirty)
    assert "\x00" not in cleaned
    assert "\ud800" not in cleaned
    assert "alphabeta" in cleaned.replace(" ", "")

    text = document_text([(1, dirty)])
    assert "\x00" not in text


def test_chunk_pages_text_holds_no_null():
    from proveit.corpus import chunk_pages

    passages = chunk_pages([(1, "alpha\x00 beta " * 500)], "DOC")
    assert passages
    for passage in passages:
        assert "\x00" not in passage.text


def test_corpus_passages_match_selfgraph_chunker():
    """The corpus passages must be exactly what SelfGraph will store.

    If they drifted, the graph would answer a different question than the
    vector baseline, and the comparison would be meaningless.
    """
    from selfgraph.extraction.chunking import chunk_text

    from proveit.corpus import document_text

    pages = [(1, " ".join(f"alpha{i}" for i in range(300)))]
    passages = chunk_pages(pages, "DOC")
    expected = chunk_text(
        document_text(pages), max_tokens=CHUNK_SIZE, overlap_tokens=CHUNK_OVERLAP
    )
    assert len(passages) == len(expected)
    for passage, chunk in zip(passages, expected):
        assert passage.text == chunk.text


def test_passage_ids_are_unique_and_ordered():
    pages = [(1, " ".join(f"w{i}" for i in range(3000)))]
    passages = chunk_pages(pages, "DOC")
    ids = [p.passage_id for p in passages]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids, key=lambda s: int(s.rsplit("_p", 1)[1]))


def test_built_corpus_matches_its_manifest():
    """The passage file must match the hash the manifest records."""
    corpus_dir = WORKSPACE / "data/corpus"
    for split in ("dev", "test"):
        passage_path = corpus_dir / f"{split}_passages.jsonl"
        manifest_path = corpus_dir / f"{split}_manifest.json"
        if not passage_path.exists() or not manifest_path.exists():
            pytest.skip(f"{split} corpus not built yet")
        import hashlib

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(passage_path.read_bytes()).hexdigest()
        assert digest == manifest["passages_sha256"], f"{split} corpus drifted from its manifest"
        assert manifest["chunk_size_tokens"] == CHUNK_SIZE
        assert manifest["chunk_overlap_tokens"] == CHUNK_OVERLAP


def test_built_corpus_covers_every_split_document():
    corpus_dir = WORKSPACE / "data/corpus"
    for split in ("dev", "test"):
        manifest_path = corpus_dir / f"{split}_manifest.json"
        if not manifest_path.exists():
            pytest.skip(f"{split} corpus not built yet")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "documents" not in manifest:
            pytest.skip(f"{split} corpus not built yet")
        docs = {doc["doc_id"] for doc in manifest["documents"]}
        needed = {
            json.loads(line)["doc_name"]
            for line in (WORKSPACE / f"data/splits/{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        # Every filing the split references must be indexed, or reported as failed.
        missing = needed - docs - set(manifest["documents_failed"])
        assert not missing, f"{split}: filings referenced but neither indexed nor reported failed: {missing}"
