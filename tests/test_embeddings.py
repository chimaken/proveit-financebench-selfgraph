"""Tests for the embedding layer.

These guard two things that were silent correctness bugs while this benchmark
was being built: a passage embedded only from its first half, and the vector
baseline and the graph disagreeing about what a passage is.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proveit.corpus import CHUNK_SIZE  # noqa: E402
from proveit.embeddings import MAX_SEQUENCE_TOKENS, LocalEmbedder  # noqa: E402


def test_encoder_window_covers_a_whole_passage():
    """The encoder must see a whole passage, not just its first half.

    all-MiniLM-L6-v2 truncates at 256 tokens by default and a passage is 512
    tokens, so without raising the limit every passage would be embedded from
    its first half only.
    """
    assert MAX_SEQUENCE_TOKENS >= CHUNK_SIZE


@pytest.mark.slow
def test_embedder_raises_the_model_sequence_limit():
    embedder = LocalEmbedder()
    assert embedder.model.max_seq_length == MAX_SEQUENCE_TOKENS


@pytest.mark.slow
def test_embedding_is_normalised():
    """Normalised vectors make cosine similarity a plain dot product."""
    import math

    embedder = LocalEmbedder()
    vectors = embedder._embed_sync(["Corning reported working capital of 831 million."])
    assert len(vectors) == 1
    norm = math.sqrt(sum(v * v for v in vectors[0]))
    assert abs(norm - 1.0) < 1e-5


@pytest.mark.slow
def test_embedder_handles_empty_input():
    embedder = LocalEmbedder()
    assert embedder._embed_sync([]) == []
