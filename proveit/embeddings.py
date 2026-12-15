"""Shared local embedding model.

Both systems use the same sentence embedding model over the same passages, so
the bake-off isolates the *retrieval structure* (flat similarity vs. graph
traversal) rather than swapping the encoder.

The model runs locally: no API key, no network, no cost, and the same
embedding for the vector baseline and for the graph's seeding tier.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Sequence

DEFAULT_MODEL = os.environ.get("PROVEIT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Kept small on purpose. The passages are long (about 512 tokens each), and a
# machine with 8 GB of RAM runs the graph build and the embedding job at the
# same time. A larger batch costs more memory than it saves in time here.
BATCH_SIZE = 16

# The encoder's own limit is 256 tokens, but a corpus passage is 512 tokens.
# The limit is raised so a passage is embedded whole rather than truncated.
MAX_SEQUENCE_TOKENS = 512


class LocalEmbedder:
    """Async wrapper over a sentence-transformers model.

    SelfGraph wants an object with ``async embed(texts) -> list[list[float]]``.
    The same object also serves the vector baseline, so both index byte-for-byte
    the same vectors.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            # all-MiniLM-L6-v2 truncates at 256 tokens by default, while a
            # corpus passage is 512 tokens. Without this, every passage would
            # be embedded from its first half only, which quietly throws away
            # half of each passage for both systems.
            self._model.max_seq_length = MAX_SEQUENCE_TOKENS
        return self._model

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts, normalised so cosine similarity is a dot product."""
        if not texts:
            return []
        import asyncio

        return await asyncio.to_thread(self._embed_sync, list(texts))

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [vector.tolist() for vector in vectors]


@lru_cache(maxsize=2)
def get_embedder(model_name: str = DEFAULT_MODEL) -> LocalEmbedder:
    """Return a cached embedder for the named model."""
    return LocalEmbedder(model_name)
