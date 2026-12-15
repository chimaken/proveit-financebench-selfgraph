"""A memory-bounded spaCy extractor for SelfGraph.

SelfGraph's built-in spaCy extractor calls ``nlp(text)`` on the whole text it
is given. A passage is about 512 tokens, so that is fine, but the call still
allocates the full token matrix at once and this machine runs with very little
free memory (other applications take most of the 8 GB). The allocation then
fails with ``Unable to allocate ... for an array with shape (...)``.

This extractor does the same work with the memory held flat:

* spaCy runs over the passage in batches of sentences, so the token matrix
  stays small whatever the passage length.
* the dependency pass that finds relations runs sentence by sentence, which is
  all the parse tree a relation ever needs.

The relation vocabulary is left open, as the built-in extractor leaves it: a
relation is named after the verb it saw, so ``FILE``, ``APPOINT`` and
``REPORT`` all appear. That is what makes the graph traversable.
"""

from __future__ import annotations

import logging
import unicodedata
from typing import Any

_LOG = logging.getLogger("selfgraph")

# spaCy label -> SelfGraph entity type.
TYPE_MAP = {
    "PERSON": "Person",
    "ORG": "Organization",
    "GPE": "Place",
    "LOC": "Place",
    "PRODUCT": "Product",
    "EVENT": "Event",
    "WORK_OF_ART": "Work",
    "FAC": "Facility",
    "NORP": "Group",
    "LAW": "Law",
    "LANGUAGE": "Language",
}
FALLBACK_TYPE = "Thing"

# Sentences per spaCy batch. Small enough to keep the token matrix flat.
BATCH_SENTENCES = 4


class SpacyExtractor:
    """Extract entities and relations from a passage with spaCy.

    Pass this to ``SelfGraph(..., extractor=...)``. It reports ``tier`` as
    ``"custom"``, which is how a caller-supplied extractor is identified.
    """

    tier = "custom"

    def __init__(self, model_name: str = "en_core_web_sm", max_words: int = 24) -> None:
        self.model_name = model_name
        # A relation is only kept when both endpoints are close by. A filing
        # sentence can link a company to a number 30 words away, and that is
        # noise rather than a fact.
        self.max_words = max_words
        self._nlp = None
        self._warnings: list[Any] = []

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy

            # The parser and the NER both have to run: the relation pass reads
            # the dependency tree, and the entity pass reads the labels.
            self._nlp = spacy.load(self.model_name)
        return self._nlp

    def pop_warnings(self) -> list[Any]:
        """The warnings collected during the last extraction."""
        warnings, self._warnings = self._warnings, []
        return warnings

    async def extract(self, document: Any) -> Any:
        """Extract entities and relations from a parsed document."""
        from selfgraph.models import EntityInput, Extraction, RelationInput

        text = getattr(document, "text", "") or ""
        if not text.strip():
            return Extraction()

        entities: list[EntityInput] = []
        relations: list[RelationInput] = []
        seen_entities: set[tuple[str, str]] = set()
        seen_relations: set[tuple[str, str, str]] = set()

        nlp = self.nlp
        for batch in nlp.pipe(_split_sentences(text), batch_size=BATCH_SENTENCES):
            # The NER pass needs the parser's dependency information, so the
            # entities are read off this batch.
            for ent in batch.ents:
                name = _clean_name(ent.text)
                if not name:
                    continue
                key = (TYPE_MAP.get(ent.label_, FALLBACK_TYPE), name)
                if key in seen_entities:
                    continue
                seen_entities.add(key)
                entities.append(EntityInput(type=key[0], name=name))

            for sent in batch.sents:
                _relations_from_sentence(
                    sent, entities, relations, seen_relations, self.max_words
                )

        return Extraction(entities=entities, relations=relations)


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without loading the parser twice."""
    import re

    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part for part in parts if part.strip()]


def _clean_name(text: str) -> str:
    """Strip the characters an entity name may not hold.

    Filing text carries control characters and lone surrogates (from the PDF
    extraction), and an entity name holding one is rejected by SelfGraph with
    ``entity name cannot contain control or surrogate characters``. Removing
    them keeps the whole passage insertable instead of failing the build.
    """
    return "".join(
        ch
        for ch in text
        if not unicodedata.category(ch).startswith("C") and not _is_surrogate(ch)
    ).strip()


def _is_surrogate(ch: str) -> bool:
    """Report whether a character is a lone surrogate."""
    code = ord(ch)
    return 0xD800 <= code <= 0xDFFF


def _entity_id(ent) -> str | None:
    """The entity id ("type:name") for a spaCy entity.

    SelfGraph's own ``entity_id`` is used, so the id matches the one the
    entity is stored under. Re-deriving the slug here would break the match
    for organisation-like types, whose canonical name is not a plain slug.
    """
    from selfgraph.ids import entity_id

    entity_type = TYPE_MAP.get(ent.label_, FALLBACK_TYPE)
    name = _clean_name(ent.text)
    if not name:
        return None
    try:
        return entity_id(entity_type, name)
    except Exception:  # noqa: BLE001 - a name SelfGraph cannot id is not a fact
        return None


def _relations_from_sentence(
    sent,
    entities: list,
    relations: list,
    seen: set,
    max_words: int,
) -> None:
    """Read the relations out of one sentence.

    A relation needs a subject and an object that both belong to a named
    entity, joined by a verb. The endpoint names are the entity names, which
    is what SelfGraph resolves against.
    """
    from selfgraph.models import RelationInput

    token_entities = {i: ent for i, ent in enumerate(sent.ents)}
    if not token_entities:
        return

    def entity_for(token):
        for node in token.subtree:
            if node.i in token_entities:
                return token_entities[node.i]
        return None

    for token in sent:
        if token.pos_ != "VERB":
            continue
        subjects = [c for c in token.children if c.dep_ in ("nsubj", "nsubjpass")]
        objects = [c for c in token.children if c.dep_ in ("dobj", "attr", "dative", "oprd")]
        for prep in (c for c in token.children if c.dep_ == "prep"):
            objects += [c for c in prep.children if c.dep_ == "pobj"]

        for subject in subjects:
            source = entity_for(subject)
            if source is None:
                continue
            for obj in objects:
                target = entity_for(obj)
                if target is None:
                    continue
                if _clean_name(target.text) == _clean_name(source.text):
                    continue
                if abs(target.start - source.start) > max_words:
                    continue
                relation_type = token.lemma_.upper()
                # A relation must name its endpoints by entity id
                # ("type:name"), and the id has to match the type the entity
                # was stored under.
                source_id = _entity_id(source)
                target_id = _entity_id(target)
                if source_id is None or target_id is None:
                    continue
                key = (source_id, relation_type, target_id)
                if key in seen:
                    continue
                seen.add(key)
                relations.append(
                    RelationInput(
                        from_entity=source_id,
                        type=relation_type,
                        to_entity=target_id,
                    )
                )
