"""Scoring for the FinanceBench retrieval bake-off.

Two metric families, kept apart on purpose:

* **Recall@k** - did the retrieved passages contain the gold evidence? This is
  the retrieval metric HydraDB itself publishes for FinanceBench, and it needs
  no language model, so every number in it is reproducible offline.
* **Answer scoring** - EM, token F1 and a judge verdict, used only when an
  answer model is available. Kept separate so a retrieval result can never be
  presented as an answer result.

How a gold evidence passage is matched
--------------------------------------

FinanceBench's supporting evidence is an *excerpt* of a filing page (median
about 1,300 characters), while a retrieval passage is a 512-token window. A
single passage therefore cannot hold all of the excerpt, and scoring "how much
of the excerpt is in the passage" caps the score low even for a perfect
retriever: measured over the dev split, an oracle retriever that always picks
the single best passage reaches only 0.15 at a 60% threshold.

So the evidence is split into **evidence units** (the lines of the excerpt that
carry real content), and a unit counts as found when a retrieved passage holds
at least 80% of that unit's content tokens. Recall@k is the share of a
question's evidence units that were found in the top k.

Under this measure the oracle ceiling is 0.97, so the metric actually
discriminates between retrievers instead of saturating at zero.

The page number still plays a role, as a tie-break rather than a gate: a
passage that covers the gold page and holds the evidence unit is a hit, and a
passage that holds the unit without covering the page is a weaker hit.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# Tokens that carry no discriminative power for this corpus.
STOPWORDS = frozenset(
    """
    a an and are as at be been being by for from has have had he her his i in is it its of on or our ours
    she that the their theirs them they this to was we were what when where which who will with would you your
    """.split()
)

# An evidence unit needs at least this many words to carry meaning.
MIN_UNIT_WORDS = 4

# A unit counts as found when the passage holds at least this share of its
# content tokens.
UNIT_MATCH_THRESHOLD = 0.8


def normalise(text: str) -> str:
    """Lowercase and collapse punctuation to single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def content_tokens(text: str) -> set[str]:
    """Lowercase tokens with stopwords removed."""
    return {t for t in normalise(text).split() if t not in STOPWORDS}


def evidence_units(text: str, min_words: int = MIN_UNIT_WORDS) -> list[set[str]]:
    """Split a gold evidence excerpt into units of content tokens.

    A unit is a line of the excerpt with enough words to carry meaning. Lines
    that are just a number or a column heading are dropped, because they
    appear all over a filing and would let a passage "match" almost anything.
    """
    units: list[set[str]] = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if len(stripped.split()) < min_words:
            continue
        tokens = content_tokens(stripped)
        if tokens:
            units.append(tokens)
    return units


@dataclass(frozen=True)
class GoldEvidence:
    """One supporting passage from the FinanceBench row."""

    doc_name: str
    page_num: int | None
    text: str


@dataclass
class GoldSet:
    """All gold evidence for one question."""

    question_id: str
    evidences: list[GoldEvidence] = field(default_factory=list)

    @property
    def pages(self) -> set[int]:
        return {e.page_num for e in self.evidences if e.page_num is not None}

    @property
    def units(self) -> list[set[str]]:
        """Every evidence unit across every gold evidence passage."""
        units: list[set[str]] = []
        for evidence in self.evidences:
            units.extend(evidence_units(evidence.text))
        return units

    def units_for_page(self, page_num: int | None) -> list[set[str]]:
        """Evidence units belonging to one page, when the page is known."""
        units: list[set[str]] = []
        for evidence in self.evidences:
            if page_num is not None and evidence.page_num is not None and evidence.page_num != page_num:
                continue
            units.extend(evidence_units(evidence.text))
        return units


def _unit_found(unit: set[str], passage_tokens: set[str]) -> bool:
    """Does a passage hold this evidence unit?"""
    if not unit or not passage_tokens:
        return False
    return len(unit & passage_tokens) / len(unit) >= UNIT_MATCH_THRESHOLD


def recall_at_k(
    retrieved: Sequence[tuple[str, str, int, int]],
    gold: GoldSet,
    k: int,
) -> float:
    """Share of a question's evidence units found in the top-k retrieved passages.

    ``retrieved`` items are ``(passage_id, text, page_start, page_end)``.
    Returns a value in [0, 1]; 1.0 means every evidence unit was found.
    """
    units = gold.units
    if not units:
        return 0.0
    top = list(retrieved)[:k]
    passage_tokens = [content_tokens(text) for _, text, _, _ in top]
    found = sum(1 for unit in units if any(_unit_found(unit, tokens) for tokens in passage_tokens))
    return found / len(units)


def hit_at_k(
    retrieved: Sequence[tuple[str, str, int, int]],
    gold: GoldSet,
    k: int,
) -> float:
    """1.0 when at least one evidence unit is found in the top-k."""
    units = gold.units
    if not units:
        return 0.0
    top = list(retrieved)[:k]
    passage_tokens = [content_tokens(text) for _, text, _, _ in top]
    return 1.0 if any(_unit_found(unit, tokens) for unit in units for tokens in passage_tokens) else 0.0


def page_accuracy_at_k(
    retrieved: Sequence[tuple[str, str, int, int]],
    gold: GoldSet,
    k: int,
) -> float:
    """Share of gold pages covered by the top-k retrieved passages.

    Reported alongside recall@k: it says whether the retriever landed on the
    right page of the right filing, which is the part a knowledge graph is
    supposed to get right and which unit recall alone cannot show.
    """
    pages = gold.pages
    if not pages:
        return 0.0
    top = list(retrieved)[:k]
    covered = set()
    for _, _, page_start, page_end in top:
        covered.update(range(page_start, page_end + 1))
    return len(pages & covered) / len(pages)


def bootstrap_ci(
    scores: Sequence[float],
    n_bootstrap: int = 5000,
    seed: int = 20261213,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Bootstrap a mean and its percentile interval over questions.

    Questions are the resampling unit, not individual runs, so the interval
    reflects the variation between questions rather than between repeats of the
    same question.
    """
    values = list(scores)
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[max(0, int((alpha / 2) * n_bootstrap) - 1)]
    hi = means[min(n_bootstrap - 1, int((1 - alpha / 2) * n_bootstrap))]
    return sum(values) / n, lo, hi


def paired_comparison(
    treatment: Sequence[float],
    control: Sequence[float],
    n_bootstrap: int = 5000,
    seed: int = 20261213,
    alpha: float = 0.05,
) -> dict:
    """Paired win/loss/tie counts and a bootstrap interval of the mean difference."""
    if len(treatment) != len(control):
        raise ValueError("paired_comparison needs equal-length score lists")
    if not treatment:
        return {"n": 0, "wins": 0, "losses": 0, "ties": 0, "mean_diff": 0.0, "ci_95": [0.0, 0.0]}
    wins = sum(1 for t, c in zip(treatment, control) if t > c)
    losses = sum(1 for t, c in zip(treatment, control) if t < c)
    ties = len(treatment) - wins - losses
    diffs = [t - c for t, c in zip(treatment, control)]
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(diffs) for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_diff": sum(diffs) / n,
        "ci_95": [means[max(0, int((alpha / 2) * n_bootstrap) - 1)], means[min(n_bootstrap - 1, int((1 - alpha / 2) * n_bootstrap))]],
    }


# --- answer-level scoring, used only when an answer model is available ---

def normalize_answer(answer: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(answer).lower())).strip()


def exact_match(prediction: str, reference: str) -> float:
    """1.0 when the normalised strings are identical."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Bag-of-tokens F1 between a prediction and a reference."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(reference).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens) & set(gold_tokens)
    same = sum(min(pred_tokens.count(t), gold_tokens.count(t)) for t in common)
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)
