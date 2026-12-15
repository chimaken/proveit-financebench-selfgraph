"""Tests for the scoring and corpus layer.

No network, no model, no graph: these cover the parts that decide whether a
result is correct.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from proveit.metrics import (  # noqa: E402
    GoldEvidence,
    GoldSet,
    bootstrap_ci,
    content_tokens,
    evidence_units,
    exact_match,
    hit_at_k,
    normalize_answer,
    page_accuracy_at_k,
    paired_comparison,
    recall_at_k,
    token_f1,
)

WORKSPACE = Path(__file__).resolve().parent.parent

# A gold excerpt with two content lines, each long enough to be an evidence unit.
EXCERPT = (
    "Consolidated Balance Sheets\n"
    "Corning Incorporated and Subsidiary Companies\n"
    "Current assets:\n"
    "Cash and cash equivalents 1,671 2,148\n"
    "Trade accounts receivable net 1,721 2,004\n"
    "Inventories 2,904 2,481\n"
)


def make_gold(text: str = EXCERPT, page: int = 10) -> GoldSet:
    return GoldSet(
        question_id="q1",
        evidences=[GoldEvidence(doc_name="doc", page_num=page, text=text)],
    )


def test_content_tokens_drops_stopwords():
    tokens = content_tokens("The company reported 7432 million in revenue")
    assert "the" not in tokens
    assert "7432" in tokens
    assert "revenue" in tokens


def test_evidence_units_split_on_lines_and_drop_fragments():
    units = evidence_units(EXCERPT)
    # "Current assets:" is too short to be a unit; the numeric lines are kept.
    assert len(units) >= 3
    for unit in units:
        assert len(unit) >= 2


def test_evidence_units_ignore_empty_excerpt():
    assert evidence_units("") == []
    assert evidence_units("\n\n") == []


def test_recall_finds_units_in_the_right_passage():
    gold = make_gold()
    passage = (
        "Consolidated Balance Sheets Corning Incorporated and Subsidiary Companies "
        "Cash and cash equivalents 1,671 2,148 Trade accounts receivable net 1,721 2,004 "
        "Inventories 2,904 2,481"
    )
    assert recall_at_k([("p1", passage, 10, 10)], gold, 10) == 1.0
    assert hit_at_k([("p1", passage, 10, 10)], gold, 10) == 1.0


def test_recall_is_zero_when_the_passage_is_unrelated():
    gold = make_gold()
    unrelated = "The company operates in two reportable segments worldwide and sells products."
    assert recall_at_k([("p1", unrelated, 10, 10)], gold, 10) == 0.0
    assert hit_at_k([("p1", unrelated, 10, 10)], gold, 10) == 0.0


def test_recall_is_partial_when_some_units_are_found():
    gold = make_gold()
    partial = (
        "Consolidated Balance Sheets Corning Incorporated and Subsidiary Companies "
        "Cash and cash equivalents 1,671 2,148"
    )
    score = recall_at_k([("p1", partial, 10, 10)], gold, 10)
    assert 0.0 < score < 1.0


def test_recall_respects_k():
    gold = make_gold()
    passage = (
        "Consolidated Balance Sheets Corning Incorporated and Subsidiary Companies "
        "Cash and cash equivalents 1,671 2,148 Trade accounts receivable net 1,721 2,004 "
        "Inventories 2,904 2,481"
    )
    ranked = [("p0", "unrelated text about segments", 40, 40), ("p1", passage, 10, 10)]
    assert recall_at_k(ranked, gold, 1) == 0.0
    assert recall_at_k(ranked, gold, 2) == 1.0


def test_recall_counts_each_unit_once():
    gold = make_gold()
    passage = (
        "Consolidated Balance Sheets Corning Incorporated and Subsidiary Companies "
        "Cash and cash equivalents 1,671 2,148 Trade accounts receivable net 1,721 2,004 "
        "Inventories 2,904 2,481"
    )
    # The same passage twice must not count twice.
    assert recall_at_k([("p1", passage, 10, 10), ("p2", passage, 10, 10)], gold, 10) == 1.0


def test_page_accuracy_uses_the_page_range():
    gold = make_gold(page=10)
    assert page_accuracy_at_k([("p1", "text", 10, 10)], gold, 10) == 1.0
    assert page_accuracy_at_k([("p1", "text", 12, 14)], gold, 10) == 0.0
    # A passage that spans the gold page counts.
    assert page_accuracy_at_k([("p1", "text", 9, 11)], gold, 10) == 1.0


def test_page_accuracy_without_page_information():
    gold = make_gold(page=None)
    assert page_accuracy_at_k([("p1", "text", 1, 2)], gold, 10) == 0.0


def test_bootstrap_ci_brackets_the_mean():
    values = [1.0] * 50 + [0.0] * 50
    mean, lo, hi = bootstrap_ci(values, n_bootstrap=1000)
    assert lo < mean < hi
    assert 0.4 < mean < 0.6


def test_bootstrap_ci_is_deterministic():
    values = [0.1, 0.4, 0.9, 0.3]
    assert bootstrap_ci(values, n_bootstrap=500) == bootstrap_ci(values, n_bootstrap=500)


def test_paired_comparison_counts():
    treatment = [1.0, 1.0, 0.0, 0.5]
    control = [0.0, 1.0, 0.0, 0.5]
    stats = paired_comparison(treatment, control, n_bootstrap=500)
    assert stats["wins"] == 1
    assert stats["losses"] == 0
    assert stats["ties"] == 3
    assert stats["n"] == 4


def test_paired_comparison_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_comparison([1.0], [1.0, 2.0])


def test_answer_scoring():
    assert exact_match("Yes, 7432", "yes 7432") == 1.0
    assert exact_match("Yes", "No") == 0.0
    assert token_f1("7432 million", "7432 million") == 1.0
    assert 0.0 <= token_f1("nothing alike", "7432 million") <= 1.0
    assert normalize_answer("Hello,  World!") == "hello world"


def test_frozen_splits_match_their_recorded_hash():
    """The split files must not have drifted from the manifest."""
    manifest = json.loads((WORKSPACE / "data/splits/MANIFEST.json").read_text(encoding="utf-8"))
    import hashlib

    for split in ("dev", "test"):
        raw = (WORKSPACE / f"data/splits/{split}.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest[f"{split}_sha256"]


def test_test_split_is_not_used_for_tuning():
    """The dev and test splits must not overlap."""

    def ids(split):
        path = WORKSPACE / f"data/splits/{split}.jsonl"
        return {
            json.loads(line)["financebench_id"]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    assert not ids("dev") & ids("test")


def test_oracle_ceiling_is_high_enough_to_discriminate():
    """A perfect retriever must score near the top of the metric.

    This is the guard on the metric itself. An earlier definition scored the
    whole gold excerpt against a single passage, and an oracle retriever
    reached only 0.15, which made every real retriever look equally bad. With
    evidence units the oracle ceiling is high, so the measure can separate a
    good retriever from a bad one.
    """
    from proveit.corpus import load_passages
    from proveit.evaluator import build_questions

    passages = load_passages("dev")
    questions = build_questions("dev", limit=25)
    by_doc: dict[str, list] = {}
    for passage in passages:
        by_doc.setdefault(passage.doc_id, []).append(passage)

    scores = []
    for question in questions:
        units = question.gold.units
        if not units:
            continue
        best = 0.0
        for passage in by_doc.get(question.doc_name, []):
            tokens = content_tokens(passage.text)
            if not tokens:
                continue
            found = sum(
                1
                for unit in units
                if len(unit & tokens) / len(unit) >= 0.8
            )
            best = max(best, found / len(units))
        scores.append(best)

    ceiling = sum(scores) / len(scores)
    assert ceiling > 0.85, f"oracle ceiling {ceiling:.3f} is too low to discriminate"
