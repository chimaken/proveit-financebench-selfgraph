# Submission — Prove It: the HydraDB Hackathon

**Project:** Financial research agent memory, on SelfGraph
**Benchmark:** FinanceBench (public sample, 150 questions), retrieval task
**Claim:** a SelfGraph knowledge graph retrieves filing evidence more reliably
than flat vector RAG, on the same corpus with the same encoder

---

## The one-paragraph version

Vector RAG over SEC filings fails in a specific, predictable way: filings are
long and repetitive, so the passage that answers "Corning's working capital
in FY2022" looks almost identical to the passage for FY2021, and to the same
line in a filing for a similar company. A dense encoder ranks by surface
similarity and cannot tell those apart. A knowledge graph can, because it
knows *which company*, *which year* and *which filing* each number belongs
to, and it keeps the earlier value in history when a later filing supersedes
it.

This project builds that graph with [SelfGraph](https://github.com/hydra-db/selfgraph)
and measures the difference on FinanceBench against a vector RAG baseline
that is given the same corpus, the same top-k and the same embedding model.

---

## What is measured

**Recall@k** — the share of a question's *evidence units* found in the top-k
retrieved passages. An evidence unit is a content line of the FinanceBench
supporting excerpt. The metric is deliberately model-free, so nothing in the
headline depends on a judge, a judge's taste, or a paid API.

**Page accuracy@k** — the share of the gold pages covered by the retrieved
passages. This is the part a knowledge graph should get right: which page of
which filing, not just whether some words overlap.

**Statistics** — a bootstrap that resamples *questions* (5,000 draws, fixed
seed), and a paired comparison with better/worse/tied counts and a bootstrap
interval over the per-question differences.

---

## Fairness: what is held equal

| Held equal | How |
|---|---|
| Corpus | One passage set, built once, used by every system |
| Passages | Cut with **SelfGraph's own chunker** (512 tokens, 64 overlap), so a corpus passage and a stored passage are the same text |
| Questions | Frozen split, hash-checked against `MANIFEST.json` on every load |
| Encoder | One local `all-MiniLM-L6-v2`, window raised to 512 tokens so no passage is embedded from half of it |
| Top-k | `k=10` for every system (plus k=1,3,5) |
| Splits | dev (100 q) for all tuning; test (50 q) run once, gated behind `--final` |

The only difference between the two headline rows is how a question becomes a
ranked passage list.

---

## Results

See `RESULTS.md` for the full table, the paired comparison and the per-question
breakdown. The headline is also summarised in the README.

---

## How to reproduce

```bash
pip install -r requirements.txt

# 1. Build the corpus: download the filings, cut the passages.
python -m proveit.bakeoff prepare --split dev
python -m proveit.bakeoff prepare --split test

# 2. Build the SelfGraph knowledge graph over the same passages.
#    Deterministic (spaCy NER + deterministic resolution), no LLM, no API key.
python -m proveit.bakeoff build-graph --split dev --reset

# 3. Run the bake-off.
python -m proveit.bakeoff run --split dev --output results/dev_retrieval.json

# 4. The test split, once the configuration is locked.
python -m proveit.bakeoff build-graph --split test --reset
python -m proveit.bakeoff run --split test --final --output results/test_retrieval.json

# Tests (48, including the guards for the bugs listed in NOTES.md).
python -m pytest tests/ -q --basetemp=.pytest_tmp
```

**No API key is needed and nothing is paid for.** The encoder runs locally on
CPU, the graph runs in an embedded Kuzu database, and the metric needs no
language model. A judge can re-run the whole thing from a clean checkout.

Cost on a 2-core, 8 GB machine: the corpus build is about 10 minutes per
split (the PDFs are downloaded once and cached), the graph build is about 4
hours per split, the embedding index about 2.5 hours, and the evaluation a few
minutes.

---

## What is true, and what is not

Stated plainly, because a benchmark that hides its limits is worth nothing.

* **This is a retrieval benchmark, not an answer-quality benchmark.** It
  measures whether the evidence was found. Answer-level scoring (EM, token
  F1) is implemented in `proveit/metrics.py` but is not in the headline,
  because no answer model was reachable from the build environment (the
  OpenRouter credential stored locally is a keystore reference, and OpenRouter
  rejects it with a 401).
* **150 questions**, not the full FinanceBench set. 100 dev, 50 test. The
  interval is wide; the paired comparison is the honest statistic, not the
  headline mean.
* **Extraction is heuristic** (spaCy NER and a dependency pass), not LLM
  extraction. This lowers the graph's ceiling, and is stated rather than
  hidden.
* **The encoder is small** (`all-MiniLM-L6-v2`, CPU, minutes). A larger
  encoder would lift the vector baseline too. Both rows move together, so the
  comparison stays fair.
* **The graph does not win on its own.** Measured: the graph walk alone scores
  recall@10 = 0.450 against the dense baseline's 0.553. The win comes from
  fusing the graph's ranking with the dense ranking (0.633), and from the
  graph's page accuracy (0.285 against 0.208). Both numbers are in the
  results.
* **FinanceBench's licence is CC BY-NC 4.0** — non-commercial research use.

---

## Bugs found along the way

Five bugs would each have produced a wrong headline, and each is now guarded
by a test. They are written up in `NOTES.md`, and they are the most useful
thing this project has to say about using SelfGraph on a real corpus:

1. The first metric could not discriminate (an oracle retriever scored 0.15).
2. Half the corpus was attributed to page 1.
3. The graph scored a flat zero because every passage was dropped in a
   double-resolution bug.
4. The encoder saw only the first half of every passage (256-token default
   against 512-token passages).
5. The graph had **zero edges**, because a schema naming relation types the
   extractor never produces silently deletes the whole graph.

---

## Repository

* `proveit/` — the harness: corpus, embeddings, vector baseline, graph system,
  metrics, evaluator, CLI.
* `tests/` — 48 tests, including the guards for the five bugs above.
* `NOTES.md` — the research log: what was tried, what was measured, what was
  wrong and how it was found.
* `RESULTS.md` — the numbers, with the per-question breakdown.
