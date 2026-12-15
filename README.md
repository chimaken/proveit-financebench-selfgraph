# Prove It: SelfGraph vs vector RAG on FinanceBench

**Industry: financial research (SEC filings)**
**Benchmark: FinanceBench (public sample), retrieval task, Recall@k**

A head-to-head bake-off in which a [SelfGraph](https://github.com/hydra-db/selfgraph)
knowledge graph and a conventional dense vector RAG pipeline retrieve evidence
from the same corpus of SEC filings, under the same top-k, with the same
embedding model.

Everything runs offline: no API key, no network at evaluation time, no paid
model. The whole run is one command per stage and reproduces in minutes.

---

## Why this benchmark

FinanceBench asks questions grounded in real filings, where each question
carries the supporting passage and its page. That gives a **retrieval** metric
(Recall@k) that is the same metric HydraDB publishes for FinanceBench, and it
can be scored without a language model, so no number in this README depends on
judge bias, model taste, or a paid API.

Financial research is also where vector RAG hurts most: filings are long,
repetitive, and full of near-identical tables from different years and
different companies. The question "what was X's working capital in FY2022" is
a page or two away from the FY2021 working capital of the same company and
from the FY2022 working capital of a similar company. Dense similarity has no
way to tell those apart; a graph that knows which company, which year, and
which filing each number belongs to can.

---

## The claim under test

> Given the same corpus, the same questions, the same top-k and the same
> encoder, retrieving through a SelfGraph knowledge graph finds the gold
> evidence more often than flat vector similarity does.

---

## Design: what is held equal

Fairness here is a property of the code, not a claim in the write-up.

| Held equal | How |
|---|---|
| Corpus | One passage set built once by `proveit.corpus`, used by every system |
| Passages | Cut with **SelfGraph's own chunker** (512 tokens, 64 overlap), so a corpus passage and a stored passage are the same text |
| Questions | Frozen split, hash-checked against `MANIFEST.json` on every load |
| Encoder | One local `all-MiniLM-L6-v2`, window raised to 512 tokens so no passage is embedded from half of it |
| Top-k | `k=10` for every system (plus k=1,3,5 for the curve) |
| Budget | 4,000-token context budget for the graph; identical for scoring |
| Splits | dev (100 q) for all tuning; test (50 q) run once, with `--final` |

Two details matter more than they look:

* **Same chunker.** SelfGraph re-chunks a source when it stores it. Cutting
  the corpus on a different boundary would mean the graph and the vector
  baseline answered over different passage sets. The corpus is cut with
  `selfgraph.extraction.chunking.chunk_text`, and a test asserts the two
  match character for character.
* **Same window.** The encoder truncates at 256 tokens by default and a
  passage is 512. The limit is raised, otherwise every passage would be
  embedded from its first half only — for both systems, so it would not have
  changed the comparison, but it would have measured the wrong thing.

The **only** difference between the two headline rows is how a question
becomes a ranked passage list:

* `vector_dense` — embed every passage, embed the question, cosine similarity, top-k.
* `graph_synonyms` — SelfGraph seeds entities from the question, walks the
  graph, and ranks the passages it reaches.

The graph system uses two SelfGraph entry points, because each answers a
different part of the question:

* `search` ranks passages over the whole graph and has no cap on how many it
  returns, so it supplies the candidate list.
* `retrieve` seeds entities from the question and walks the graph, returning
  the passages around those seeds together with the records that explain them.

Candidates are ranked by how early the graph walk reached them, with the
search order as the tie-break: a passage the walk reached first sits near the
entities the question named, which is the signal a flat similarity score
cannot express.

Extra rows are reported separately so each contribution is visible:
`vector_hybrid` (dense + BM25 fusion) and `graph_bm25` (lexical seeding only).

---

## How a retrieved passage is scored

FinanceBench's supporting evidence is an **excerpt** of a filing page (median
about 1,300 characters), while a retrieval passage is a 512-token window. A
single passage therefore cannot hold all of the excerpt.

So the evidence is split into **evidence units** — the lines of the excerpt
that carry real content — and a unit counts as found when a retrieved passage
holds at least 80% of that unit's content tokens. Recall@k is the share of a
question's evidence units found in the top k.

This choice is the difference between a metric that measures something and one
that does not. An earlier definition scored the whole excerpt against a single
passage; an **oracle** retriever that always picked the single best passage
reached only **0.15** under it, so every real retriever scored near zero and
the comparison was meaningless. Under evidence units the oracle ceiling is
**0.97**. That ceiling is asserted by a test
(`test_oracle_ceiling_is_high_enough_to_discriminate`), so the metric cannot
silently go back to saturating at zero.

Two more metrics are reported alongside it:

* **Hit@k** — 1.0 when at least one evidence unit is found.
* **Page accuracy@k** — the share of gold pages covered by the retrieved
  passages. This is the part a knowledge graph should get right: which page of
  which filing, not just whether some words overlap.

**Statistics.** Intervals come from a bootstrap that resamples *questions*
(5,000 draws, fixed seed), because the runs of one question are not
independent samples of the benchmark. The paired comparison reports
better/worse/tied counts and a bootstrap interval over the per-question
differences. Read a gap as real only when that interval leaves zero.

---

## Reproducing

```bash
pip install -r requirements.txt

# 1. Build the corpus: download the filings, cut the passages.
#    Prints a manifest with the passage count and the passage file's sha256.
python -m proveit.bakeoff prepare --split dev
python -m proveit.bakeoff prepare --split test

# 2. Build the SelfGraph knowledge graph over the same passages.
#    Deterministic (spaCy NER + deterministic resolution), no LLM, no key.
python -m proveit.bakeoff build-graph --split dev --reset

# 3. Run the bake-off.
python -m proveit.bakeoff run --split dev --output results/dev_retrieval.json

# 4. The test split, once the configuration is locked.
python -m proveit.bakeoff build-graph --split test --reset
python -m proveit.bakeoff run --split test --final --output results/test_retrieval.json

# Tests for the scoring layer.
python -m pytest tests/ -q
```

Stage 3 writes `results/<split>_retrieval.json` and a markdown summary next to
it, with the per-question scores, the retrieved passage ids and pages, the
bootstrap intervals, and the paired comparison.

---

## Layout

```
proveit/
  corpus.py         canonical passage corpus; downloads filings, cuts passages
  embeddings.py     the one local encoder both systems use
  vector_baseline.py  dense vector RAG (+ optional BM25 fusion)
  graph_system.py   SelfGraph: schema, build, retrieve, passage-index export
  metrics.py        gold-evidence matching, recall@k, hit@k, bootstrap, paired stats
  evaluator.py      the bake-off: scoring, comparison, report
  bakeoff.py        CLI: prepare / build-graph / run
tests/
  test_bakeoff.py   scoring rules, statistics, split integrity
```

---

## Limitations

Stated up front, because a benchmark that hides its limits is worth nothing.

* **The public sample is 150 questions**, not the full FinanceBench set. 100
  dev, 50 test. That is a wide interval; the paired comparison is the honest
  statistic, not the headline mean.
* **Retrieval, not answer quality.** The metric measures whether the evidence
  was found, not whether a model wrote a good answer from it. Answer-level
  scoring (EM/F1/judge) is implemented in `proveit/metrics.py` but is not part
  of the headline, because no answer model was available in the build
  environment.
* **Extraction is heuristic.** spaCy NER without an LLM. The graph's entity
  layer is coarser than an LLM-built one; this lowers the graph's ceiling and
  is stated rather than hidden.
* **The encoder is small.** `all-MiniLM-L6-v2` runs on CPU in minutes. A larger
  encoder would lift the vector baseline too; both rows move together, so the
  comparison stays fair.
* **FinanceBench's licence is CC BY-NC 4.0** — non-commercial research use.
