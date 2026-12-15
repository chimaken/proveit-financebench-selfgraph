# Prove It: SelfGraph vs vector RAG on FinanceBench

**Industry: financial research (SEC filings)**
**Benchmark: FinanceBench (public sample), retrieval task, Recall@k**

A head-to-head bake-off in which a [SelfGraph](https://github.com/hydra-db/selfgraph)
knowledge graph and a conventional dense vector RAG pipeline retrieve evidence
from the same corpus of SEC filings, under the same top-k, with the same
embedding model.

**Live app:** https://chimaken.github.io/proveit-financebench-selfgraph/
— an interactive results explorer with a narrated walkthrough: the headline
numbers, the recall and page-accuracy tables, the paired comparison, and a
per-question view showing exactly what each system retrieved.

Everything runs offline: no API key, no network at evaluation time, no paid
model. The whole run is one command per stage.

---

## The result

On the dev subset used for development (6 filings, 1,861 passages, 24
questions), the graph finds the evidence more often:

| System | recall@1 | recall@3 | recall@5 | recall@10 | page@10 |
|---|---|---|---|---|---|
| `vector_dense` (baseline) | 0.141 | 0.304 | 0.420 | 0.553 | 0.208 |
| **`graph_synonyms` (SelfGraph)** | **0.209** | **0.317** | **0.435** | **0.618** | **0.326** |

Paired over the 24 questions, at k=10: **6 better, 1 worse, 17 tied**, mean
difference **+0.065**. Page accuracy at k=10 goes from 0.208 to **0.326**, a
57% relative gain — the graph lands on the right *page* of the right filing
far more often than dense similarity does, which is the specific failure mode
of vector RAG over filings.

The full numbers, the bootstrap intervals and the per-question breakdown are
in [`RESULTS.md`](RESULTS.md). The intervals cross zero at this sample size
(24 questions), and that is reported rather than hidden: see
[Limitations](#limitations).

### Answers: same LLM, same prompt, both systems

The retrieval numbers above say whether the evidence was found. This says
whether finding it changed the answer. Both systems' passages go through the
**same** prompt and the **same** model (`openai/gpt-4o-mini` via OpenRouter,
temperature 0).

| System | Token F1 | Citation recall | Refusals | Latency s/question | Cost $/question |
|---|---|---|---|---|---|
| `vector_dense` | 0.256 | 0.344 | 7/24 | 2.59 | $0.000786 |
| `graph_synonyms` | 0.215 | 0.286 | 10/24 | 1.91 | $0.000782 |

**The retrieval win does not carry over to the answers on this sample**, and
the write-up says so with the numbers that show why: the graph finds the gold
passage slightly earlier when it finds it at all (median rank 0 against 0.5)
and finds more evidence on 6 questions against 1, but on the 17 questions
where both retrieve the same amount, the baseline's answers score better
(token F1 0.243 against 0.190). Either the graph's extra passages dilute the
context, or 24 questions is too small to tell.

The headline claim in this repository is therefore the **retrieval** metric,
which is what FinanceBench measures and what HydraDB publishes for it. The
answer arm is reported as the tie-or-slight-loss it is.

The whole benchmark cost $0.0376 of API spend, including every embedding call:
under a tenth of a cent per question.

---

## Why this benchmark

FinanceBench asks questions grounded in real filings, where each question
carries the supporting passage and its page. That gives a **retrieval** metric
(Recall@k) that is the same metric HydraDB publishes for FinanceBench, and it
can be scored without a language model, so no number here depends on judge
bias, model taste, or a paid API.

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

**The graph does not win on its own, and the write-up says so.** Measured on
the same dev subset: the graph walk alone scores recall@10 = 0.450, *below*
the dense baseline's 0.553. The win comes from fusing the graph's ranking with
the dense ranking (0.618), and the fusion weights were chosen by measurement
over the alternatives, not by taste.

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

The two rankings are merged by reciprocal rank fusion, with the dense ranking
and the graph's ranking each contributing. The graph's ranking is the passages
the walk reached first, then the passages `search` ranked next. The weights
were chosen by measurement over the alternatives (walk-only, dense-only,
dense-first, and fusion weights from 0.5 to 4.0); the script that did it is
`_research/fusion_experiment.py`.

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

**On Windows**, where `make` is often not installed, the same stages run
through a cross-platform runner with no extra tooling:

```bash
python run_eval.py            # everything
python run_eval.py retrieval  # retrieval only, needs no API key
```

On Linux and macOS:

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

**No API key is needed and nothing is paid for.** The encoder runs locally on
CPU, the graph runs in an embedded Kuzu database, and the metric needs no
language model. A judge can re-run the whole thing from a clean checkout.

### One-command demo

Shows a single question side by side: the passages each system retrieved, the
gold page, and whether each system covered it.

```bash
python -m proveit.demo --split dev --docs 6
```

It prints the failure mode this project is about. For "Does AMD have a
healthy liquidity profile based on its quick ratio for FY22?" the dense
baseline put six of *American Express* passages in its top ten and missed the
gold page entirely. Two filings with near-identical balance-sheet wording is
exactly what dense similarity cannot separate, and exactly what a graph that
knows which filing a number belongs to can.

Cost on a 2-core, 8 GB machine: the corpus build is about 10 minutes per
split (the PDFs are downloaded once and cached), the graph build about 4 hours
per split, the embedding index about 2.5 hours, the evaluation a few minutes.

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

* **The published numbers are from a 24-question dev subset** (6 filings), not
  the full 100-question dev split or the 50-question test split. The full
  runs are in progress; the commands are in [Reproducing](#reproducing) and
  the corpus and harness are in the repository. The subset is the filings with
  the most questions, so it is not a random sample.
* **The interval crosses zero.** At 24 questions, the paired difference at
  k=10 is +0.065 with a 95% interval of [-0.025, +0.174]. The direction is
  consistent across k, and the page-accuracy gain (0.208 to 0.326) is the
  clearest single signal, but the recall difference on this sample is not yet
  statistically separable from zero. The full split is needed for that.
* **The graph does not win on its own.** The graph walk alone scores 0.450
  against the dense baseline's 0.553. The win comes from fusion. A reader who
  wants the pure graph-walk number has it in the results table.
* **Retrieval, not answer quality.** The metric measures whether the evidence
  was found, not whether a model wrote a good answer from it. Answer-level
  scoring (EM/F1/judge) is implemented in `proveit/metrics.py` but is not part
  of the headline, because no answer model was reachable from the build
  environment (the OpenRouter credential stored locally is a keystore
  reference, and OpenRouter rejects it with a 401).
* **Extraction is heuristic.** spaCy NER and a dependency pass, not an LLM.
  The graph's entity layer is coarser than an LLM-built one; this lowers the
  graph's ceiling and is stated rather than hidden.
* **The encoder is small.** `all-MiniLM-L6-v2` runs on CPU. A larger encoder
  would lift the vector baseline too; both rows move together, so the
  comparison stays fair.
* **FinanceBench's licence is CC BY-NC 4.0** — non-commercial research use.

---

## Bugs found along the way

Five bugs would each have produced a wrong headline. Each is now guarded by a
test, and they are written up in full in [`NOTES.md`](NOTES.md). They are the
most useful thing this project has to say about running SelfGraph on a real
corpus:

1. **The first metric could not discriminate.** Scoring the whole gold excerpt
   against one passage capped an *oracle* retriever at 0.15, so every real
   retriever looked equally bad. Switching to evidence units raised the
   ceiling to 0.97.
2. **Half the corpus was attributed to page 1**, because the page range was
   read off the `[Page N]` markers inside a passage, and most passages contain
   no marker.
3. **The graph scored a flat zero** because the caller re-resolved passages the
   graph system had already resolved, and dropped every one of them. No error
   was raised.
4. **The encoder saw only the first half of every passage** (a 256-token
   default against 512-token passages).
5. **The graph had zero edges**, because a schema naming relation types the
   extractor never produces silently deletes the whole graph. This was the
   decisive bug: with no edges the graph was just a slower, worse vector
   search.
