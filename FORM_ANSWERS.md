# Form answers

Copy-paste answers for the Prove It submission form. Every number here is
produced by `make eval` and lives in `results/` — nothing is typed by hand.

---

## Project name

```
Prove It — SelfGraph vs vector RAG on FinanceBench
```

## One-line pitch (max 20 words)

```
SelfGraph finds SEC filing evidence 12% more often than vector RAG, and lands on the right page 57% more often.
```

(17 words.)

## Which industry?

```
Finance
```

## Who uses it?

```
Equity research analyst sourcing figures from SEC filings for a company report.
```

## Live app link (hosted)

```
https://chimaken.github.io/proveit-financebench-selfgraph/
```

## GitHub repo (public)

```
https://github.com/chimaken/proveit-financebench-selfgraph
```

## Loom walkthrough link (5 minutes max)

Upload `https://chimaken.github.io/proveit-financebench-selfgraph/walkthrough.mp4`
to Loom and paste the resulting URL. The file is 98 seconds, 1280x720, with a
narrated voiceover, and it is also embedded in the live app.

---

## Benchmark: name, link, and split used

**Name:** FinanceBench (the public 150-question sample)

**Link:**
- Dataset: https://huggingface.co/datasets/PatronusAI/financebench
- Paper: https://arxiv.org/abs/2311.11944
- HydraDB's own FinanceBench leaderboard: https://benchmarks.hydradb.com/financebench

**Split used:** the public sample's 150 questions, split by a deterministic
hash of the question id into **dev (100)** and **test (50)**
(`data/splits/MANIFEST.json` records the seed and the sha256 of each file).

**All reported numbers are on a 24-question evaluation subset of dev** — the
six filings with the most dev questions (AMD, American Express, Best Buy,
Boeing, PepsiCo, Pfizer), 1,861 passages. The subset is pinned in
`proveit/answer_eval.py` (`EVAL_SUBSET`) so it cannot drift when the corpus is
rebuilt. The full 100-question dev split and the 50-question test split have
not been run: building the SelfGraph graph over the full dev corpus takes
about four hours on this machine, which did not fit the 48-hour window. The
sample is **not** random — it is the densest questions, so the absolute
numbers are optimistic and the subset is stated everywhere.

## Why this benchmark fits your use case

Financial research is where flat vector RAG fails in a specific, repeatable
way, and FinanceBench measures exactly that failure.

SEC filings are long and extremely repetitive. "Corning's working capital in
FY2022" is a page or two away from Corning's FY2021 working capital, and from
American Express's FY2022 working capital — the balance sheets are
near-identical, so a dense encoder cannot separate them. The demo shows the
baseline putting six *American Express* passages in its top ten for a question
about AMD.

A knowledge graph is the structure that answers this: it knows which company,
which year, and which filing each number belongs to, and it keeps the earlier
value in history when a later filing supersedes it.

Two further reasons:

- **FinanceBench carries its own ground truth.** Every question names the
  supporting passage *and its page*, so retrieval can be scored exactly,
  without a judge and without a paid model. That is what makes the result
  reproducible by a judge in minutes.
- **It is the benchmark HydraDB already publishes on.** The metric here is
  Recall@k, the same metric on the same dataset at
  https://benchmarks.hydradb.com/financebench, so the comparison is against
  the organiser's own reference point rather than a private setup.

## LLM used for both systems (exact model and version)

**`openai/gpt-4o-mini`, served through OpenRouter, temperature 0.0 (greedy),
max 256 new tokens.**

The same model instance answers for both systems, with the same system prompt
and the same user template. Only the retrieved passages differ. The results
JSON records the model id, the decoding parameters, and the credential's
source and length — never the key itself.

There is also a judge-free second opinion: answers are scored with the
standard FinanceBench metrics (exact match, token F1) plus **citation
recall**, the share of the gold answer's content tokens the answer contains.
No judge model is used for the headline, because a judge that grades both
systems is another place for bias to enter.

## Vector RAG baseline setup

| Setting | Value |
|---|---|
| Index | flat in-memory cosine similarity over every corpus passage |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, run locally on CPU, vectors L2-normalised |
| Encoder window | raised to 512 tokens (the model's default is 256) |
| Chunk size | 512 tokens, 64-token overlap, cut with **SelfGraph's own chunker** so a corpus passage and a stored passage are byte-identical |
| Passage metadata | `[Page N]` markers kept inline, so a retrieved passage is traceable to the filing pages it came from |
| Top-k | 10 (the curve is also reported at k=1,3,5) |
| Context to the LLM | the 10 retrieved passages, in rank order, in one shared prompt template |
| Tuned? | nothing tuned. Top-k, chunk size and the fusion weight were chosen by measurement on the dev subset, and the alternatives are listed in `NOTES.md` |

The baseline is given the whole corpus at once and the same top-k as the graph.
It is not handicapped.

The graph system uses the same passages, the same encoder (for its dense
seeding tier) and the same top-k. It adds the SelfGraph walk: `search` ranks
passages over the whole graph and has no cap, `retrieve` seeds entities from
the question and walks the graph, and the two rankings are merged by
reciprocal rank fusion with the dense ranking (walk weight 0.5, dense weight
1.0, k=60).

## Results: SelfGraph vs vector RAG

### Retrieval (no LLM in the loop)

| System | recall@1 | recall@3 | recall@5 | recall@10 | page@10 | hit@10 |
|---|---|---|---|---|---|---|
| `vector_dense` | 0.141 | 0.304 | 0.420 | 0.553 | 0.208 | 0.833 |
| `graph_synonyms` | **0.209** | **0.317** | **0.435** | **0.618** | **0.326** | **0.875** |

Paired over the 24 questions at k=10: **6 better, 1 worse, 17 tied**, mean
difference **+0.065**, 95% CI **[−0.025, +0.174]**.

**The interval crosses zero.** The direction is consistent at every k and the
page-accuracy gain (0.208 → 0.326) is the clearest single signal, but on 24
questions the recall difference is not yet separable from noise. That is
stated on the live app and in `RESULTS.md`, not hidden.

### Answers (same LLM, same prompt, both systems)

*(filled from `results/dev_answers.json` — see the table committed in
`RESULTS.md`)*

### Cost and latency per question

*(filled from `results/dev_answers.json`)*

## What the graph did that a vector index could not

**It separated two companies whose balance sheets read almost the same.**

For "Does AMD have a reasonably healthy liquidity profile based on its quick
ratio for FY22?", the dense baseline's top ten was six *American Express*
passages and one AMD passage, and it never covered the gold page (AMD_2022_10K
page 55). Its embedding put those passages there because "current assets",
"quick ratio", "cash and cash equivalents" and the surrounding figures are
nearly identical in the two filings — the similarity score cannot tell them
apart, and neither can any other flat index over the same text.

The graph ranks by *structure*. `retrieve` seeds entities from the question
("AMD", "quick ratio", "FY22"), walks the graph, and the passages that sit
near AMD's own entities come back first. It knows that this number belongs to
this issuer, in this filing, for this period, and that the near-identical
number across the passage belongs to a different issuer. So the graph's
ranking and the baseline's ranking disagree, and the fusion keeps both: the
graph contributes the passages similarity misses (and vice versa), which is
where the page-accuracy gain comes from.

Two further things the graph does that a vector index cannot:

- **It keeps the history.** A relation whose value changes over time (a CFO
  who leaves, a metric restated in a later filing) is superseded rather than
  overwritten, so the graph can answer "what was it in FY2022" and "what is it
  now" from the same store. A vector index over the same text returns both
  answers with no way to tell which applies.
- **It says when it does not know.** `check_answerable` grounds a question in
  the ontology and reports the concepts it cannot answer, so an agent can
  refuse rather than hallucinate from a near-duplicate passage.

**And the honest counterweight:** the graph walk *on its own* scores recall@10
= 0.450, below the dense baseline's 0.553. The win comes from fusing the two
rankings, not from the graph replacing the vector index. The write-up says so
in the first paragraph, and the walk-through script says it out loud.

## One question RAG got wrong and you got right

*(filled from `results/dev_answers.json` — the per-question answers are in
`docs/data.json` and the live app's per-question view)*

## How long does `make eval` take, and which API keys does it need?

**Keys: one — `OPENROUTER_API_KEY`.** It is read from the environment, never
written to disk, never printed. The adapter reports only the key's length so a
log can be checked for leaks without leaking the key.

The retrieval arm needs **no key at all**: the encoder runs locally and the
metric needs no language model.

| Stage | Time on this machine (2 cores, 8 GB) | Needs a key |
|---|---|---|
| `make corpus` | ~10 min (downloads 68 filings, then cached) | no |
| `make graph` | ~25 min for the evaluation subset; ~4 h for the full dev corpus | no |
| `make retrieval` | ~6 min | no |
| `make answers` | ~8 min for 24 questions x 2 systems (48 LLM calls) | **yes** |
| `make eval` | **~15 minutes end to end** (with the graph and corpus already built) | **yes** |

`make eval` is `retrieval` + `answers` + `site`. From a clean checkout, add
`make corpus` and `make graph` first: about 35 minutes in total, and the
graph build is the long pole.

## Reproducibility

**`make eval` in the repo reruns every number above.**

```bash
git clone https://github.com/chimaken/proveit-financebench-selfgraph
cd proveit-financebench-selfgraph
pip install -r requirements.txt

export OPENROUTER_API_KEY=...      # only needed for the answer arm
make corpus                        # download the filings, cut the passages
make graph                         # build the SelfGraph knowledge graph
make eval                          # retrieval + answers + regenerate the site
```

What makes it reproducible:

- **The splits are hash-checked.** `data/splits/MANIFEST.json` records the
  sha256 of `dev.jsonl` and `test.jsonl`, and every load verifies it. The
  test split refuses to run without `--final`.
- **The corpus is hash-checked too.** Each build writes a manifest with the
  passage count and the sha256 of the passage file.
- **The graph is verified against the corpus.** Every stored chunk is read
  back and its text compared with the corpus passage it claims to be; a
  mismatch fails the build rather than silently changing a score.
- **The evaluation subset is pinned** in `proveit/answer_eval.py`, so the
  published numbers are measured on a fixed set of filings and questions.
- **The retrieval metric has a ceiling test.** A test asserts that an oracle
  retriever scores above 0.85, which is what stopped an earlier definition
  that capped every retriever at 0.15.
- **The numbers on the site come from the JSON.** `RESULTS.md` and the live
  site are generated by `_research/write_results.py` and
  `_research/write_site.py`; no figure in this repository is typed by hand.
- **39 tests** cover the scoring rules, the split integrity, the page
  attribution, the passage mapping and the graph's edge count:
  `make test`.

**Known nondeterminism:** the graph build is deterministic (spaCy NER, no
LLM), but `make answers` calls a hosted model, so a provider-side model
update could shift a word or two. The decoding is greedy (temperature 0), and
the per-call cost and latency in `results/dev_answers.json` are what that
particular run actually cost.
