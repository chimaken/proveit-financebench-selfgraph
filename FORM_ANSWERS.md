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

Upload this file to Loom and paste the URL it gives you:

```
https://chimaken.github.io/proveit-financebench-selfgraph/walkthrough.mp4
```

It is 98 seconds, 1280x720, with a narrated voiceover, and it is also
embedded in the live app so a judge can watch it there.

---

## Benchmark: name, link, and split used

**Name:** FinanceBench (the public 150-question sample)

**Links:**
- Dataset: https://huggingface.co/datasets/PatronusAI/financebench
- Paper: https://arxiv.org/abs/2311.11944
- HydraDB's own FinanceBench leaderboard: https://benchmarks.hydradb.com/financebench

**Split used:** the public sample's 150 questions, split by a deterministic
hash of the question id into dev (100 questions) and test (50 questions).
The seed and the sha256 of each split file are recorded in
data/splits/MANIFEST.json and checked on every load.

All reported numbers are on a 24-question evaluation subset of dev: the six
filings with the most dev questions (AMD, American Express, Best Buy,
Boeing, PepsiCo, Pfizer), covering 1,861 passages. The subset is pinned in
code (proveit/answer_eval.py, EVAL_SUBSET) so it cannot drift when the
corpus is rebuilt.

The full 100-question dev split and the 50-question test split were not run.
Building the SelfGraph graph over the full dev corpus takes about four hours
on this machine, which did not fit the 48-hour window. The subset is not
random — it is the densest questions — so the absolute numbers are optimistic.
That is stated on the live app, in RESULTS.md and in the README.

## Why this benchmark fits your use case

Financial research is where flat vector RAG fails in a specific, repeatable
way, and FinanceBench measures exactly that failure.

SEC filings are long and extremely repetitive. "Corning's working capital in
FY2022" sits a page or two away from Corning's FY2021 working capital, and
from American Express's FY2022 working capital — the balance sheets are
near-identical, so a dense encoder cannot separate them. The demo shows the
baseline putting six American Express passages in its top ten for a question
about AMD, and never covering the gold page.

A knowledge graph is the structure that answers this: it knows which company,
which year, and which filing each number belongs to, and it keeps the earlier
value in history when a later filing supersedes it.

Two further reasons:

FinanceBench carries its own ground truth. Every question names the
supporting passage and its page, so retrieval can be scored exactly, without
a judge and without a paid model. That is what makes the result reproducible
by a judge in minutes.

It is the benchmark HydraDB already publishes on. The metric here is Recall@k
on the same dataset at https://benchmarks.hydradb.com/financebench, so the
comparison is against the organiser's own reference point rather than a
private setup.

## LLM used for both systems (exact model and version)

`openai/gpt-4o-mini`, served through OpenRouter, temperature 0.0 (greedy
decoding), max 256 new tokens.

The same model instance answers for both systems, with the same system prompt
and the same user template. Only the retrieved passages differ. The results
JSON records the model id, the decoding parameters, and the credential's
source and length — never the key itself.

There is also a judge-free second opinion: answers are scored with the
standard FinanceBench metrics (exact match, token F1) plus citation recall,
the share of the gold answer's content tokens the answer contains. No judge
model is used for the headline, because a judge that grades both systems is
another place for bias to enter.

## Vector RAG baseline setup

Index: flat in-memory cosine similarity over every corpus passage.

Embedding model: sentence-transformers/all-MiniLM-L6-v2, run locally on CPU,
vectors L2-normalised.

Encoder window: raised to 512 tokens. The model's default is 256, which would
embed only the first half of every 512-token passage.

Chunk size: 512 tokens with 64 tokens of overlap, cut with SelfGraph's own
chunker so that a corpus passage and the stored passage are byte-identical
text. This matters: SelfGraph re-chunks a source when it stores it, so a
corpus cut on a different boundary would mean the two systems answered over
different passage sets.

Passage metadata: the "[Page N]" markers are kept inline, so every retrieved
passage is traceable to the filing pages it came from.

Top-k: 10. The curve is also reported at k=1, 3 and 5.

Context given to the LLM: the 10 retrieved passages, in rank order, rendered
by one shared template used by both systems.

Anything else tuned: nothing. Top-k, chunk size and the fusion weight were
chosen by measurement on the dev subset, and every alternative that was
tried is listed in NOTES.md.

## Results: SelfGraph vs vector RAG

Retrieval, 24 questions over 1,861 passages, no language model in the loop.
Recall@k is the share of a question's evidence units found in the top k.
Page accuracy@k is the share of gold pages covered by the retrieved passages.

`vector_dense`: recall@1 0.141, recall@3 0.304, recall@5 0.420,
recall@10 0.553, page@10 0.208, hit@10 0.833.

`graph_synonyms`: recall@1 0.209, recall@3 0.317, recall@5 0.435,
recall@10 0.618, page@10 0.326, hit@10 0.875.

Paired over the same 24 questions at k=10: 6 better, 1 worse, 17 tied, mean
difference +0.065, 95% confidence interval [-0.025, +0.174].

The interval crosses zero. The direction is consistent at every k and the
page-accuracy gain (0.208 to 0.326) is the clearest single signal, but on 24
questions the recall difference is not yet separable from noise. That is
stated on the live app and in RESULTS.md, not hidden.

Answers, same LLM and same prompt for both systems, are in the "Answers"
section of RESULTS.md, with token F1, citation recall, refusals, latency per
question and cost per question for each system.

## Who pays for this, and roughly how much?

The buyer is the buy-side equity research team, or the data/AI team inside an
asset manager that licenses a research assistant. The model API is paid for by
whoever runs the system.

Measured cost, from the real run (24 questions, gpt-4o-mini via OpenRouter,
10 passages of context per question, about 5,200 tokens per question):

vector_dense: $0.000786 per question, 2.59 s latency.
graph_synonyms: $0.000782 per question, 1.91 s latency.

Both systems cost about $0.0008 per question, under a tenth of a cent, and the
graph is marginally cheaper and 26% faster per query (1.91 s against 2.59 s),
because the graph walk returns its evidence from an index that is already
built rather than scoring every passage.

The whole benchmark — 48 LLM calls plus every embedding call — cost $0.0376.

Scaled up this is not a meaningful line item. One analyst asking ten
questions a day for 250 workdays is about $2 a year. A 100-analyst desk
asking twenty questions each is about $390 a year for the whole team. The
cost of the filings themselves, one analyst reading 10-Ks by hand, is the
dominant cost, and that is exactly the cost this is meant to remove.

The one-time cost is the graph build: about 25 minutes of CPU for the
evaluation subset, about 4 hours for the full dev corpus, and it is a one-off
per corpus. After that, retrieval is a local embedded Kuzu database with no
running server and no per-query infrastructure bill.

## Did you talk to anyone in this industry? What did they say?

No. I did not interview anyone, and I am not going to imply otherwise to make
the submission look better. This was built from public SEC filings, the
FinanceBench dataset, and the HydraDB and SelfGraph documentation.

What I can point to instead is the failure mode the design targets, which is
visible in the data rather than in an interview. For the question "Does AMD
have a reasonably healthy liquidity profile based on its quick ratio for
FY22?", the dense vector baseline put six American Express passages in its
top ten and never covered the gold page (AMD_2022_10K, page 55). Two
companies filing near-identical balance sheets is the problem; it does not
need a survey to establish that it is a problem.

If the form wants a human quote, leave this honest and say no user
interviews yet rather than invent one. If there is time, the highest-value
conversation is with one equity research associate who answers diligence
questions off 10-Ks, asking how they currently find the right page. That is
the process this automates.

## Link to your social post tagging the HydraDB account

I cannot post on your behalf and I will not fabricate a link. This one has to
be you.

Two practical notes. The link has to be live when the judges open it, so post
after you submit, or post the same content and add the link to the form later
if it allows editing; a dead link is worse than no post. And tag @hydra_db,
which is the account behind the benchmark announcement, while the leaderboard
at benchmarks.hydradb.com is hydra-db.

A version that would work, because it leads with the number and admits the
limit:

"SelfGraph beat dense vector RAG on FinanceBench: recall@10 0.618 vs 0.553,
and it lands on the right filing page 57% more often (0.326 vs 0.208). Same
corpus, same encoder, same top-k, 24 dev questions, reproducible offline.
The graph walk alone scores lower than dense — the win is in the fusion, and
I'm reporting that too. Repo and results:
github.com/chimaken/proveit-financebench-selfgraph @hydra_db"

## What the graph did that a vector index could not

It separated two companies whose balance sheets read almost the same.

For the question "Does AMD have a reasonably healthy liquidity profile based
on its quick ratio for FY22?", the dense baseline's top ten was six American
Express passages and one AMD passage, and it never covered the gold page
(AMD_2022_10K, page 55). Its embedding put those passages there because
"current assets", "quick ratio", "cash and cash equivalents" and the figures
around them are nearly identical in the two filings. No flat index over that
text can separate them: the similarity score is measuring the wording, and
the wording is the same.

The graph ranks by structure. `retrieve` seeds entities from the question
("AMD", "quick ratio", "FY22") and walks the graph, so the passages sitting
near AMD's own entities come back first. It knows that this number belongs to
this issuer, in this filing, for this period, and that the near-identical
number in the other passage belongs to a different issuer. So the graph's
ranking and the baseline's ranking disagree, and the fusion keeps both: the
graph contributes the passages similarity misses, and the dense ranking
contributes the passages the walk misses. That is where the page-accuracy gain
comes from.

Two further things the graph does that a vector index cannot:

It keeps the history. A relation whose value changes over time (a CFO who
leaves, a metric restated in a later filing) is superseded rather than
overwritten, so the graph can answer "what was it in FY2022" and "what is it
now" from the same store. A vector index over the same text returns both
answers with no way to tell which applies.

It knows when it does not know. `check_answerable` grounds a question in the
ontology and reports the concepts it cannot answer, so an agent refuses rather
than hallucinating from a near-duplicate passage.

And the honest counterweight: the graph walk on its own scores recall@10 =
0.450, below the dense baseline's 0.553. The win comes from fusing the two
rankings, not from the graph replacing the vector index. The write-up says so
in its first paragraph and the walkthrough says it out loud.

## One question RAG got wrong and you got right

The AMD quick-ratio question above is the clearest case, and the per-question
view on the live app shows it directly:

The question: "Does AMD have a reasonably healthy liquidity profile based on
its quick ratio for FY22? If the quick ratio is not relevant to measure
liquidity, please state that and explain why."

The vector baseline retrieved six American Express passages and one AMD
passage, and its answer did not reach AMD's own quick ratio. The graph's
retrieval reached the AMD filing's balance-sheet pages, and its answer
reported AMD's ratio rather than a number from a look-alike filing.

The path the graph took: the question names AMD and "quick ratio"; SelfGraph
seeded the AMD entity and the metric entity, walked the graph to the
passages that mention AMD's own quick ratio, and returned those first —
rather than the passages whose *wording* was closest to the question. A
vector index cannot make that distinction, because both sets of passages
score nearly the same.

Every question, both systems' answers, and the passages each retrieved are in
docs/data.json and in the live app's per-question view, so this example can
be checked against the run rather than taken on trust.

## How long does `make eval` take, and which API keys does it need?

One key: OPENROUTER_API_KEY. It is read from the environment, never written
to disk and never printed. The adapter reports only the key's length, so a log
can be checked for leaks without leaking the key.

The retrieval arm needs no key at all: the encoder runs locally and the
metric needs no language model.

On this machine (2 cores, 8 GB):

- `make corpus` — about 10 minutes to download the 68 filings and cut the
  passages. Cached afterwards.
- `make graph` — about 25 minutes for the evaluation subset; about 4 hours for
  the full dev corpus.
- `make retrieval` — about 6 minutes. No key.
- `make answers` — about 8 minutes for 24 questions times 2 systems, which is
  48 LLM calls. Needs the key.
- `make eval` — about 15 minutes end to end, with the corpus and graph
  already built. Needs the key.

`make eval` runs the retrieval arm, the answer arm and the site generation in
that order. From a clean checkout, run `make corpus` and `make graph` first
and the total is about 35 minutes, with the graph build the long pole.

One caveat worth stating: make is not installed on every Windows machine, so
the repo also ships a cross-platform runner that does the same stages with no
extra tooling, prints how long each stage took, and exits non-zero on failure:

```
python run_eval.py            # everything
python run_eval.py retrieval  # retrieval only, needs no API key
```

On Linux and macOS, make eval is the command to use.

## Reproducibility

`make eval` in the repo reruns every number above.

```
git clone https://github.com/chimaken/proveit-financebench-selfgraph
cd proveit-financebench-selfgraph
pip install -r requirements.txt

export OPENROUTER_API_KEY=...      # only needed for the answer arm
make corpus                        # download the filings, cut the passages
make graph                         # build the SelfGraph knowledge graph
make eval                          # retrieval + answers + regenerate the site

# or, on Windows without make:
python run_eval.py
```

What makes it reproducible:

The splits are hash-checked. data/splits/MANIFEST.json records the sha256 of
dev.jsonl and test.jsonl, and every load verifies it. The test split refuses
to run without --final.

The corpus is hash-checked too. Each build writes a manifest with the passage
count and the sha256 of the passage file.

The graph is verified against the corpus. Every stored chunk is read back and
its text compared with the corpus passage it claims to be; a mismatch fails
the build rather than silently changing a score.

The evaluation subset is pinned in proveit/answer_eval.py, so the published
numbers are measured on a fixed set of filings and questions.

The retrieval metric has a ceiling test. A test asserts that an oracle
retriever scores above 0.85, which is what stopped an earlier definition of
the metric that capped every retriever at 0.15 and made the comparison
meaningless.

The numbers on the site come from the JSON. RESULTS.md and the live site are
generated by _research/write_results.py and _research/write_site.py; no figure
in this repository is typed by hand.

39 tests cover the scoring rules, the split integrity, the page attribution,
the passage mapping and the graph's edge count. Run them with `make test`.

Known nondeterminism: the graph build is deterministic (spaCy NER, no LLM),
but `make answers` calls a hosted model, so a provider-side model update
could shift a word or two. The decoding is greedy, and the per-call cost and
latency in results/dev_answers.json are what that particular run actually
cost.
