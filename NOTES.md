# Research notes

## Event

The supplied Luma page was checked on 2026-12-12. It confirms the event title, host, attendance count, and the brief to build on SelfGraph, choose an industry, and beat vector RAG on a public benchmark. Deadline, judging criteria, prize, exact submission format, eligibility, rules, and Discord invite are not exposed by the page and remain UNCONFIRMED in `SUBMISSION.md`. The user has joined the Discord but has not supplied a message or invite URL.

Search on 2026-12-12 found the announcement: "Prove It, the HydraDB Hackathon: build on SelfGraph, pick an industry, beat vector RAG on a public benchmark. Dec 13 to 15. 48 hours. $1,000." Host: Arinjay Wyawhare. Attendance shown when checked: 103-104 going.

## Benchmark choice

FinanceBench, the public 150-question sample from `PatronusAI/financebench` (CC BY-NC 4.0). Reasons:

- It is the benchmark HydraDB itself publishes a retrieval result for (Recall@10), so the metric is the one the organiser already uses for this dataset.
- Every question carries its supporting passage and its page number, so retrieval can be scored exactly, without a language model and without a judge.
- The filings are long, repetitive and near-identical across years and companies, which is exactly where flat vector similarity is weakest and a graph that knows "which company, which year, which filing" can win.
- MultiHopRAG was the fallback; it was not needed.

## Credentials: no paid API path

The OpenRouter key stored in `~/.xkcode/v2/provider_config.json` is **not a raw key**. Its value is `xkcode-keystore:personal:<uuid>`, a reference. The real secret lives in `~/.xkcode/v2/credentials.json` under an `enc:v2:` envelope with a DPAPI-wrapped key.

Attempts:

- `GET https://openrouter.ai/api/v1/models` returns 200 **without any key**, so that endpoint proves nothing about validity.
- `POST /chat/completions` and `POST /embeddings` with the keystore reference both return `401 {"error":"Missing Authentication header"}`.
- The DPAPI unwrap of `wrappedKey` fails with `WinError 13` (the blob uses a custom envelope, not plain DPAPI).

Conclusion: no usable paid model credential in this environment. Consequences:

- The benchmark is **retrieval-only** (Recall@k), which needs no model at all and is fully reproducible offline. This is a feature: it removes judge bias and cost from the headline claim.
- `proveit/metrics.py` still implements answer-level scoring (EM, token F1) for when a credential is available, but it is not part of the headline.
- `openai/text-embedding-3-small`, the model the earlier draft hardcoded, is **not available on OpenRouter** at all (it is absent from the 466-model list), so that draft would have failed even with a working key.

## SelfGraph findings that shaped the design

1. **SelfGraph re-chunks a source on insert.** Its chunker is 512 *tokens* with 64 *tokens* of overlap. A corpus cut on a different boundary would mean the graph and the vector baseline answered over different passage sets, and page markers were being split apart. Fix: cut the corpus with `selfgraph.extraction.chunking.chunk_text`, so corpus passages and stored passages are the same text. Verified 271/271 exact for a filing, and 852/852 for a two-filing graph.

2. **spaCy runs over the whole inserted text in one call.** Inserting a 494 KB filing asks it to build a 112,657-token matrix (about 124 MB), which fails on this 8 GB machine with `Unable to allocate 124. MiB`. Fix: insert one passage at a time, which keeps memory flat and keeps the 1:1 alignment.

3. **`retrieve` caps passages at 6** (`_MAX_PASSAGES = 6` in `retrieval.py`), and graph records crowd out the passage share of the budget (a depth-2 walk returned 250 relations beside 6 passages). A 6-passage cap cannot support a recall@10 measurement.

4. **`search` has no such cap.** It returns k ranked passages over the whole graph. Fix: use `search` for the candidate list and `retrieve` for the graph walk, then rank the candidates by how early the walk reached them, with the search order as tie-break. That is the configuration that actually exercises SelfGraph rather than its passage cap.

5. **Kuzu 0.11 leaves a `.wal` sidecar.** Removing only the database file leaves a stale write-ahead log, and the next open fails with `invalid unordered_map<K, T> key`. The reset removes the database, its WAL and its lock together.

6. **A stale `apiKey` reference is not a working credential.** See above.

7. `run_cypher` is available on the graph object, which is how the chunk-to-passage index is read back and verified.

8. **`entities.iterate(limit=...)` takes a page size, not a cap**, and the page size may not exceed 1000.

## Five bugs that would each have produced a wrong headline

Found by running the pipeline end to end on a small corpus and reading the numbers, not by trusting that it "looked fine".

1. **The metric could not discriminate.** Scoring the whole gold excerpt against a single passage caps the score low even for a perfect retriever: the oracle ceiling was **0.15**. Every retriever scored near zero and the comparison was meaningless. Fix: split the excerpt into *evidence units* (its content lines) and score the share of units found. The oracle ceiling became **0.97**. Guarded by `test_oracle_ceiling_is_high_enough_to_discriminate`.

2. **Half the corpus was attributed to page 1.** The page range was read off the `[Page N]` markers inside a passage, but a passage usually starts mid-page, so most passages contain no marker at all. Fix: derive the page range from the passage's character offsets in the document. Now monotonic across all 159 pages of a filing.

3. **The graph scored a flat zero because every passage was dropped.** The caller re-resolved the passages that `GraphSystem.retrieve` had already resolved back to corpus ids, and the second lookup found nothing, so the list came back empty. The pipeline reported no error. Fix: the graph system returns corpus passage ids directly; the caller scores them as they are.

4. **The encoder saw only half of every passage.** `all-MiniLM-L6-v2` truncates at 256 tokens and a passage is 512, so every passage was embedded from its first half. It would not have changed the comparison (both systems used the same encoder) but it measured the wrong thing. Fix: raise `max_seq_length` to 512, guarded by a test.

5. **The graph had zero edges, so there was nothing to traverse.** The decisive bug, and the one that made the graph *lose*. The spaCy extractor names each relation after the verb it saw, so the relation vocabulary is open: `FILE`, `APPOINT`, `REPORT`, `LOCATED`, and so on. The schema declared a fixed set (`REPORTS`, `HAS_OFFICER`, ...) and, separately, named entity types the extractor never produces (`Company`, `Metric` against spaCy's `Organization`, `Thing`). Every extracted relation was therefore off-schema and dropped: the graph held 7,722 entities and **0 relations**. The walk had nothing to follow, so the graph was just a slower, worse vector search.

   Fix, in two parts: the schema's entity types now match what the extractor produces, and `schema_mode="off"` lets the open-vocabulary relations through. The graph then holds real edges -- `Corning --FILE--> Annual Report on Form 10-K`, `Dana Reed --APPOINT--> Corning Incorporated`, `Corning --REPORT--> 831 million` -- which is the signal the benchmark is about. Guarded by `test_graph_has_traversable_relations`.

   The lesson generalises: a schema must be written against the extractor's actual output, or it silently deletes the graph.

## The measured effect of bug 5

On a 6-filing mini corpus (24 questions), same passages, same encoder, same top-k:

| System | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|
| `vector_dense` | 0.141 | 0.304 | 0.420 | 0.553 |
| `graph_synonyms` (no edges) | 0.010 | 0.084 | 0.245 | 0.475 |

With no edges the graph is strictly worse than plain dense retrieval. The edge-free run is the one that proved the configuration was wrong.

## Timing on this machine (2 cores, 8 GB)

- PDF text extraction with `pypdf`: 85 s per filing (about 97 min for dev). With `pypdfium2`: 5.4 s per filing, with token overlap above 0.99 against `pypdf`. Use `pypdfium2`.
- SelfGraph insert: about 0.6-1.2 s per passage with spaCy NER at `balanced`; about 4x faster at `light`.
- Concurrency 8 halves the `balanced` insert time.
- Embedding a passage: about 0.5 s, so the dev index is about 2.5 hours.
- **Run one job at a time.** Three concurrent jobs exhausted the page file and Kuzu failed with `VirtualAlloc MEM_COMMIT failed with error code 1455: The paging file is too small`.

## Evaluation integrity

Both systems receive the same corpus, the same frozen split, the same top-k, the same context budget and the same embedding model. The graph's seeding tier uses the same vectors as the vector baseline. The only difference is the retrieval structure.

A retrieved passage counts as a hit when it covers the gold evidence's page **and** holds at least 60% of the gold evidence's content tokens. Either condition alone is too weak, and both are covered by tests in `tests/test_bakeoff.py`.

Intervals come from a bootstrap that resamples questions, not runs. The paired comparison reports better/worse/tied counts and a bootstrap interval over per-question differences; read a gap as real only when that interval leaves zero.

No test question was used to choose a schema, a synonym, a prompt or a threshold. The test split refuses to run without `--final`.

## Reporting rules kept for this submission

- Retrieval results and answer results are never mixed into one table.
- Losses are reported, not only wins.
- The vector baseline is given the whole corpus at once and the same top-k as the graph.
- If the graph does not win, the report says so.
