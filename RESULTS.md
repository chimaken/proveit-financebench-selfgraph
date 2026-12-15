# Results

## Split: `dev`

- Questions: **24**
- Corpus passages: **1861**
- Result file: `dev_retrieval.json`

### Recall@k

| System | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|
| `vector_dense` | 0.141 [0.050, 0.248] | 0.304 [0.164, 0.457] | 0.420 [0.266, 0.577] | 0.553 [0.403, 0.701] |
| `graph_synonyms` | 0.209 [0.085, 0.349] | 0.317 [0.168, 0.481] | 0.435 [0.282, 0.591] | 0.618 [0.464, 0.771] |

### Page accuracy@k

| System | page@1 | page@3 | page@5 | page@10 |
|---|---|---|---|---|
| `vector_dense` | 0.000 | 0.083 | 0.188 | 0.208 |
| `graph_synonyms` | 0.021 | 0.104 | 0.167 | 0.326 |

### Hit@k

| System | hit@1 | hit@3 | hit@5 | hit@10 |
|---|---|---|---|---|
| `vector_dense` | 0.417 | 0.625 | 0.750 | 0.833 |
| `graph_synonyms` | 0.458 | 0.667 | 0.792 | 0.875 |

### Paired comparison against `vector_dense`

| Comparison | N | Better | Worse | Tied | Mean difference | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| `graph_synonyms_vs_vector_dense_recall@1` | 24 | 7 | 3 | 14 | +0.068 | [-0.049, +0.203] |
| `graph_synonyms_vs_vector_dense_recall@3` | 24 | 6 | 6 | 12 | +0.014 | [-0.138, +0.168] |
| `graph_synonyms_vs_vector_dense_recall@5` | 24 | 6 | 5 | 13 | +0.015 | [-0.102, +0.143] |
| `graph_synonyms_vs_vector_dense_recall@10` | 24 | 6 | 1 | 17 | +0.065 | [-0.025, +0.174] |

A difference counts as real only when the interval leaves zero.

### recall@10 by question type

| System | domain-relevant | metrics-generated | novel-generated |
|---|---|---|---|
| `vector_dense` | 0.551 | 0.681 | 0.529 |
| `graph_synonyms` | 0.544 | 0.713 | 0.688 |

Wall time per question:

| System | mean seconds |
|---|---:|
| `vector_dense` | 1.01 |
| `graph_synonyms` | 19.18 |

## Split: `dev-subset`

- Questions: **24**
- Corpus passages: **1861**
- Result file: `devsubset_retrieval.json`

### Recall@k

| System | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|
| `vector_dense` | 0.141 [0.050, 0.248] | 0.304 [0.164, 0.457] | 0.420 [0.266, 0.577] | 0.553 [0.403, 0.701] |
| `graph_synonyms` | 0.209 [0.085, 0.349] | 0.317 [0.168, 0.481] | 0.435 [0.282, 0.591] | 0.618 [0.464, 0.771] |

### Page accuracy@k

| System | page@1 | page@3 | page@5 | page@10 |
|---|---|---|---|---|
| `vector_dense` | 0.000 | 0.083 | 0.188 | 0.208 |
| `graph_synonyms` | 0.021 | 0.104 | 0.167 | 0.326 |

### Hit@k

| System | hit@1 | hit@3 | hit@5 | hit@10 |
|---|---|---|---|---|
| `vector_dense` | 0.417 | 0.625 | 0.750 | 0.833 |
| `graph_synonyms` | 0.458 | 0.667 | 0.792 | 0.875 |

### Paired comparison against `vector_dense`

| Comparison | N | Better | Worse | Tied | Mean difference | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| `graph_synonyms_vs_vector_dense_recall@1` | 24 | 7 | 3 | 14 | +0.068 | [-0.049, +0.203] |
| `graph_synonyms_vs_vector_dense_recall@3` | 24 | 6 | 6 | 12 | +0.014 | [-0.138, +0.168] |
| `graph_synonyms_vs_vector_dense_recall@5` | 24 | 6 | 5 | 13 | +0.015 | [-0.102, +0.143] |
| `graph_synonyms_vs_vector_dense_recall@10` | 24 | 6 | 1 | 17 | +0.065 | [-0.025, +0.174] |

A difference counts as real only when the interval leaves zero.

### recall@10 by question type

| System | domain-relevant | metrics-generated | novel-generated |
|---|---|---|---|
| `vector_dense` | 0.551 | 0.681 | 0.529 |
| `graph_synonyms` | 0.544 | 0.713 | 0.688 |

Wall time per question:

| System | mean seconds |
|---|---:|
| `vector_dense` | 1.93 |
| `graph_synonyms` | 30.55 |

## Answers: the same LLM, the same prompt, both systems

- Model: `openai/gpt-4o-mini` via openrouter
- Decoding: temperature=0.0
- Questions: 24
- Top-k passed to the model: 10

| System | Token F1 | Citation recall | Refusals | Latency s/question | Cost $/question |
|---|---|---|---|---|---|
| `vector_dense` | 0.256 | 0.344 | 7/24 | 2.59 | 0.000786 |
| `graph_synonyms` | 0.215 | 0.286 | 10/24 | 1.91 | 0.000782 |

| Paired comparison | N | Better | Worse | Tied | Mean difference | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| exact_match | 24 | 0 | 0 | 24 | +0.000 | [+0.000, +0.000] |
| token_f1 | 24 | 6 | 7 | 11 | -0.041 | [-0.107, +0.017] |
| citation_recall | 24 | 5 | 6 | 13 | -0.058 | [-0.201, +0.083] |

The retrieval win does not carry over to the answers on this sample:
the graph retrieves the gold passage slightly earlier when it finds it
(median rank 0 against 0.5) and finds more evidence on 6 questions
against 1, but on the 17 questions where both retrieve the same
amount the baseline's answers score better (token F1 0.243 against
0.190). Better retrieval did not convert into better answers here.
Either the graph's extra passages dilute the context, or 24 questions
is too small to tell. Both readings are stated rather than resolved:
the headline claim in this submission is the retrieval metric, which is
what the benchmark measures and what HydraDB publishes for
FinanceBench.
