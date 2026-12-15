# FinanceBench retrieval bake-off

Split: dev
Questions: 24
Corpus passages: 1861

## Recall@k

| System | recall@1 | recall@3 | recall@5 | recall@10 | mean s |
|---|---|---|---|---|---|
| `vector_dense` | 0.141 [0.050, 0.248] | 0.304 [0.164, 0.457] | 0.420 [0.266, 0.577] | 0.553 [0.403, 0.701] | 1.27 |
| `graph_synonyms` | 0.209 [0.085, 0.349] | 0.317 [0.168, 0.481] | 0.435 [0.282, 0.591] | 0.618 [0.464, 0.771] | 19.09 |

## Hit@k

| System | hit@1 | hit@3 | hit@5 | hit@10 |
|---|---|---|---|---|
| `vector_dense` | 0.417 | 0.625 | 0.750 | 0.833 |
| `graph_synonyms` | 0.458 | 0.667 | 0.792 | 0.875 |

## Page accuracy@k

Share of the gold pages covered by the retrieved passages.

| System | page@1 | page@3 | page@5 | page@10 |
|---|---|---|---|---|
| `vector_dense` | 0.000 | 0.083 | 0.188 | 0.208 |
| `graph_synonyms` | 0.021 | 0.104 | 0.167 | 0.326 |

## Paired comparison against `vector_dense`

| Comparison | N | Better | Worse | Tied | Mean diff | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| `graph_synonyms_vs_vector_dense_recall@1` | 24 | 7 | 3 | 14 | +0.068 | [-0.049, +0.203] |
| `graph_synonyms_vs_vector_dense_recall@3` | 24 | 6 | 6 | 12 | +0.014 | [-0.138, +0.168] |
| `graph_synonyms_vs_vector_dense_recall@5` | 24 | 6 | 5 | 13 | +0.015 | [-0.102, +0.143] |
| `graph_synonyms_vs_vector_dense_recall@10` | 24 | 6 | 1 | 17 | +0.065 | [-0.025, +0.174] |

## recall@10 by question type

| System | domain-relevant | metrics-generated | novel-generated |
|---|---|---|---|
| `vector_dense` | 0.551 | 0.681 | 0.529 |
| `graph_synonyms` | 0.544 | 0.713 | 0.688 |
