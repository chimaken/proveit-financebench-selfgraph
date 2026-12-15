"""Write the live results site from the result files.

Every number on the site comes from the JSON the evaluator wrote, so the site
and the repository can never disagree.
"""

from __future__ import annotations

import json
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RESULTS = WS / "results"
SITE = WS / "docs"


def main() -> None:
    retrieval_path = RESULTS / "dev_retrieval.json"
    answers_path = RESULTS / "dev_answers.json"

    if not retrieval_path.exists():
        print("No results/dev_retrieval.json; run `make retrieval` first.")
        return

    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    answers = (
        json.loads(answers_path.read_text(encoding="utf-8"))
        if answers_path.exists()
        else None
    )

    systems = retrieval["systems"]
    rows = retrieval["results"]["graph_synonyms"]["per_question"]
    vector_rows = {r["question_id"]: r for r in retrieval["results"]["vector_dense"]["per_question"]}

    questions = []
    for row in rows:
        vector = vector_rows[row["question_id"]]
        entry = {
            "id": row["question_id"],
            "q": row["question"],
            "company": row["company"],
            "doc": row["doc_name"],
            "type": row["question_type"],
            "graph": {
                "r10": round(row["scores"]["recall@10"], 4),
                "h10": round(row["scores"]["hit@10"], 4),
                "p10": round(row["scores"]["page@10"], 4),
                "r1": round(row["scores"]["recall@1"], 4),
                "p": [
                    f"{x['passage_id']} ({x['page_start']}-{x['page_end']})"
                    for x in row["retrieved"][:5]
                ],
            },
            "vector": {
                "r10": round(vector["scores"]["recall@10"], 4),
                "h10": round(vector["scores"]["hit@10"], 4),
                "p10": round(vector["scores"]["page@10"], 4),
                "r1": round(vector["scores"]["recall@1"], 4),
                "p": [
                    f"{x['passage_id']} ({x['page_start']}-{x['page_end']})"
                    for x in vector["retrieved"][:5]
                ],
            },
        }
        if answers:
            answer_rows = {
                r["question_id"]: r for r in answers["results"].get("graph_synonyms", [])
            }
            answer_vector = {
                r["question_id"]: r for r in answers["results"].get("vector_dense", [])
            }
            g_ans = answer_rows.get(row["question_id"])
            v_ans = answer_vector.get(row["question_id"])
            if g_ans:
                entry["graph"].update(
                    {
                        "answer": g_ans["answer"],
                        "em": g_ans["exact_match"],
                        "f1": g_ans["token_f1"],
                        "cost": g_ans.get("cost_usd", 0.0),
                    }
                )
            if v_ans:
                entry["vector"].update(
                    {
                        "answer": v_ans["answer"],
                        "em": v_ans["exact_match"],
                        "f1": v_ans["token_f1"],
                        "cost": v_ans.get("cost_usd", 0.0),
                    }
                )
        questions.append(entry)

    payload = {
        "split": retrieval.get("split"),
        "n_questions": retrieval.get("n_questions"),
        "n_passages": retrieval.get("n_passages"),
        "documents": retrieval.get("documents"),
        "systems": {
            name: {
                "per_k": value["per_k"],
                "by_type": value.get("recall@10_by_question_type", {}),
            }
            for name, value in systems.items()
        },
        "paired": retrieval.get("paired", {}),
        "questions": questions,
    }

    if answers:
        payload["answers"] = {
            "model": answers.get("model"),
            "top_k": answers.get("top_k", 10),
            "systems": answers.get("systems"),
            "paired": answers.get("paired"),
        }

    SITE.mkdir(parents=True, exist_ok=True)
    out = SITE / "data.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print(f"questions: {len(questions)} | answers: {'yes' if answers else 'no'}")


if __name__ == "__main__":
    main()
