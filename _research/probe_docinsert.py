"""Can we insert per-document instead of per-passage, and still map passages?

SelfGraph re-chunks a source internally. If one document = one insert, the
graph holds the same text, but the passage ids we must map back to the corpus
change. Measure both the speed and whether the retrieved passages still carry
the page markers we need for gold-evidence matching.
"""
import asyncio, json, logging, re, shutil, time
from pathlib import Path
logging.getLogger("selfgraph").setLevel(logging.ERROR)
from selfgraph import KuzuStore, SelfGraph

WS = Path(r"C:\Users\NEW USER\.xkcode\workspace\c454e7a2-2ba3-447d-b4ea-8cf9f7503667")

async def main():
    passages = []
    with open(WS / "data/corpus/dev_passages.jsonl", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line))
    by_doc = {}
    for p in passages:
        by_doc.setdefault(p["doc_id"], []).append(p)
    docs = sorted(by_doc)[:4]

    # --- per-document insert ---
    db = WS / "data" / "docinsert.kuzu"
    if db.exists():
        shutil.rmtree(db) if db.is_dir() else db.unlink()
    g = SelfGraph(store=KuzuStore(str(db)), level="light")
    await g.__aenter__()
    try:
        t0 = time.time()
        total_pass = 0
        for doc in docs:
            text = "\n\n".join(p["text"] for p in by_doc[doc])
            await g.insert.text(text, source_id=doc)
            total_pass += len(by_doc[doc])
        dt = time.time() - t0
        print(f"per-document insert: {len(docs)} docs ({total_pass} passages) in {dt:.1f}s -> {dt/total_pass*1000:.1f} ms/passage")
        print(f"  projected 10821 passages: {dt/total_pass*10821/60:.1f} min")

        # what do retrieved passages look like?
        r = await g.retrieve("Corning working capital 2022", k=5, depth=2, budget_tokens=2000)
        print("  reason:", r.reason, "tiers:", r.tiers)
        for rec in r.context_records[:5]:
            if rec.kind == "passage":
                print("   passage id:", rec.id)
                print("     text:", rec.text[:150].replace("\n"," "))
                print("     has [Page N]:", bool(re.search(r"\[Page \d+\]", rec.text)))
        # chunk count for that source
        rows = await g.run_cypher('MATCH (n) WHERE n.label = "Chunk" RETURN count(n) AS c')
        print("  chunks stored:", rows.rows)
    finally:
        await g.close()

asyncio.run(main())
