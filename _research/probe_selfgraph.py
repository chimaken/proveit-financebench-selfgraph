"""Probe SelfGraph 0.3.0 behaviour on real financial text.

Answers:
 1. Does insert.text(text, source_id=X) expose X on retrieved passages?
 2. What passage granularity / chunking does it use?
 3. Does retrieve() return passage records we can map back to our chunks?
 4. How fast is insertion at scale?
"""
import asyncio, json, time
from pathlib import Path
from selfgraph import KuzuStore, SelfGraph

WS = Path(r"C:\Users\NEW USER\.xkcode\workspace\c454e7a2-2ba3-447d-b4ea-8cf9f7503667")

async def main():
    chunks = []
    with open(WS / "data/corpus/dev_chunks.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 200:
                break
            chunks.append(json.loads(line))
    print("probe chunks:", len(chunks))

    db = WS / "data" / "probe_graph.kuzu"
    if db.exists():
        import shutil; shutil.rmtree(db)

    graph = SelfGraph(store=KuzuStore(str(db)), level="balanced")
    await graph.__aenter__()
    try:
        print("tiers:", graph.tiers)
        t0 = time.time()
        for c in chunks[:100]:
            await graph.insert.text(c["text"], source_id=c["chunk_id"])
        dt = time.time() - t0
        print(f"inserted 100 chunks in {dt:.2f}s -> {dt/100*1000:.0f} ms/chunk")
        print("projected 10781 chunks:", f"{dt/100*10781/60:.1f} min")

        # 2. search for passages
        hits = await graph.search("Corning working capital 2022", kinds=["passage"], k=5)
        print("\n--- search passages ---")
        for h in hits.hits[:5]:
            print(" kind=", h.kind, "id=", h.id, "score=", round(h.score, 4))
            print("   passage.source_id =", getattr(h.passage, "source_id", None) if h.passage else None)
            print("   text head:", (h.passage.text[:110] if h.passage else None))
        print("tiers after search:", hits.tiers)

        # 3. retrieve
        r = await graph.retrieve("Corning working capital 2022", k=5, depth=2, budget_tokens=1500, numbered=True)
        print("\n--- retrieve ---")
        print("reason:", r.reason, "| strategy:", r.strategy, "| tiers:", r.tiers)
        print("seeds:", [(s.id, round(s.score,3)) for s in r.seeds][:5])
        print("context_records kinds:", [(c.kind, c.id) for c in r.context_records][:10])
        print("context head:\n", (r.context or "")[:700])
        print("evidence head:", [(e.n, e.kind, e.id) for e in (r.evidence or [])][:10])

        # 4. entity count
        n = 0
        async for e in graph.entities.iterate(limit=1000):
            n += 1
        print("\nentity count (cap 1000):", n)
    finally:
        await graph.close()

asyncio.run(main())
