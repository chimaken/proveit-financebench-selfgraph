"""Measure SelfGraph insert scaling + which knob dominates cost."""
import asyncio, json, shutil, time
from pathlib import Path
from selfgraph import KuzuStore, SelfGraph

WS = Path(r"C:\Users\NEW USER\.xkcode\workspace\c454e7a2-2ba3-447d-b4ea-8cf9f7503667")

async def timed(label, n, **kw):
    db = WS / "data" / f"speed_{label}.kuzu"
    if db.exists():
        shutil.rmtree(db)
    g = SelfGraph(store=KuzuStore(str(db)), **kw)
    await g.__aenter__()
    try:
        chunks = []
        with open(WS / "data/corpus/dev_chunks.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= n: break
                chunks.append(json.loads(line))
        t0 = time.time()
        for c in chunks:
            await g.insert.text(c["text"], source_id=c["chunk_id"])
        dt = time.time() - t0
        print(f"{label:22s} {n:4d} chunks {dt:7.2f}s  {dt/n*1000:7.1f} ms/chunk   proj 10781 -> {dt/n*10781/60:6.1f} min")
    finally:
        await g.close()

async def main():
    # warm-up (JIT / schema init)
    await timed("warmup", 5, level="balanced")
    await timed("balanced-30", 30, level="balanced")
    await timed("light-30", 30, level="light")
    await timed("balanced-30b", 30, level="balanced")

asyncio.run(main())
