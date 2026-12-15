"""Does concurrent insert.speed up SelfGraph ingestion?"""
import asyncio, json, logging, shutil, time
from pathlib import Path
logging.getLogger("selfgraph").setLevel(logging.ERROR)
from selfgraph import KuzuStore, SelfGraph

WS = Path(r"C:\Users\NEW USER\.xkcode\workspace\c454e7a2-2ba3-447d-b4ea-8cf9f7503667")
SCHEMA = json.loads((WS / "_research/schema.json").read_text()) if (WS / "_research/schema.json").exists() else None

async def run(n, conc, level="balanced", use_schema=False):
    db = WS / "data" / f"conc_{n}_{conc}_{level}.kuzu"
    if db.exists():
        shutil.rmtree(db) if db.is_dir() else db.unlink()
    chunks = []
    with open(WS / "data/corpus/dev_passages.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n: break
            chunks.append(json.loads(line))
    g = SelfGraph(store=KuzuStore(str(db)), level=level)
    await g.__aenter__()
    try:
        sem = asyncio.Semaphore(conc)
        async def one(c):
            async with sem:
                await g.insert.text(c["text"], source_id=c["passage_id"])
        t0 = time.time()
        await asyncio.gather(*(one(c) for c in chunks))
        dt = time.time() - t0
        print(f"  level={level:9s} n={n:4d} conc={conc:2d}  {dt:6.2f}s  {dt/n*1000:6.1f} ms/chunk  proj 10821 -> {dt/n*10821/60:5.1f} min")
    finally:
        await g.close()

async def main():
    print("serial vs concurrent (balanced, spaCy NER):")
    await run(40, 1)
    await run(40, 4)
    await run(40, 8)
    await run(40, 16)
    print("light level:")
    await run(40, 1, "light")
    await run(40, 8, "light")

asyncio.run(main())
