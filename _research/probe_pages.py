"""Validate that evidence_page_num aligns with PDF pages, and that a whole-document
insert is fast enough (one insert per document instead of per chunk)."""
import asyncio, json, re, shutil, time
from pathlib import Path
from selfgraph import KuzuStore, SelfGraph

WS = Path(r"C:\Users\NEW USER\.xkcode\workspace\c454e7a2-2ba3-447d-b4ea-8cf9f7503667")

def norm(s): return re.sub(r"\W+", " ", s.lower()).strip()

async def main():
    rows = [json.loads(l) for l in open(WS / "data/splits/dev.jsonl", encoding="utf-8")]
    # --- 1. page alignment: does evidence_page_num hold the evidence text? ---
    from pypdf import PdfReader
    checked = hit = miss = 0
    bad = []
    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc_name"], []).append(r)
    for doc, rs in list(by_doc.items())[:12]:
        pdf = WS / "data/pdfs" / f"{doc}.pdf"
        if not pdf.exists(): continue
        reader = PdfReader(str(pdf))
        pages = [p.extract_text() or "" for p in reader.pages]
        npages = len(pages)
        for r in rs:
            for ev in r["evidence"]:
                pnum = ev.get("evidence_page_num")
                et = ev.get("evidence_text", "")
                checked += 1
                if pnum is None:
                    # find which page holds it
                    found = None
                    for i, pt in enumerate(pages):
                        if norm(et) and norm(et) in norm(pt):
                            found = i; break
                    if found is None: miss += 1
                    else: hit += 1
                    continue
                idx = pnum if isinstance(pnum, int) else int(str(pnum))
                cands = [idx - 1, idx, idx + 1]
                ok = any(0 <= c < npages and norm(et) and norm(et) in norm(pages[c]) for c in cands)
                if ok: hit += 1
                else:
                    miss += 1
                    bad.append((r["financebench_id"], doc, pnum, npages, et[:60].replace("\n", " ")))
    print(f"page alignment: checked={checked} hit={hit} miss={miss} ({hit/max(1,checked):.1%})")
    for b in bad[:6]: print("   MISS", b)

    # --- 2. whole-document insert speed ---
    doc = "CORNING_2022_10K"
    pdf = WS / "data/pdfs" / f"{doc}.pdf"
    reader = PdfReader(str(pdf))
    text = "\n\n".join(f"[Page {i+1}] {p.extract_text() or ''}" for i, p in enumerate(reader.pages))
    print(f"\n{doc}: {len(reader.pages)} pages, {len(text)} chars")
    db = WS / "data" / "probe_doc.kuzu"
    if db.exists(): shutil.rmtree(db)
    g = SelfGraph(store=KuzuStore(str(db)), level="balanced")
    await g.__aenter__()
    try:
        t0 = time.time()
        res = await g.insert.text(text, source_id=doc)
        dt = time.time() - t0
        print(f"whole-doc insert: {dt:.2f}s  (per-chunk equivalent would be ~{len(text.split())/512*0.5:.0f}s+)")
        print("insert result:", {k: v for k, v in res.__dict__.items() if not k.startswith('_')} if hasattr(res, '__dict__') else res)
        # how many passages stored?
        hits = await g.search("Corning", kinds=["passage"], k=3)
        for h in hits.hits[:3]:
            print("  passage:", h.id, "| source_id:", h.passage.source_id, "| text len", len(h.passage.text))
    finally:
        await g.close()

asyncio.run(main())
