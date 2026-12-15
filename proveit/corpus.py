"""Canonical corpus builder.

One passage set, used by BOTH retrieval systems, so the bake-off compares
retrieval strategies over identical text rather than different corpora.

Passage = a fixed-size overlapping word window over the full text of one
filing, with ``[Page N]`` markers kept inline so a retrieved passage can be
traced back to the filing pages it came from.

Outputs (under ``data/corpus/``):
  * ``<split>_passages.jsonl`` - one JSON object per passage
  * ``<split>_manifest.json``   - document list, chunk counts, sha256 of the
    passage file, and the exact chunking parameters

The passage file is hashed so the frozen-split check and the reported results
can be tied to a specific corpus build.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
DATA_DIR = WORKSPACE / "data"
PDF_DIR = DATA_DIR / "pdfs"
CORPUS_DIR = DATA_DIR / "corpus"
SPLIT_DIR = DATA_DIR / "splits"

GITHUB_PDF_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"

# Passage geometry. Fixed for the whole benchmark and recorded in the manifest.
#
# The passages are cut with SelfGraph's own chunker, not with a window of our
# own. That matters for fairness: SelfGraph re-chunks a source when it stores
# it, so a corpus cut on a different boundary would mean the graph answers a
# slightly different question than the vector baseline. Cutting with the same
# chunker makes the corpus passages and the stored passages the same text, so
# the only thing that differs between the two systems is the retrieval
# structure.
CHUNK_SIZE = 512   # tokens per passage, SelfGraph's default
CHUNK_OVERLAP = 64  # tokens shared with the previous passage


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc_id: str
    text: str
    page_start: int
    page_end: int


def download_pdf(doc_name: str, timeout: int = 120) -> Path | None:
    """Fetch one filing PDF. Returns the path, or None when unavailable."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / f"{doc_name}.pdf"
    if pdf_path.exists() and pdf_path.stat().st_size > 1000:
        return pdf_path
    url = f"{GITHUB_PDF_BASE}/{doc_name}.pdf"
    tmp = pdf_path.with_suffix(".pdf.part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as fh:
            fh.write(resp.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        tmp.unlink(missing_ok=True)
        return None
    if tmp.stat().st_size <= 1000:
        tmp.unlink(missing_ok=True)
        return None
    tmp.replace(pdf_path)
    return pdf_path


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] for every page that holds text.

    Uses pypdfium2 when available: it extracts the same text as pypdf (token
    overlap above 0.99 on the filings used here) about sixteen times faster,
    which is the difference between a two-minute and a two-hour corpus build.
    pypdf is the fallback.
    """
    try:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(str(pdf_path))
        pages: list[tuple[int, str]] = []
        for index in range(len(document)):
            text_page = document[index].get_textpage()
            text = text_page.get_text_range()
            if text.strip():
                pages.append((index + 1, text))
        document.close()
        return pages
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((index + 1, text))
    return pages


def clean_text(text: str) -> str:
    """Remove the characters SelfGraph refuses to store.

    PDF extraction leaves NUL bytes and lone surrogates in the text, and
    SelfGraph rejects a source that holds them
    (``text cannot contain NUL or unpaired surrogate characters``). Removing
    them here keeps the whole corpus insertable.
    """
    return "".join(
        ch
        for ch in text
        if ch != "\x00" and not (0xD800 <= ord(ch) <= 0xDFFF)
    )


def document_text(pages: list[tuple[int, str]]) -> str:
    """The full text of a filing, with page markers, exactly as it is stored."""
    pages = [(num, clean_text(text)) for num, text in pages if text and text.strip()]
    if not pages:
        return ""
    return "\n\n".join(f"[Page {num}] {text}" for num, text in pages)


def chunk_pages(pages: list[tuple[int, str]], doc_id: str) -> list[Passage]:
    """Split page text into passages using SelfGraph's own chunker.

    Using the same chunker SelfGraph uses to store a source means a corpus
    passage and the stored passage are the same text, character for character.

    The page range of a passage is worked out from where the passage sits in
    the document, not from the ``[Page N]`` markers that happen to fall inside
    it. A passage usually starts in the middle of a page and ends in the
    middle of the next, so most passages contain no marker at all, and reading
    the pages off the text would leave half the corpus attributed to page 1.
    """
    full_text = document_text(pages)
    if not full_text:
        return []

    from selfgraph.extraction.chunking import chunk_text

    # Character offset at which each page begins in the joined document.
    page_offsets: list[tuple[int, int]] = []  # (offset, page number)
    cursor = 0
    for number, text in pages:
        if not text or not text.strip():
            continue
        marker = f"[Page {number}] "
        index = full_text.find(marker, cursor)
        if index == -1:
            continue
        page_offsets.append((index, number))
        cursor = index + len(marker)

    def pages_for(start: int, end: int) -> tuple[int, int]:
        """The pages a character range overlaps.

        The first page is the last page that begins at or before the range
        ends; the last page is the first page that begins at or after the
        range starts.
        """
        if not page_offsets:
            return 1, 1
        first = page_offsets[0][1]
        for offset, number in page_offsets:
            if offset <= start:
                first = number
            else:
                break
        last = first
        for offset, number in page_offsets:
            if offset < end:
                last = number
        return min(first, last), max(first, last)

    passages: list[Passage] = []
    for chunk in chunk_text(full_text, max_tokens=CHUNK_SIZE, overlap_tokens=CHUNK_OVERLAP):
        page_start, page_end = pages_for(chunk.start_offset, chunk.end_offset)
        passages.append(
            Passage(
                passage_id=f"{doc_id}_p{chunk.index}",
                doc_id=doc_id,
                text=chunk.text,
                page_start=page_start,
                page_end=page_end,
            )
        )
    return passages


def load_split_rows(split: str) -> list[dict]:
    """Read a frozen split and verify it against its recorded hash."""
    manifest = json.loads((SPLIT_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    raw = (SPLIT_DIR / f"{split}.jsonl").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = manifest.get(f"{split}_sha256")
    if expected and digest != expected:
        raise ValueError(f"Frozen split hash mismatch for {split}")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def build_corpus(split: str, limit: int | None = None) -> dict:
    """Build the passage corpus for every filing referenced by the split.

    Documents already downloaded are reused. A filing that cannot be fetched is
    reported and skipped; the manifest records the count so a run can never
    silently hide a missing document.
    """
    rows = load_split_rows(split)
    if limit:
        rows = rows[:limit]
    doc_names = sorted({row["doc_name"] for row in rows})

    passages: list[Passage] = []
    documents: dict[str, str] = {}
    docs: list[dict] = []
    failed: list[str] = []

    for doc_name in doc_names:
        pdf_path = download_pdf(doc_name)
        if pdf_path is None:
            failed.append(doc_name)
            print(f"  MISSING  {doc_name}", flush=True)
            continue
        try:
            pages = extract_pages(pdf_path)
        except Exception as exc:  # noqa: BLE001 - one bad PDF must not kill the build
            failed.append(doc_name)
            print(f"  UNREADABLE {doc_name}: {exc}", flush=True)
            continue
        doc_passages = chunk_pages(pages, doc_name)
        if not doc_passages:
            failed.append(doc_name)
            print(f"  EMPTY {doc_name}", flush=True)
            continue
        passages.extend(doc_passages)
        documents[doc_name] = document_text(pages)
        docs.append(
            {
                "doc_id": doc_name,
                "pages": len(pages),
                "passages": len(doc_passages),
                "bytes": pdf_path.stat().st_size,
            }
        )
        print(f"  ok {doc_name}: {len(pages)} pages, {len(doc_passages)} passages", flush=True)

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    passage_path = CORPUS_DIR / f"{split}_passages.jsonl"
    with open(passage_path, "w", encoding="utf-8") as fh:
        for passage in passages:
            fh.write(json.dumps(asdict(passage), ensure_ascii=False) + "\n")

    # The exact text of each filing, so the graph inserts the same bytes the
    # corpus was cut from. Storing the passages and re-joining them later
    # would not reproduce the same chunk boundaries.
    doc_path = CORPUS_DIR / f"{split}_documents.jsonl"
    with open(doc_path, "w", encoding="utf-8") as fh:
        for doc_name, text in documents.items():
            fh.write(json.dumps({"doc_id": doc_name, "text": text}, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(passage_path.read_bytes()).hexdigest()
    manifest = {
        "split": split,
        "documents_referenced": len(doc_names),
        "documents_indexed": len(docs),
        "documents_failed": failed,
        "total_passages": len(passages),
        "chunk_size_tokens": CHUNK_SIZE,
        "chunk_overlap_tokens": CHUNK_OVERLAP,
        "passages_sha256": digest,
        "documents_sha256": hashlib.sha256(doc_path.read_bytes()).hexdigest(),
        "documents": docs,
    }
    manifest_path = CORPUS_DIR / f"{split}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"\nCorpus: {len(docs)}/{len(doc_names)} documents, "
        f"{len(passages)} passages, {len(failed)} failed",
        flush=True,
    )
    print(f"Manifest: {manifest_path}", flush=True)
    print(f"Passages: {passage_path}", flush=True)
    print(f"Documents: {doc_path}", flush=True)
    return manifest


def load_documents(split: str) -> dict[str, str]:
    """Read the stored filing text, keyed by document id."""
    path = CORPUS_DIR / f"{split}_documents.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No document text for {split}. Run: python -m proveit.corpus build --split {split}"
        )
    documents = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            data = json.loads(line)
            documents[data["doc_id"]] = data["text"]
    return documents


def load_passages(split: str) -> list[Passage]:
    """Read a built passage corpus."""
    path = CORPUS_DIR / f"{split}_passages.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No passage corpus for {split}. Run: python -m proveit.corpus build --split {split}"
        )
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            data = json.loads(line)
            rows.append(
                Passage(
                    passage_id=data["passage_id"],
                    doc_id=data["doc_id"],
                    text=data["text"],
                    page_start=data["page_start"],
                    page_end=data["page_end"],
                )
            )
    return rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build the canonical passage corpus")
    sub = parser.add_subparsers(dest="command")

    build = sub.add_parser("build", help="Download filings and cut passages")
    build.add_argument("--split", choices=["dev", "test"], default="dev")
    build.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    if args.command == "build":
        build_corpus(args.split, args.limit)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
