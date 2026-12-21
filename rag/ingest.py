"""Step 1: read the Medicare PDFs and split them into small, overlapping chunks.

Each chunk remembers which document and which PDF page it came from,
so every answer can cite its source.

Run:  python -m rag.ingest
"""
import json
import re
from dataclasses import asdict, dataclass

import pymupdf

from rag import config

SKIP_CONTENTS_PAGES = True


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    page: int  # 1-based PDF page number
    text: str


def clean_text(text: str) -> str:
    """Join words split across lines and collapse whitespace."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "medi-\ncare" -> "medicare"
    text = text.replace("\u00a0", " ").replace("\uf0b7", " ")  # non-breaking space, PDF bullet
    return re.sub(r"\s+", " ", text).strip()


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words that overlap by `overlap` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return pieces


def is_table_of_contents(text: str) -> bool:
    """Contents pages list every topic, so they match almost any question and push real answers down."""
    dot_leaders = len(re.findall(r"\.{5,}", text))
    section_numbers = len(re.findall(r"\b\d+(?:\.\d+)+ - ", text))  # "30.1.1 - Membership"
    return dot_leaders >= 5 or section_numbers >= 8


def chunk_pdf(path, source: dict, size: int, overlap: int) -> list[Chunk]:
    chunks = []
    with pymupdf.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())
            if len(text.split()) < 15:  # skip blank or near-empty pages
                continue
            if SKIP_CONTENTS_PAGES and is_table_of_contents(text):
                continue
            for i, piece in enumerate(split_words(text, size, overlap)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{source['id']}-p{page_number}-c{i}",
                        doc_id=source["id"],
                        title=source["title"],
                        url=source["url"],
                        page=page_number,
                        text=piece,
                    )
                )
    return chunks


def load_sources() -> list[dict]:
    return json.loads(config.SOURCES_FILE.read_text())


def build_chunks(size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    all_chunks = []
    for source in load_sources():
        path = config.RAW_DIR / f"{source['id']}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/download_docs.py")
        all_chunks.extend(chunk_pdf(path, source, size, overlap))
    return all_chunks


def save_chunks(chunks: list[Chunk], path=config.CHUNKS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path=config.CHUNKS_FILE) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


if __name__ == "__main__":
    chunks = build_chunks()
    save_chunks(chunks)
    docs = len({c.doc_id for c in chunks})
    pages = len({(c.doc_id, c.page) for c in chunks})
    print(f"Saved {len(chunks)} chunks from {pages} pages in {docs} documents to {config.CHUNKS_FILE}")
