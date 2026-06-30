"""Document chunker: split markdown files into overlapping text chunks."""

import re
from pathlib import Path


def split_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and sentence boundaries."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            para_break = text.rfind("\n\n", start, end)
            if para_break > start + chunk_size // 2:
                end = para_break
            else:
                sent_break = max(
                    text.rfind("。", start, end),
                    text.rfind("！", start, end),
                    text.rfind("？", start, end),
                    text.rfind(". ", start, end),
                    text.rfind("\n", start, end),
                )
                if sent_break > start + chunk_size // 2:
                    end = sent_break + 1

        chunk = text[start:end].strip()
        if len(chunk) >= 50:
            chunks.append(chunk)

        start = end - overlap if end < len(text) else len(text)

    return chunks


def extract_headings(markdown_text: str) -> list[str]:
    """Extract heading hierarchy from markdown text for metadata."""
    headings = []
    for line in markdown_text.split("\n"):
        match = re.match(r"^(#{1,4})\s+(.+)$", line)
        if match:
            headings.append(match.group(2).strip())
    return headings


def chunk_directory(kb_dir: Path, chunk_size: int = 400, overlap: int = 80) -> list[dict]:
    """Walk a directory of markdown files and return chunk records."""
    records = []
    chunk_id = 0
    md_files = sorted(kb_dir.glob("*.md"))

    if not md_files:
        raise FileNotFoundError(f"No .md files found in {kb_dir}")

    for md_file in md_files:
        content = md_file.read_text(encoding="utf-8")
        headings = extract_headings(content)
        heading_path = " > ".join(headings) if headings else md_file.stem
        chunks = split_text(content, chunk_size, overlap)

        for i, chunk in enumerate(chunks):
            records.append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "source_file": md_file.name,
                    "heading_path": heading_path,
                    "chunk_index": i,
                }
            )
            chunk_id += 1

    return records
