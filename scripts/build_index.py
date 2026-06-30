#!/usr/bin/env python
"""One-click index builder: KB .md files → chunks → embeddings → FAISS index."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    KNOWLEDGE_BASE_DIR, INDEX_DIR,
    CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME, EMBEDDING_DIM,
)
from src.chunker import chunk_directory
from src.embedder import Embedder
from src.retriever import Retriever


def main():
    print(f"[1/4] Loading knowledge base from: {KNOWLEDGE_BASE_DIR}")
    if not KNOWLEDGE_BASE_DIR.exists():
        print(f"ERROR: knowledge_base directory not found: {KNOWLEDGE_BASE_DIR}")
        sys.exit(1)

    records = chunk_directory(KNOWLEDGE_BASE_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    files = sorted(set(r["source_file"] for r in records))
    print(f"      {len(records)} chunks from {len(files)} files")

    print(f"[2/4] Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedder = Embedder(EMBEDDING_MODEL_NAME)
    texts = [r["text"] for r in records]
    embeddings = embedder.encode(texts)
    print(f"      Embeddings shape: {embeddings.shape}")

    print("[3/4] Building FAISS index...")
    retriever = Retriever(EMBEDDING_DIM)
    retriever.add(embeddings, records)

    print(f"[4/4] Saving index to: {INDEX_DIR}")
    retriever.save(INDEX_DIR)
    print(f"      Total vectors: {retriever.size}")
    print("\nBuild complete. Run: python scripts/query.py \"your question\"")


if __name__ == "__main__":
    main()
