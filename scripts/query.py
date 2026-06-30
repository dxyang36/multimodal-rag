#!/usr/bin/env python
"""CLI query tool: load saved index and answer a question."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.config import (
    EMBEDDING_MODEL_NAME, EMBEDDING_DIM, INDEX_DIR, TOP_K,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
)
from src.embedder import Embedder
from src.retriever import Retriever
from src.generator import Generator
from src.pipeline import RAGPipeline


def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/query.py "your question here"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])

    if not INDEX_DIR.exists():
        print(f"ERROR: Index not found at {INDEX_DIR}. Run build_index.py first.")
        sys.exit(1)

    api_key = os.getenv("DEEPSEEK_API_KEY", DEEPSEEK_API_KEY)
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY not set. Export it or add to .env file.")
        sys.exit(1)

    print("Loading model and index...")
    embedder = Embedder(EMBEDDING_MODEL_NAME)
    retriever = Retriever.load(INDEX_DIR, EMBEDDING_DIM)
    generator = Generator(api_key=api_key, base_url=DEEPSEEK_BASE_URL, model=DEEPSEEK_MODEL)
    pipeline = RAGPipeline(embedder, retriever, generator)

    print(f"\nQuestion: {query}")
    print(f"Index size: {retriever.size} vectors")
    print("-" * 60)

    result = pipeline.query(query, top_k=TOP_K)

    print(f"\nAnswer:\n{result['answer']}\n")
    print("-" * 60)
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s['file']} (score: {s['score']})")
    print(f"\nTiming: encode={result['encode_time_ms']}ms | "
          f"retrieve={result['retrieval_time_ms']}ms | "
          f"generate={result['generation_time_ms']}ms | "
          f"total={result['total_time_ms']}ms")

    chunk_str = json.dumps(result["retrieved_chunks"], ensure_ascii=False, indent=2)
    print(f"\nTop retrieved chunks:\n{chunk_str}")


if __name__ == "__main__":
    main()
