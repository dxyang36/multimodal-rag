"""Tests for chunking, embedding, and retrieval."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_directory, split_text
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_DIM, KNOWLEDGE_BASE_DIR
from src.embedder import Embedder
from src.retriever import Retriever


def test_split_text():
    text = (
        "第一段内容，包含一些描述。第二段内容继续展开说明。"
        "第三段用于测试分块效果。第四段继续补充细节。"
    ) * 50
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1, f"Should produce multiple chunks, got {len(chunks)}"
    assert all(len(c) >= 50 for c in chunks), "All chunks should be >= 50 chars"
    print(f"  split: {len(chunks)} chunks (avg {sum(len(c) for c in chunks)//len(chunks)} chars)")


def test_chunk_directory():
    records = chunk_directory(KNOWLEDGE_BASE_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    assert len(records) > 0, "Should produce at least one chunk"
    for record in records:
        missing = {"id", "text", "source_file", "heading_path"} - record.keys()
        assert not missing, f"Missing keys {missing} in record {record['id']}"
    files = set(record["source_file"] for record in records)
    print(f"  chunk: {len(records)} chunks from {len(files)} files")


def test_embed_and_retrieve():
    records = chunk_directory(KNOWLEDGE_BASE_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    embedder = Embedder()
    texts = [record["text"] for record in records]
    embeddings = embedder.encode(texts[:10])
    assert embeddings.shape == (10, EMBEDDING_DIM), (
        f"Expected (10, {EMBEDDING_DIM}), got {embeddings.shape}"
    )

    retriever = Retriever(EMBEDDING_DIM)
    retriever.add(embeddings, records[:10])
    assert retriever.size == 10

    q_emb = embedder.encode_query("Transformer 的注意力机制是什么？")
    results = retriever.retrieve(q_emb, top_k=3)
    assert len(results) > 0, "Should return results"
    assert "score" in results[0], "Results should have scores"
    assert "text" in results[0], "Results should have text"
    print(f"  retrieve: top-3 scores = {[round(r['score'], 3) for r in results]}")


if __name__ == "__main__":
    print("Test: split_text")
    test_split_text()
    print("  PASS\n")

    print("Test: chunk_directory")
    test_chunk_directory()
    print("  PASS\n")

    print("Test: embed_and_retrieve")
    test_embed_and_retrieve()
    print("  PASS\n")

    print("All tests passed!")
