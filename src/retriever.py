"""FAISS retriever with id-to-metadata mapping.

Uses IndexFlatIP (inner product = cosine similarity for normalized vectors).
"""

import json
from pathlib import Path

import numpy as np
import faiss


class Retriever:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.metadata: list[dict] = []

    def add(self, embeddings: np.ndarray, metadata: list[dict]):
        """Add embeddings and their metadata to the index."""
        start_id = self.index.ntotal
        self.index.add(embeddings.astype(np.float32))
        for i, meta in enumerate(metadata):
            meta["faiss_id"] = start_id + i
        self.metadata.extend(metadata)

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """Search the index, return scored metadata records."""
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx].copy()
            meta["score"] = float(score)
            results.append(meta)
        return results

    def save(self, index_dir: Path):
        """Persist FAISS index and metadata to disk."""
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "index.faiss"))
        with open(index_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, index_dir: Path | str, dim: int) -> "Retriever":
        """Load FAISS index and metadata from disk."""
        index_dir = Path(index_dir)
        ret = cls(dim)
        ret.index = faiss.read_index(str(index_dir / "index.faiss"))
        with open(index_dir / "metadata.json", "r", encoding="utf-8") as f:
            ret.metadata = json.load(f)
        return ret

    def remove_by_source(self, source_file: str) -> int:
        """Remove all chunks from a given source file. Returns count removed."""
        before = len(self.metadata)
        self.metadata = [m for m in self.metadata if m.get("source_file") != source_file]
        removed = before - len(self.metadata)
        if removed > 0:
            self._rebuild_index()
        return removed

    def _rebuild_index(self):
        """Rebuild FAISS index from metadata (no embeddings stored, so re-embed needed externally).
        This is a best-effort clear: we reset the index and let the caller re-add."""
        self.index = faiss.IndexFlatIP(self.dim)

    @property
    def size(self) -> int:
        return self.index.ntotal
