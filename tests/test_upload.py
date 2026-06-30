"""API tests for upload and file-list endpoints."""

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.app as app_module


class FakeEmbedder:
    def encode(self, texts, show_progress=False):
        rows = []
        for text in texts:
            base = float(len(text) or 1)
            rows.append([base, base / 10, 1.0, 0.5])
        return np.array(rows, dtype=np.float32)

    def encode_query(self, query):
        return self.encode([query], show_progress=False)[0]


class FakeGenerator:
    def generate(self, query, chunks):
        return {
            "answer": f"mock answer for {query}",
            "sources": [
                {
                    "file": chunk["source_file"],
                    "heading": chunk.get("heading_path", ""),
                    "score": round(chunk.get("score", 0.0), 4),
                }
                for chunk in chunks
            ],
            "generation_time_ms": 1.0,
        }


def build_test_pipeline():
    retriever = app_module.Retriever(dim=4)
    retriever.metadata = [
        {
            "id": 0,
            "text": "FastAPI is a modern Python web framework.",
            "source_file": "seed.md",
            "heading_path": "seed",
            "chunk_index": 0,
        }
    ]
    embedder = FakeEmbedder()
    app_module._rebuild_text_retriever(retriever, embedder)
    return app_module.RAGPipeline(embedder, retriever, FakeGenerator())


def test_list_files_and_health(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "KNOWLEDGE_BASE_DIR", tmp_path)
    monkeypatch.setattr(app_module, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(app_module, "_pipeline", build_test_pipeline())

    client = TestClient(app_module.app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["doc_count"] == 1

    files = client.get("/api/files")
    assert files.status_code == 200
    data = files.json()
    assert data["doc_count"] == 1
    assert data["chunk_count"] == 1
    assert data["files"][0]["filename"] == "seed.md"


def test_upload_replaces_file_and_updates_stats(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "KNOWLEDGE_BASE_DIR", tmp_path)
    monkeypatch.setattr(app_module, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(app_module, "_pipeline", build_test_pipeline())

    client = TestClient(app_module.app)
    upload_text = (
        "Document heading\n\n"
        "This upload is intentionally long enough to create at least one chunk. "
        "We repeat the sentence to stay above the minimum chunk length. "
        "This upload is intentionally long enough to create at least one chunk."
    )

    response = client.post(
        "/api/upload",
        files={"file": ("notes.txt", upload_text.encode("utf-8"), "text/plain")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "uploaded_notes.txt"
    assert body["chunks_added"] >= 1
    assert body["doc_count"] == 2

    files = client.get("/api/files")
    listed = files.json()["files"]
    assert any(item["filename"] == "uploaded_notes.txt" for item in listed)


def test_upload_rejects_unsupported_extension(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "KNOWLEDGE_BASE_DIR", tmp_path)
    monkeypatch.setattr(app_module, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(app_module, "_pipeline", build_test_pipeline())

    client = TestClient(app_module.app)
    response = client.post(
        "/api/upload",
        files={"file": ("bad.csv", b"name,value\nx,1", "text/csv")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
