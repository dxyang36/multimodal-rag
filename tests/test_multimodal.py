"""Tests for multimodal OCR-enhanced endpoints."""

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.app as app_module


class FakeTextEmbedder:
    def encode(self, texts, show_progress=False):
        rows = []
        for text in texts:
            base = float(len(text) or 1)
            rows.append([base, base / 10, 1.0, 0.5])
        return np.array(rows, dtype=np.float32)

    def encode_query(self, query):
        return self.encode([query], show_progress=False)[0]


class FakeClipEmbedder:
    dim = 4

    def encode_images(self, image_paths, batch_size=8):
        rows = []
        for index, path in enumerate(image_paths):
            base = float(len(Path(path).name) + index + 1)
            rows.append([base, 1.0, base / 10, 0.5])
        return np.array(rows, dtype=np.float32)

    def encode_text(self, queries, batch_size=16):
        rows = []
        for query in queries:
            base = float(len(query) or 1)
            rows.append([base, 1.0, base / 10, 0.5])
        return np.array(rows, dtype=np.float32)

    def encode_query(self, query):
        return self.encode_text([query])[0]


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


def build_text_pipeline():
    retriever = app_module.Retriever(dim=4)
    retriever.metadata = [
        {
            "id": 0,
            "text": "CLIP aligns images and text into a shared embedding space.",
            "source_file": "clip.md",
            "heading_path": "CLIP",
            "chunk_index": 0,
        }
    ]
    embedder = FakeTextEmbedder()
    app_module._rebuild_text_retriever(retriever, embedder)
    return app_module.RAGPipeline(embedder, retriever, FakeGenerator())


def build_image_retriever():
    retriever = app_module.Retriever(dim=4)
    retriever.metadata = [
        {
            "image_id": 0,
            "source_file": "clip_diagram.png",
            "page_num": 0,
            "image_path": "clip_diagram.png",
            "caption": "diagram",
            "ocr_text": "CLIP OCR",
            "embedding_type": "clip_image",
            "faiss_id": 0,
        }
    ]
    retriever.index.add(np.array([[10.0, 1.0, 1.0, 0.5]], dtype=np.float32))
    return retriever


def test_search_images_returns_results(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "IMAGE_DIR", tmp_path)
    monkeypatch.setattr(app_module, "IMAGE_INDEX_DIR", tmp_path / "image_index")
    monkeypatch.setattr(app_module, "_clip_embedder", FakeClipEmbedder())
    monkeypatch.setattr(app_module, "_image_retriever", build_image_retriever())

    client = TestClient(app_module.app)
    response = client.post("/api/search-images", json={"query": "clip diagram", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["results"]
    assert body["results"][0]["source_file"] == "clip_diagram.png"
    assert body["results"][0]["ocr_text"] == "CLIP OCR"

    list_response = client.get("/api/images")
    assert list_response.status_code == 200
    assert list_response.json()["total_images"] == 1


def test_upload_image_runs_ocr_and_updates_multimodal_search(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "KNOWLEDGE_BASE_DIR", tmp_path / "kb")
    monkeypatch.setattr(app_module, "INDEX_DIR", tmp_path / "text_index")
    monkeypatch.setattr(app_module, "IMAGE_DIR", tmp_path / "images")
    monkeypatch.setattr(app_module, "IMAGE_INDEX_DIR", tmp_path / "image_index")
    (tmp_path / "kb").mkdir(parents=True, exist_ok=True)
    (tmp_path / "images").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app_module, "_pipeline", build_text_pipeline())
    monkeypatch.setattr(app_module, "_clip_embedder", FakeClipEmbedder())
    monkeypatch.setattr(app_module, "_image_retriever", app_module.Retriever(dim=4))
    monkeypatch.setattr(app_module, "parse_image_text", lambda path: "CLIP OCR text from uploaded image")

    client = TestClient(app_module.app)

    upload_response = client.post(
        "/api/upload-image",
        files={"file": ("demo.png", b"fake-image-bytes", "image/png")},
    )
    assert upload_response.status_code == 200
    assert upload_response.json()["filename"] == "uploaded_demo.png"

    search_response = client.post("/api/search-multimodal", json={"query": "CLIP OCR text", "top_k": 5})
    assert search_response.status_code == 200
    body = search_response.json()
    assert body["answer"]
    assert body["text_results"]
    assert body["image_results"]
    assert body["image_results"][0]["source_file"] == "uploaded_demo.png"
    assert "CLIP OCR text" in body["image_results"][0]["ocr_text"]
    assert any(item["file"] == "uploaded_demo.png" for item in body["text_results"])


def test_multimodal_search_returns_generated_answer(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "KNOWLEDGE_BASE_DIR", tmp_path / "kb")
    monkeypatch.setattr(app_module, "INDEX_DIR", tmp_path / "text_index")
    monkeypatch.setattr(app_module, "IMAGE_DIR", tmp_path / "images")
    monkeypatch.setattr(app_module, "IMAGE_INDEX_DIR", tmp_path / "image_index")
    (tmp_path / "kb").mkdir(parents=True, exist_ok=True)
    (tmp_path / "images").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app_module, "_pipeline", build_text_pipeline())
    monkeypatch.setattr(app_module, "_clip_embedder", FakeClipEmbedder())
    monkeypatch.setattr(app_module, "_image_retriever", build_image_retriever())

    client = TestClient(app_module.app)
    response = client.post("/api/search-multimodal", json={"query": "shared embedding space", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "mock answer for shared embedding space"
    assert body["text_results"]
    assert body["image_results"]
