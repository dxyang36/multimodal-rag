"""FastAPI service for text, image, and OCR-enhanced multimodal retrieval."""

import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.chunker import extract_headings, split_text
from src.clip_embedder import CLIPEmbedder
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLIP_IMAGE_DIM,
    CLIP_MODEL_NAME,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    IMAGE_DIR,
    IMAGE_INDEX_DIR,
    INDEX_DIR,
    KNOWLEDGE_BASE_DIR,
    TOP_K,
)
from src.embedder import Embedder
from src.generator import Generator
from src.parser import parse_file, parse_image_text
from src.pipeline import RAGPipeline
from src.retriever import Retriever

load_dotenv()
os.environ.setdefault("HF_HUB_OFFLINE", "1")

SUPPORTED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_INDEX_DIR.mkdir(parents=True, exist_ok=True)

_pipeline: RAGPipeline | None = None
_image_retriever: Retriever | None = None
_clip_embedder: CLIPEmbedder | None = None
_lock = threading.RLock()


def _build_pipeline() -> RAGPipeline:
    embedder = Embedder(EMBEDDING_MODEL_NAME)
    retriever = Retriever.load(INDEX_DIR, EMBEDDING_DIM)
    api_key = os.getenv("DEEPSEEK_API_KEY", DEEPSEEK_API_KEY)
    generator = Generator(api_key=api_key, base_url=DEEPSEEK_BASE_URL, model=DEEPSEEK_MODEL)
    return RAGPipeline(embedder, retriever, generator)


def get_pipeline() -> RAGPipeline:
    global _pipeline
    with _lock:
        if _pipeline is None:
            _pipeline = _build_pipeline()
        return _pipeline


def get_image_retriever() -> Retriever:
    global _image_retriever
    with _lock:
        if _image_retriever is None:
            idx_file = IMAGE_INDEX_DIR / "index.faiss"
            if idx_file.exists():
                _image_retriever = Retriever.load(IMAGE_INDEX_DIR, CLIP_IMAGE_DIM)
            else:
                _image_retriever = Retriever(CLIP_IMAGE_DIM)
        return _image_retriever


def get_clip_embedder() -> CLIPEmbedder:
    global _clip_embedder
    with _lock:
        if _clip_embedder is None:
            _clip_embedder = CLIPEmbedder(CLIP_MODEL_NAME)
        return _clip_embedder


def _collect_file_stats(metadata: list[dict]) -> list[dict]:
    stats: dict[str, dict] = {}
    for item in metadata:
        source = item.get("source_file", "unknown")
        if source not in stats:
            stats[source] = {
                "filename": source,
                "chunk_count": 0,
                "heading": item.get("heading_path", ""),
            }
        stats[source]["chunk_count"] += 1
    return sorted(stats.values(), key=lambda item: item["filename"].lower())


def _rebuild_text_retriever(retriever: Retriever, embedder: Embedder) -> None:
    retriever.index = Retriever(retriever.dim).index
    if not retriever.metadata:
        return

    texts = [item["text"] for item in retriever.metadata]
    embeddings = embedder.encode(texts, show_progress=False)
    retriever.index.add(embeddings.astype("float32"))

    for idx, item in enumerate(retriever.metadata):
        item["faiss_id"] = idx


def _rebuild_image_retriever(retriever: Retriever, clip: CLIPEmbedder) -> None:
    retriever.index = Retriever(retriever.dim).index
    if not retriever.metadata:
        return

    image_paths = [str(IMAGE_DIR / item["image_path"]) for item in retriever.metadata]
    embeddings = clip.encode_images(image_paths)
    retriever.index.add(embeddings.astype("float32"))

    for idx, item in enumerate(retriever.metadata):
        item["faiss_id"] = idx
        item["image_id"] = idx


def _sanitize_upload_name(filename: str | None) -> str:
    raw_name = Path(filename or "upload.txt").name
    suffix = Path(raw_name).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix or 'unknown'}")
    return f"uploaded_{raw_name}"


def _sanitize_image_name(filename: str | None) -> str:
    raw_name = Path(filename or "image.png").name
    suffix = Path(raw_name).suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {suffix or 'unknown'}")
    return f"uploaded_{raw_name}"


def _chunk_ocr_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks if chunks else [text]


def _upsert_image_record(dst_name: str, dst_path: Path, ocr_text: str) -> tuple[int, int]:
    retriever = get_image_retriever()
    clip = get_clip_embedder()

    retriever.metadata = [item for item in retriever.metadata if item.get("source_file") != dst_name]
    retriever.metadata.append(
        {
            "image_id": len(retriever.metadata),
            "source_file": dst_name,
            "page_num": 0,
            "image_path": dst_name,
            "caption": ocr_text[:120],
            "ocr_text": ocr_text,
            "embedding_type": "clip_image",
        }
    )
    _rebuild_image_retriever(retriever, clip)
    retriever.save(IMAGE_INDEX_DIR)

    latest = next(item for item in retriever.metadata if item["source_file"] == dst_name)
    return latest["image_id"], retriever.size


def _upsert_ocr_chunks(dst_name: str, ocr_text: str) -> None:
    pipeline = get_pipeline()
    pipeline.retriever.metadata = [
        item
        for item in pipeline.retriever.metadata
        if not (
            item.get("source_file") == dst_name
            and item.get("heading_path", "").startswith("OCR >")
        )
    ]

    chunks = _chunk_ocr_text(ocr_text)
    start_id = len(pipeline.retriever.metadata)
    for idx, chunk_text in enumerate(chunks):
        pipeline.retriever.metadata.append(
            {
                "id": start_id + idx,
                "text": chunk_text,
                "source_file": dst_name,
                "heading_path": "OCR > Extracted Image Text",
                "chunk_index": idx,
            }
        )

    _rebuild_text_retriever(pipeline.retriever, pipeline.embedder)
    pipeline.retriever.save(INDEX_DIR)


app = FastAPI(
    title="Multimodal RAG API",
    description="Knowledge-base retrieval augmented generation service.",
    version="0.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., description="User question")
    top_k: int = Field(default=TOP_K, ge=1, le=20, description="Number of retrieved chunks")


class SourceModel(BaseModel):
    file: str
    heading: str
    score: float


class ChunkModel(BaseModel):
    text: str
    score: float
    source: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceModel]
    retrieved_chunks: list[ChunkModel]
    encode_time_ms: float
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class FileItem(BaseModel):
    filename: str
    chunk_count: int
    heading: str


class FilesResponse(BaseModel):
    files: list[FileItem]
    doc_count: int
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    index_size: int
    image_index_size: int
    doc_count: int
    embedding_model: str
    embedding_dim: int
    clip_model: str


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    total_chunks: int
    doc_count: int
    replaced: bool = False


class ImageSearchRequest(BaseModel):
    query: str = Field(..., description="Text query used to retrieve relevant images")
    top_k: int = Field(default=5, ge=1, le=20)


class ImageResult(BaseModel):
    image_id: int
    image_path: str
    score: float
    source_file: str
    page_num: int = 0
    caption: str = ""
    ocr_text: str = ""


class ImageSearchResponse(BaseModel):
    query: str
    results: list[ImageResult]
    time_ms: float


class MultimodalSearchResponse(BaseModel):
    query: str
    answer: str
    text_results: list[SourceModel]
    image_results: list[ImageResult]
    time_ms: float


class ImageUploadResponse(BaseModel):
    filename: str
    image_id: int
    total_images: int


class ImageListResponse(BaseModel):
    images: list[ImageResult]
    total_images: int


@app.get("/api/health", response_model=HealthResponse)
async def health():
    with _lock:
        pipeline = get_pipeline()
        image_retriever = get_image_retriever()
        files = _collect_file_stats(pipeline.retriever.metadata)
        return HealthResponse(
            status="ok",
            index_size=pipeline.retriever.size,
            image_index_size=image_retriever.size,
            doc_count=len(files),
            embedding_model=EMBEDDING_MODEL_NAME,
            embedding_dim=EMBEDDING_DIM,
            clip_model=CLIP_MODEL_NAME,
        )


@app.get("/api/files", response_model=FilesResponse)
async def list_files():
    with _lock:
        pipeline = get_pipeline()
        files = _collect_file_stats(pipeline.retriever.metadata)
        return FilesResponse(
            files=[FileItem(**item) for item in files],
            doc_count=len(files),
            chunk_count=pipeline.retriever.size,
        )


@app.post("/api/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    with _lock:
        pipeline = get_pipeline()
        return pipeline.query(req.query, top_k=req.top_k)


@app.post("/api/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    dst_name = _sanitize_upload_name(file.filename)
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    with _lock:
        pipeline = get_pipeline()
        existing_count = sum(1 for item in pipeline.retriever.metadata if item.get("source_file") == dst_name)
        pipeline.retriever.metadata = [
            item for item in pipeline.retriever.metadata if item.get("source_file") != dst_name
        ]

        dst = KNOWLEDGE_BASE_DIR / dst_name
        if dst.exists():
            dst.unlink()
        dst.write_bytes(content)

        text = parse_file(dst).strip()
        if not text:
            _rebuild_text_retriever(pipeline.retriever, pipeline.embedder)
            pipeline.retriever.save(INDEX_DIR)
            files = _collect_file_stats(pipeline.retriever.metadata)
            return UploadResponse(
                filename=dst_name,
                chunks_added=0,
                total_chunks=pipeline.retriever.size,
                doc_count=len(files),
                replaced=existing_count > 0,
            )

        headings = extract_headings(text)
        heading_path = " > ".join(headings) if headings else dst_name
        chunk_texts = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

        start_id = len(pipeline.retriever.metadata)
        for idx, chunk_text in enumerate(chunk_texts):
            pipeline.retriever.metadata.append(
                {
                    "id": start_id + idx,
                    "text": chunk_text,
                    "source_file": dst_name,
                    "heading_path": heading_path,
                    "chunk_index": idx,
                }
            )

        _rebuild_text_retriever(pipeline.retriever, pipeline.embedder)
        pipeline.retriever.save(INDEX_DIR)

        files = _collect_file_stats(pipeline.retriever.metadata)
        return UploadResponse(
            filename=dst_name,
            chunks_added=len(chunk_texts),
            total_chunks=pipeline.retriever.size,
            doc_count=len(files),
            replaced=existing_count > 0,
        )


@app.post("/api/upload-image", response_model=ImageUploadResponse)
async def upload_image(file: UploadFile = File(...)):
    dst_name = _sanitize_image_name(file.filename)
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    dst_path = IMAGE_DIR / dst_name
    dst_path.write_bytes(content)
    ocr_text = parse_image_text(dst_path)

    with _lock:
        image_id, total_images = _upsert_image_record(dst_name, dst_path, ocr_text)
        _upsert_ocr_chunks(dst_name, ocr_text)

    return ImageUploadResponse(filename=dst_name, image_id=image_id, total_images=total_images)


@app.get("/api/images", response_model=ImageListResponse)
async def list_images():
    with _lock:
        retriever = get_image_retriever()
        images = [
            ImageResult(
                image_id=item["image_id"],
                image_path=item["image_path"],
                score=1.0,
                source_file=item["source_file"],
                page_num=item.get("page_num", 0),
                caption=item.get("caption", ""),
                ocr_text=item.get("ocr_text", ""),
            )
            for item in retriever.metadata
        ]
        return ImageListResponse(images=images, total_images=len(images))


@app.post("/api/search-images", response_model=ImageSearchResponse)
async def search_images(req: ImageSearchRequest):
    t0 = time.perf_counter()
    with _lock:
        retriever = get_image_retriever()
        if retriever.size == 0:
            return ImageSearchResponse(query=req.query, results=[], time_ms=0)

        clip = get_clip_embedder()
        q_vec = clip.encode_query(req.query)
        hits = retriever.retrieve(q_vec, top_k=req.top_k)

    results = [
        ImageResult(
            image_id=hit["image_id"],
            image_path=hit["image_path"],
            score=hit["score"],
            source_file=hit["source_file"],
            page_num=hit.get("page_num", 0),
            caption=hit.get("caption", ""),
            ocr_text=hit.get("ocr_text", ""),
        )
        for hit in hits
    ]
    return ImageSearchResponse(query=req.query, results=results, time_ms=(time.perf_counter() - t0) * 1000)


@app.post("/api/search-multimodal", response_model=MultimodalSearchResponse)
async def search_multimodal(req: ImageSearchRequest):
    t0 = time.perf_counter()
    with _lock:
        pipeline = get_pipeline()
        image_retriever = get_image_retriever()

        text_query_vec = pipeline.embedder.encode_query(req.query)
        text_hits = pipeline.retriever.retrieve(text_query_vec, top_k=req.top_k)
        text_sources = [
            SourceModel(
                file=item["source_file"],
                heading=item.get("heading_path", ""),
                score=round(item.get("score", 0.0), 4),
            )
            for item in text_hits
        ]

        image_hits = []
        if image_retriever.size > 0:
            clip = get_clip_embedder()
            image_query_vec = clip.encode_query(req.query)
            image_hits = image_retriever.retrieve(image_query_vec, top_k=req.top_k)

        image_results = [
            ImageResult(
                image_id=hit["image_id"],
                image_path=hit["image_path"],
                score=hit["score"],
                source_file=hit["source_file"],
                page_num=hit.get("page_num", 0),
                caption=hit.get("caption", ""),
                ocr_text=hit.get("ocr_text", ""),
            )
            for hit in image_hits
        ]

        answer = "未找到足够的相关内容来生成回答。"
        if text_hits:
            try:
                answer = pipeline.generator.generate(req.query, text_hits)["answer"]
            except Exception:
                answer = text_hits[0]["text"]

    return MultimodalSearchResponse(
        query=req.query,
        answer=answer,
        text_results=text_sources,
        image_results=image_results,
        time_ms=(time.perf_counter() - t0) * 1000,
    )


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app.mount("/images", StaticFiles(directory=str(IMAGE_DIR)), name="images")


@app.get("/")
async def serve_index():
    if not STATIC_DIR.is_dir():
        raise HTTPException(status_code=404, detail="Static frontend not found")
    return FileResponse(STATIC_DIR / "index.html")


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
