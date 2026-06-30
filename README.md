# Multimodal RAG

A multimodal retrieval-augmented generation project for document question answering, image retrieval, and OCR-enhanced search.

## Highlights

- Text RAG over `PDF`, `DOCX`, `Markdown`, and `TXT`
- Semantic retrieval with `FAISS`
- Image retrieval with `CLIP`
- OCR-enhanced multimodal search
- FastAPI backend with upload and query endpoints
- Automated tests for retrieval, upload, and multimodal flows

## Tech Stack

- Backend: `FastAPI`, `Uvicorn`
- Retrieval: `FAISS`
- Text embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Image embeddings: `openai/clip-vit-base-patch32`
- Generation: `DeepSeek API`
- OCR: `PyTesseract`

## Project Structure

```text
multimodal-rag/
|- src/                  # Core pipeline, parser, retriever, generator, API
|- scripts/              # Index build and query scripts
|- tests/                # Retrieval and API tests
|- static/               # Minimal web UI
|- data/                 # Sample documents and images
|- artifacts/            # Generated FAISS indexes (ignored in Git)
|- assets/screenshots/   # Optional screenshots for README/demo
```

## Features

### 1. Text Question Answering

- Parse local knowledge files
- Split content into chunks
- Build vector embeddings
- Retrieve relevant passages
- Generate answers with cited sources

### 2. File Upload

- Upload `pdf`, `docx`, `md`, and `txt`
- Rebuild text index incrementally
- Return document and chunk statistics

### 3. Image Search

- Upload images
- Build CLIP image embeddings
- Search images with text queries

### 4. Multimodal Search

- Combine text retrieval and image retrieval
- Extract OCR text from uploaded images
- Add OCR text back into the text index for cross-modal recall

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your API key:

```env
DEEPSEEK_API_KEY=your_api_key_here
HF_ENDPOINT=https://hf-mirror.com
```

### 3. Build indexes

```bash
python scripts/build_index.py
python scripts/build_image_index.py
```

### 4. Start the API server

```bash
uvicorn src.app:app --reload
```

Open `http://127.0.0.1:8000` after the server starts.

## Main API Endpoints

- `GET /api/health` - Service health and index stats
- `GET /api/files` - Indexed document list
- `POST /api/query` - Text QA
- `POST /api/upload` - Upload a document
- `GET /api/images` - Indexed image list
- `POST /api/upload-image` - Upload an image
- `POST /api/search-images` - Image retrieval
- `POST /api/search-multimodal` - Joint text and image search

## Run Tests

```bash
pytest
```

## Notes For Public Repos

- `.env` is ignored and should never be committed
- Generated indexes in `artifacts/` should be rebuilt locally
- User-uploaded files under `data/knowledge_base/uploaded_*` and `data/images/uploaded_*` should stay out of Git

## Roadmap

- Better frontend experience
- Stronger retrieval evaluation
- More robust OCR and multimodal ranking
- Optional deployment recipe for online demo
