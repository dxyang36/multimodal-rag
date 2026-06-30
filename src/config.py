"""Central configuration — single source of truth for paths, models, and hyperparameters."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Data
DATA_DIR = ROOT_DIR / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"

# Artifacts
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
INDEX_DIR = ARTIFACTS_DIR / "faiss_index"
INDEX_FILE = INDEX_DIR / "index.faiss"
META_FILE = INDEX_DIR / "metadata.json"
IMAGE_INDEX_DIR = ARTIFACTS_DIR / "faiss_image_index"

# Embedding model (384-dim, 5 MB, fast on CPU)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# CLIP model (512-dim, ~150 MB, CPU OK for small batches)
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_IMAGE_DIM = 512

# Image storage
IMAGE_DIR = DATA_DIR / "images"

# Chunking
CHUNK_SIZE = 400       # characters per chunk
CHUNK_OVERLAP = 80     # overlap between adjacent chunks

# Retrieval
TOP_K = 5

# LLM API — key from environment, never hardcoded
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
