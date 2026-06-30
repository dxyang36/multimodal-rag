"""Build FAISS image index from all images in data/images/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.clip_embedder import CLIPEmbedder
from src.config import CLIP_IMAGE_DIM, CLIP_MODEL_NAME, IMAGE_DIR, IMAGE_INDEX_DIR
from src.retriever import Retriever


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
    images = sorted([p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in exts])

    if not images:
        print(f"No images found in {IMAGE_DIR}")
        return

    print(f"[1/3] Found {len(images)} images in {IMAGE_DIR}")

    print(f"[2/3] Loading CLIP model: {CLIP_MODEL_NAME}")
    clip = CLIPEmbedder(CLIP_MODEL_NAME)
    embeddings = clip.encode_images([str(p) for p in images])
    print(f"      Embeddings shape: {embeddings.shape}")

    print("[3/3] Building FAISS image index...")
    retriever = Retriever(CLIP_IMAGE_DIM)
    metadata = []
    for i, img_path in enumerate(images):
        metadata.append({
            "image_id": i,
            "source_file": img_path.name,
            "page_num": 0,
            "image_path": img_path.name,
            "caption": "",
            "embedding_type": "clip_image",
        })
    retriever.add(embeddings, metadata)
    retriever.save(IMAGE_INDEX_DIR)
    print(f"      Saved {retriever.size} vectors to {IMAGE_INDEX_DIR}")


if __name__ == "__main__":
    main()
