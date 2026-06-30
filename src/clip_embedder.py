"""CLIP dual encoder for image and text embeddings in a shared space."""

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPEmbedder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()
        self.model.to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.device = device
        self.dim = self.model.config.projection_dim

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / (norms + 1e-8)

    def encode_images(self, image_paths: list[str], batch_size: int = 8) -> np.ndarray:
        """Encode images into L2-normalized float32 vectors."""
        all_embeddings = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            images = [Image.open(path).convert("RGB") for path in batch]
            inputs = self.processor(images=images, return_tensors="pt", padding=True)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.no_grad():
                outputs = self.model.get_image_features(**inputs)
            vecs = outputs.pooler_output.cpu().numpy().astype(np.float32)
            all_embeddings.append(self._normalize(vecs))
        return np.concatenate(all_embeddings, axis=0) if all_embeddings else np.empty((0, self.dim), dtype=np.float32)

    def encode_text(self, queries: list[str], batch_size: int = 16) -> np.ndarray:
        """Encode text into L2-normalized float32 vectors."""
        all_embeddings = []
        for i in range(0, len(queries), batch_size):
            batch = queries[i : i + batch_size]
            inputs = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.no_grad():
                outputs = self.model.get_text_features(**inputs)
            vecs = outputs.pooler_output.cpu().numpy().astype(np.float32)
            all_embeddings.append(self._normalize(vecs))
        return np.concatenate(all_embeddings, axis=0) if all_embeddings else np.empty((0, self.dim), dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_text([query])[0]
