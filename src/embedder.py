"""Sentence-transformers wrapper for text embedding.

Using all-MiniLM-L6-v2: 384-dim, ~5 MB model, fast on CPU, compatible with Chinese.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()

    def encode(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """Encode a list of texts into (N, dim) float32 array (L2-normalized)."""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string."""
        return self.encode([query], show_progress=False)[0]
