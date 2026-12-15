"""Vector embedding generation using sentence transformers."""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union
from pathlib import Path
import json


class EmbeddingModel:
    """Wrapper for embedding models with caching support."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model.

        Args:
            model_name: HuggingFace model identifier (default is fast, 384-dim)
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: Union[str, List[str]], batch_size: int = 32) -> np.ndarray:
        """
        Encode text(s) to embeddings.

        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding

        Returns:
            Embedding array of shape (n, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True)
        return embeddings.astype(np.float32)

    def save_config(self, path: Union[str, Path]):
        """Save embedding model config."""
        config = {"model_name": self.model_name, "embedding_dim": self.embedding_dim}
        with open(path, "w") as f:
            json.dump(config, f)

    @staticmethod
    def load_config(path: Union[str, Path]) -> dict:
        """Load embedding model config."""
        with open(path, "r") as f:
            return json.load(f)
