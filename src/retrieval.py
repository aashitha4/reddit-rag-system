"""Dense vector retrieval using FAISS."""

import faiss
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RetrievalResult:
    """Single retrieval result."""
    idx: int
    score: float
    text: str
    metadata: dict


class DenseRetriever:
    """FAISS-based dense vector retriever."""

    def __init__(self, embeddings: np.ndarray, texts: List[str], metadata: Optional[List[dict]] = None):
        """
        Initialize dense retriever.

        Args:
            embeddings: Document embeddings (n, d)
            texts: Document texts
            metadata: Document metadata (upvotes, awards, timestamp, etc.)
        """
        self.texts = texts
        self.metadata = metadata or [{} for _ in texts]
        self.embedding_dim = embeddings.shape[1]

        # Create FAISS index
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings.astype(np.float32))

    def retrieve(self, query_embedding: np.ndarray, k: int = 10) -> List[RetrievalResult]:
        """
        Retrieve top-k documents by L2 distance.

        Args:
            query_embedding: Query embedding (d,)
            k: Number of results to retrieve

        Returns:
            List of RetrievalResult objects
        """
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(query_embedding, k)

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.texts):
                results.append(RetrievalResult(
                    idx=int(idx),
                    score=float(distance),
                    text=self.texts[int(idx)],
                    metadata=self.metadata[int(idx)]
                ))
        return results

    def batch_retrieve(self, query_embeddings: np.ndarray, k: int = 10) -> List[List[RetrievalResult]]:
        """Retrieve for multiple queries."""
        query_embeddings = query_embeddings.astype(np.float32)
        distances, indices = self.index.search(query_embeddings, k)

        all_results = []
        for query_idx, (dist_row, idx_row) in enumerate(zip(distances, indices)):
            results = []
            for idx, distance in zip(idx_row, dist_row):
                if idx < len(self.texts):
                    results.append(RetrievalResult(
                        idx=int(idx),
                        score=float(distance),
                        text=self.texts[int(idx)],
                        metadata=self.metadata[int(idx)]
                    ))
            all_results.append(results)
        return all_results

    def save(self, path: str):
        """Save FAISS index."""
        faiss.write_index(self.index, path)

    @staticmethod
    def load(path: str, texts: List[str], metadata: Optional[List[dict]] = None) -> "DenseRetriever":
        """Load FAISS index."""
        retriever = DenseRetriever.__new__(DenseRetriever)
        retriever.index = faiss.read_index(path)
        retriever.texts = texts
        retriever.metadata = metadata or [{} for _ in texts]
        retriever.embedding_dim = retriever.index.d
        return retriever
