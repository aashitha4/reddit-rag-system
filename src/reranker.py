"""Multi-stage re-ranking with community signals and semantic relevance."""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
from datetime import datetime
from sentence_transformers import CrossEncoder
import math


@dataclass
class RankedResult:
    """Re-ranked result with component scores."""
    idx: int
    text: str
    metadata: dict
    final_score: float
    retrieval_score: float
    semantic_score: float
    community_score: float


class MultiStageReranker:
    """Re-ranker combining semantic relevance and community signals."""

    def __init__(self, use_cross_encoder: bool = True, cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize re-ranker.

        Args:
            use_cross_encoder: Whether to use cross-encoder for semantic re-ranking
            cross_encoder_model: Cross-encoder model name
        """
        self.use_cross_encoder = use_cross_encoder
        self.cross_encoder = None

        if use_cross_encoder:
            try:
                self.cross_encoder = CrossEncoder(cross_encoder_model)
            except Exception as e:
                print(f"Warning: Could not load cross-encoder: {e}. Using fallback method.")
                self.use_cross_encoder = False

    def normalize_score(self, scores: np.ndarray, reverse: bool = False) -> np.ndarray:
        """Normalize scores to [0, 1] range."""
        if len(scores) == 0:
            return scores

        min_val, max_val = scores.min(), scores.max()
        if min_val == max_val:
            return np.ones_like(scores)

        normalized = (scores - min_val) / (max_val - min_val)
        return 1.0 - normalized if reverse else normalized

    def compute_community_score(self, results: List) -> np.ndarray:
        """
        Compute community signal score (upvotes + awards with time decay).

        Args:
            results: List of RetrievalResult objects

        Returns:
            Community scores array
        """
        scores = []
        now = datetime.now().timestamp()

        for result in results:
            upvotes = result.metadata.get("upvotes", 0)
            awards = result.metadata.get("awards", 0) * 5
            timestamp = result.metadata.get("timestamp", now)

            # Time decay (older posts less important)
            days_old = max(1, (now - timestamp) / 86400)
            time_decay = 1.0 / math.log(days_old + 2)

            community_score = (upvotes + awards) * time_decay
            scores.append(max(0, community_score))

        return np.array(scores)

    def compute_semantic_score(self, query: str, results: List) -> np.ndarray:
        """
        Compute semantic relevance score using cross-encoder.

        Args:
            query: Query text
            results: List of RetrievalResult objects

        Returns:
            Semantic scores array
        """
        if not self.use_cross_encoder or self.cross_encoder is None:
            return np.ones(len(results))

        pairs = [[query, result.text] for result in results]
        scores = self.cross_encoder.predict(pairs, convert_to_numpy=True)
        return scores

    def rerank(
        self,
        query: str,
        results: List,
        k: int = 5,
        retrieval_weight: float = 0.3,
        semantic_weight: float = 0.4,
        community_weight: float = 0.3
    ) -> List[RankedResult]:
        """
        Re-rank results using multi-stage ranking.

        Args:
            query: Original query
            results: Initial retrieval results
            k: Number of results to return
            retrieval_weight: Weight for initial retrieval score
            semantic_weight: Weight for cross-encoder semantic score
            community_weight: Weight for community signals

        Returns:
            Sorted list of RankedResult objects
        """
        if not results:
            return []

        # Normalize retrieval scores (inverted - lower L2 distance is better)
        retrieval_scores = np.array([1.0 / (1.0 + result.score) for result in results])
        retrieval_scores = self.normalize_score(retrieval_scores)

        # Semantic score
        semantic_scores = self.compute_semantic_score(query, results)
        semantic_scores = self.normalize_score(semantic_scores)

        # Community score
        community_scores = self.compute_community_score(results)
        community_scores = self.normalize_score(community_scores)

        # Combine scores
        final_scores = (
            retrieval_weight * retrieval_scores +
            semantic_weight * semantic_scores +
            community_weight * community_scores
        )

        # Sort by final score
        sorted_indices = np.argsort(-final_scores)[:k]

        ranked_results = []
        for rank, idx in enumerate(sorted_indices):
            result = results[idx]
            ranked_results.append(RankedResult(
                idx=result.idx,
                text=result.text,
                metadata=result.metadata,
                final_score=float(final_scores[idx]),
                retrieval_score=float(retrieval_scores[idx]),
                semantic_score=float(semantic_scores[idx]),
                community_score=float(community_scores[idx])
            ))

        return ranked_results
