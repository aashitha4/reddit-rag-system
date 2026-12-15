"""Retrieval evaluation metrics and benchmarking."""

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class EvaluationMetrics:
    """Retrieval evaluation metrics."""
    mrr: float  # Mean Reciprocal Rank
    ndcg: float  # Normalized Discounted Cumulative Gain
    precision_at_k: float  # Precision@k
    recall_at_k: float  # Recall@k
    map_at_k: float  # Mean Average Precision
    hit_rate: float  # Whether any relevant doc was retrieved


class RetrieverEvaluator:
    """Evaluate retrieval quality using standard IR metrics."""

    @staticmethod
    def _get_relevance(item_idx: int, relevant_indices: List[int]) -> int:
        """Check if item is relevant (binary relevance)."""
        return 1 if item_idx in relevant_indices else 0

    @staticmethod
    def mean_reciprocal_rank(retrieved_indices: List[List[int]], relevant_indices: List[List[int]]) -> float:
        """
        Compute Mean Reciprocal Rank.

        Args:
            retrieved_indices: List of retrieved document indices per query
            relevant_indices: List of relevant document indices per query

        Returns:
            MRR score [0, 1]
        """
        rr_scores = []

        for retrieved, relevant in zip(retrieved_indices, relevant_indices):
            for rank, doc_idx in enumerate(retrieved, 1):
                if doc_idx in relevant:
                    rr_scores.append(1.0 / rank)
                    break
            else:
                rr_scores.append(0.0)

        return np.mean(rr_scores) if rr_scores else 0.0

    @staticmethod
    def ndcg_at_k(retrieved_indices: List[List[int]], relevant_indices: List[List[int]], k: int = 10) -> float:
        """
        Compute Normalized Discounted Cumulative Gain.

        Args:
            retrieved_indices: List of retrieved document indices per query
            relevant_indices: List of relevant document indices per query
            k: Cutoff rank

        Returns:
            NDCG score [0, 1]
        """
        ndcg_scores = []

        for retrieved, relevant in zip(retrieved_indices, relevant_indices):
            # Compute DCG
            dcg = 0.0
            for rank, doc_idx in enumerate(retrieved[:k], 1):
                relevance = 1 if doc_idx in relevant else 0
                dcg += relevance / np.log2(rank + 1)

            # Compute ideal DCG
            ideal_dcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))

            if ideal_dcg > 0:
                ndcg = dcg / ideal_dcg
            else:
                ndcg = 0.0

            ndcg_scores.append(ndcg)

        return np.mean(ndcg_scores) if ndcg_scores else 0.0

    @staticmethod
    def precision_at_k(retrieved_indices: List[List[int]], relevant_indices: List[List[int]], k: int = 10) -> float:
        """Compute Precision@k."""
        precisions = []

        for retrieved, relevant in zip(retrieved_indices, relevant_indices):
            num_relevant = sum(1 for idx in retrieved[:k] if idx in relevant)
            precision = num_relevant / k if k > 0 else 0.0
            precisions.append(precision)

        return np.mean(precisions) if precisions else 0.0

    @staticmethod
    def recall_at_k(retrieved_indices: List[List[int]], relevant_indices: List[List[int]], k: int = 10) -> float:
        """Compute Recall@k."""
        recalls = []

        for retrieved, relevant in zip(retrieved_indices, relevant_indices):
            if len(relevant) == 0:
                recalls.append(1.0)
                continue

            num_relevant = sum(1 for idx in retrieved[:k] if idx in relevant)
            recall = num_relevant / len(relevant)
            recalls.append(recall)

        return np.mean(recalls) if recalls else 0.0

    @staticmethod
    def map_at_k(retrieved_indices: List[List[int]], relevant_indices: List[List[int]], k: int = 10) -> float:
        """Compute Mean Average Precision."""
        aps = []

        for retrieved, relevant in zip(retrieved_indices, relevant_indices):
            if len(relevant) == 0:
                aps.append(1.0)
                continue

            num_relevant_retrieved = 0
            ap = 0.0

            for rank, doc_idx in enumerate(retrieved[:k], 1):
                if doc_idx in relevant:
                    num_relevant_retrieved += 1
                    ap += num_relevant_retrieved / rank

            ap = ap / min(len(relevant), k)
            aps.append(ap)

        return np.mean(aps) if aps else 0.0

    @staticmethod
    def hit_rate(retrieved_indices: List[List[int]], relevant_indices: List[List[int]]) -> float:
        """Compute hit rate (whether any relevant doc was retrieved)."""
        hits = []

        for retrieved, relevant in zip(retrieved_indices, relevant_indices):
            hit = any(idx in relevant for idx in retrieved)
            hits.append(1.0 if hit else 0.0)

        return np.mean(hits) if hits else 0.0

    @staticmethod
    def evaluate(
        retrieved_indices: List[List[int]],
        relevant_indices: List[List[int]],
        k: int = 10
    ) -> EvaluationMetrics:
        """
        Compute all evaluation metrics.

        Args:
            retrieved_indices: List of retrieved document indices per query
            relevant_indices: List of relevant document indices per query
            k: Cutoff rank

        Returns:
            EvaluationMetrics object
        """
        return EvaluationMetrics(
            mrr=RetrieverEvaluator.mean_reciprocal_rank(retrieved_indices, relevant_indices),
            ndcg=RetrieverEvaluator.ndcg_at_k(retrieved_indices, relevant_indices, k),
            precision_at_k=RetrieverEvaluator.precision_at_k(retrieved_indices, relevant_indices, k),
            recall_at_k=RetrieverEvaluator.recall_at_k(retrieved_indices, relevant_indices, k),
            map_at_k=RetrieverEvaluator.map_at_k(retrieved_indices, relevant_indices, k),
            hit_rate=RetrieverEvaluator.hit_rate(retrieved_indices, relevant_indices)
        )

    @staticmethod
    def compare_rankers(
        retrieval_results: List[List],
        query_embeddings: List,
        relevant_indices: List[List[int]],
        rerankers: Dict[str, object],
        k: int = 10
    ) -> Dict[str, EvaluationMetrics]:
        """
        Compare multiple re-ranking strategies.

        Args:
            retrieval_results: Initial retrieval results
            query_embeddings: Query embeddings for re-ranking
            relevant_indices: Relevant indices for each query
            rerankers: Dict of reranker_name -> reranker_instance
            k: Cutoff rank

        Returns:
            Dict of ranker_name -> EvaluationMetrics
        """
        results_comparison = {}

        for ranker_name, ranker in rerankers.items():
            retrieved_indices = []

            for i, (results, query) in enumerate(zip(retrieval_results, query_embeddings)):
                ranked = ranker.rerank(query, results, k=k)
                indices = [r.idx for r in ranked]
                retrieved_indices.append(indices)

            metrics = RetrieverEvaluator.evaluate(retrieved_indices, relevant_indices, k)
            results_comparison[ranker_name] = metrics

        return results_comparison
