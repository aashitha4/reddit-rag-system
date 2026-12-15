"""Reddit RAG System - Retrieval-Augmented Generation with Re-ranking."""

__version__ = "1.0.0"
__author__ = "Aashitha"

from .embeddings import EmbeddingModel
from .retrieval import DenseRetriever, RetrievalResult
from .reranker import MultiStageReranker, RankedResult
from .evaluator import RetrieverEvaluator, EvaluationMetrics
from .generator import RAGAnswerGenerator, GeneratedAnswer
from .data_loader import RedditDataLoader

__all__ = [
    "EmbeddingModel",
    "DenseRetriever",
    "RetrievalResult",
    "MultiStageReranker",
    "RankedResult",
    "RetrieverEvaluator",
    "EvaluationMetrics",
    "RAGAnswerGenerator",
    "GeneratedAnswer",
    "RedditDataLoader"
]
