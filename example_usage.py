"""
Comprehensive example showing all features of Reddit RAG System.

This demonstrates:
1. Loading and embedding documents
2. Dense retrieval with FAISS
3. Multi-stage re-ranking
4. Retrieval evaluation
5. Answer generation with Claude
"""

from src.embeddings import EmbeddingModel
from src.retrieval import DenseRetriever
from src.reranker import MultiStageReranker
from src.evaluator import RetrieverEvaluator
from src.generator import RAGAnswerGenerator
from src.data_loader import RedditDataLoader


def example_basic_search():
    """Example 1: Basic dense retrieval and re-ranking."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Search with Re-ranking")
    print("="*60)

    # Load sample data
    texts, metadata = RedditDataLoader.create_sample_dataset()
    print(f"\nLoaded {len(texts)} sample Reddit discussions")

    # Create embeddings
    embedder = EmbeddingModel("all-MiniLM-L6-v2")
    embeddings = embedder.encode(texts)
    print(f"Generated {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}")

    # Create retriever
    retriever = DenseRetriever(embeddings, texts, metadata)

    # Create re-ranker
    reranker = MultiStageReranker(use_cross_encoder=True)

    # Perform search
    query = "What programming language should I learn for machine learning?"
    query_embedding = embedder.encode(query)

    # Dense retrieval
    retrieved = retriever.retrieve(query_embedding, k=10)
    print(f"\n--- Dense Retrieval Results ---")
    print(f"Query: {query}\n")
    print("Initial Results (by L2 distance):")
    for i, result in enumerate(retrieved[:3], 1):
        print(f"  {i}. Score: {1.0/(1.0 + result.score):.3f} | {result.text[:50]}...")

    # Re-ranking
    ranked = reranker.rerank(query, retrieved, k=5)
    print(f"\n--- Re-ranked Results ---")
    for i, result in enumerate(ranked, 1):
        print(f"\n  Rank {i}: {result.text[:70]}...")
        print(f"    Final Score: {result.final_score:.3f}")
        print(f"      - Retrieval: {result.retrieval_score:.3f}")
        print(f"      - Semantic: {result.semantic_score:.3f}")
        print(f"      - Community: {result.community_score:.3f}")
        print(f"    Upvotes: {result.metadata.get('upvotes', 0)}")


def example_evaluation():
    """Example 2: Evaluate retrieval quality on benchmark queries."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Retrieval Evaluation & Benchmarking")
    print("="*60)

    # Load data
    texts, metadata = RedditDataLoader.create_sample_dataset()
    embedder = EmbeddingModel("all-MiniLM-L6-v2")
    embeddings = embedder.encode(texts)
    retriever = DenseRetriever(embeddings, texts, metadata)

    # Load benchmark queries
    benchmark_queries = RedditDataLoader.create_benchmark_queries()
    print(f"\nEvaluating on {len(benchmark_queries)} benchmark queries:")
    for bq in benchmark_queries:
        print(f"  - {bq['query']}")

    # Evaluate without re-ranking
    print("\n--- WITHOUT Re-ranking ---")
    retrieved_indices_baseline = []
    for bq in benchmark_queries:
        query_embedding = embedder.encode(bq['query'])
        results = retriever.retrieve(query_embedding, k=10)
        indices = [r.idx for r in results]
        retrieved_indices_baseline.append(indices)

    relevant_indices = [set(bq['relevant_indices']) for bq in benchmark_queries]
    metrics_baseline = RetrieverEvaluator.evaluate(
        retrieved_indices_baseline,
        relevant_indices,
        k=10
    )

    print(f"MRR:        {metrics_baseline.mrr:.4f}")
    print(f"NDCG@10:    {metrics_baseline.ndcg:.4f}")
    print(f"Precision:  {metrics_baseline.precision_at_k:.4f}")
    print(f"Recall:     {metrics_baseline.recall_at_k:.4f}")
    print(f"Hit Rate:   {metrics_baseline.hit_rate:.4f}")

    # Evaluate with re-ranking
    print("\n--- WITH Re-ranking ---")
    reranker = MultiStageReranker(use_cross_encoder=True)
    retrieved_indices_reranked = []

    for bq in benchmark_queries:
        query = bq['query']
        query_embedding = embedder.encode(query)
        retrieved = retriever.retrieve(query_embedding, k=10)
        ranked = reranker.rerank(query, retrieved, k=10)
        indices = [r.idx for r in ranked]
        retrieved_indices_reranked.append(indices)

    metrics_reranked = RetrieverEvaluator.evaluate(
        retrieved_indices_reranked,
        relevant_indices,
        k=10
    )

    print(f"MRR:        {metrics_reranked.mrr:.4f}")
    print(f"NDCG@10:    {metrics_reranked.ndcg:.4f}")
    print(f"Precision:  {metrics_reranked.precision_at_k:.4f}")
    print(f"Recall:     {metrics_reranked.recall_at_k:.4f}")
    print(f"Hit Rate:   {metrics_reranked.hit_rate:.4f}")

    # Show improvements
    print("\n--- Improvements from Re-ranking ---")
    ndcg_improvement = ((metrics_reranked.ndcg - metrics_baseline.ndcg) / metrics_baseline.ndcg * 100) if metrics_baseline.ndcg > 0 else 0
    precision_improvement = ((metrics_reranked.precision_at_k - metrics_baseline.precision_at_k) / metrics_baseline.precision_at_k * 100) if metrics_baseline.precision_at_k > 0 else 0

    print(f"NDCG Improvement:       {ndcg_improvement:+.1f}%")
    print(f"Precision Improvement:  {precision_improvement:+.1f}%")


def example_answer_generation():
    """Example 3: Generate answers using Claude."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Answer Generation with Claude")
    print("="*60)

    # Load data and set up RAG
    texts, metadata = RedditDataLoader.create_sample_dataset()
    embedder = EmbeddingModel("all-MiniLM-L6-v2")
    embeddings = embedder.encode(texts)
    retriever = DenseRetriever(embeddings, texts, metadata)
    reranker = MultiStageReranker(use_cross_encoder=True)
    generator = RAGAnswerGenerator()

    # Query
    query = "What are the best programming languages and tools for backend development?"

    # Search
    query_embedding = embedder.encode(query)
    retrieved = retriever.retrieve(query_embedding, k=10)
    ranked = reranker.rerank(query, retrieved, k=5)

    print(f"\nQuery: {query}")
    print(f"\nRetrieved {len(ranked)} relevant discussions:")
    for i, result in enumerate(ranked, 1):
        print(f"  {i}. (Score: {result.final_score:.3f}) {result.text[:60]}...")

    # Generate answer
    print("\n--- Generating Answer ---\n")
    answer_obj = generator.generate(query, ranked)

    print(answer_obj.answer)

    print(f"\n--- Confidence: {answer_obj.confidence:.2%} ---")
    print(f"\nSources used:")
    for source in answer_obj.sources:
        print(f"  - Post {source['rank']}: {source['text'][:50]}...")
        print(f"    Upvotes: {source['upvotes']}, Relevance: {source['relevance_score']:.2f}")


def example_custom_weights():
    """Example 4: Customize re-ranking weights."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Custom Re-ranking Weights")
    print("="*60)

    texts, metadata = RedditDataLoader.create_sample_dataset()
    embedder = EmbeddingModel("all-MiniLM-L6-v2")
    embeddings = embedder.encode(texts)
    retriever = DenseRetriever(embeddings, texts, metadata)
    reranker = MultiStageReranker(use_cross_encoder=True)

    query = "Best programming language to learn"
    query_embedding = embedder.encode(query)
    retrieved = retriever.retrieve(query_embedding, k=10)

    print(f"\nQuery: {query}\n")

    # Scenario 1: Favor semantic relevance
    print("--- Scenario 1: Heavy on semantic relevance ---")
    ranked1 = reranker.rerank(
        query, retrieved, k=3,
        retrieval_weight=0.1,
        semantic_weight=0.8,
        community_weight=0.1
    )
    for i, r in enumerate(ranked1, 1):
        print(f"  {i}. Score: {r.final_score:.3f} | {r.text[:50]}...")

    # Scenario 2: Favor community signals
    print("\n--- Scenario 2: Heavy on community validation ---")
    ranked2 = reranker.rerank(
        query, retrieved, k=3,
        retrieval_weight=0.2,
        semantic_weight=0.1,
        community_weight=0.7
    )
    for i, r in enumerate(ranked2, 1):
        print(f"  {i}. Score: {r.final_score:.3f} | {r.text[:50]}...")

    # Scenario 3: Balanced
    print("\n--- Scenario 3: Balanced approach (default) ---")
    ranked3 = reranker.rerank(
        query, retrieved, k=3,
        retrieval_weight=0.3,
        semantic_weight=0.4,
        community_weight=0.3
    )
    for i, r in enumerate(ranked3, 1):
        print(f"  {i}. Score: {r.final_score:.3f} | {r.text[:50]}...")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Reddit RAG System - Comprehensive Examples")
    print("="*60)

    # Run examples
    example_basic_search()
    example_evaluation()
    # NOTE: Answer generation requires ANTHROPIC_API_KEY
    # Uncomment to run:
    # example_answer_generation()
    example_custom_weights()

    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60 + "\n")
