"""CLI interface for Reddit Discussion RAG System."""

import os
import sys
import json
from pathlib import Path
import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.embeddings import EmbeddingModel
from src.retrieval import DenseRetriever
from src.reranker import MultiStageReranker
from src.evaluator import RetrieverEvaluator
from src.generator import RAGAnswerGenerator
from src.data_loader import RedditDataLoader


console = Console()


class RAGSystem:
    """Complete RAG system pipeline."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize RAG system components."""
        console.print("[bold cyan]Initializing RAG System...[/bold cyan]")

        self.embedder = EmbeddingModel(model_name)
        self.reranker = MultiStageReranker(use_cross_encoder=True)
        self.generator = RAGAnswerGenerator()
        self.retriever = None
        self.texts = None
        self.metadata = None

        console.print(f"[green]✓[/green] Embedding model loaded: {model_name}")

    def load_data(self, texts, metadata):
        """Load and index documents."""
        console.print(f"[bold cyan]Indexing {len(texts)} documents...[/bold cyan]")

        self.texts = texts
        self.metadata = metadata

        embeddings = self.embedder.encode(texts)
        self.retriever = DenseRetriever(embeddings, texts, metadata)

        console.print(f"[green]✓[/green] Indexed {len(texts)} documents")

    def search(self, query: str, k: int = 10, use_reranking: bool = True) -> dict:
        """
        Search and optionally re-rank documents.

        Args:
            query: Search query
            k: Number of results to return
            use_reranking: Whether to apply re-ranking

        Returns:
            Search results with scores
        """
        # Encode query
        query_embedding = self.embedder.encode(query)

        # Initial retrieval
        retrieved = self.retriever.retrieve(query_embedding, k=k*2)

        # Re-rank if enabled
        if use_reranking:
            ranked_results = self.reranker.rerank(query, retrieved, k=k)
        else:
            ranked_results = [
                type('obj', (object,), {
                    'idx': r.idx,
                    'text': r.text,
                    'metadata': r.metadata,
                    'final_score': 1.0 / (1.0 + r.score),
                    'retrieval_score': 1.0 / (1.0 + r.score),
                    'semantic_score': 0.5,
                    'community_score': 0.5
                })() for r in retrieved[:k]
            ]

        return {
            "query": query,
            "results": ranked_results,
            "num_results": len(ranked_results)
        }

    def generate_answer(self, search_results: dict) -> str:
        """Generate answer from search results."""
        answer_obj = self.generator.generate(
            search_results["query"],
            search_results["results"],
            num_sources=3
        )
        return answer_obj


@click.group()
def cli():
    """Reddit Discussion RAG System - Retrieval Augmented Generation with Re-ranking."""
    pass


@cli.command()
def demo():
    """Run interactive demo."""
    # Initialize system
    rag = RAGSystem(model_name="all-MiniLM-L6-v2")

    # Load sample data
    texts, metadata = RedditDataLoader.create_sample_dataset()
    rag.load_data(texts, metadata)

    console.print(Panel.fit(
        "[bold green]Reddit Discussion RAG System Ready![/bold green]\n"
        "Type your questions about programming. Type 'exit' to quit.",
        title="Demo Mode",
        border_style="green"
    ))

    while True:
        query = console.input("\n[bold cyan]Query:[/bold cyan] ").strip()

        if query.lower() == "exit":
            console.print("[yellow]Goodbye![/yellow]")
            break

        if not query:
            continue

        # Search
        with console.status("[bold]Searching...[/bold]"):
            results = rag.search(query, k=5, use_reranking=True)

        # Display results
        console.print(f"\n[bold]Found {results['num_results']} relevant discussions:[/bold]\n")

        table = Table(title="Search Results with Re-ranking Scores", show_header=True)
        table.add_column("Rank", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Community", style="yellow")
        table.add_column("Text", style="white", max_width=50)

        for i, result in enumerate(results["results"], 1):
            table.add_row(
                str(i),
                f"{result.final_score:.3f}",
                f"⬆️{result.metadata.get('upvotes', 0)}",
                result.text[:60] + "..."
            )

        console.print(table)

        # Generate answer
        console.print("\n[bold cyan]Generating answer from retrieved sources...[/bold cyan]\n")
        answer_obj = rag.generate_answer(results)

        console.print(Panel(
            answer_obj.answer,
            title="Generated Answer",
            border_style="green",
            expand=False
        ))

        console.print(f"\n[dim]Confidence: {answer_obj.confidence:.2%}[/dim]")


@cli.command()
def evaluate():
    """Evaluate retrieval quality on benchmark queries."""
    # Initialize system
    rag = RAGSystem(model_name="all-MiniLM-L6-v2")

    # Load sample data
    texts, metadata = RedditDataLoader.create_sample_dataset()
    rag.load_data(texts, metadata)

    # Load benchmark queries
    benchmark_queries = RedditDataLoader.create_benchmark_queries()

    console.print(Panel.fit(
        f"[bold]Evaluating on {len(benchmark_queries)} benchmark queries...[/bold]",
        title="Evaluation",
        border_style="cyan"
    ))

    # Test both ranking strategies
    strategies = {
        "Dense Retrieval Only": False,
        "Dense Retrieval + Re-ranking": True
    }

    all_metrics = {}

    for strategy_name, use_reranking in strategies.items():
        console.print(f"\n[bold]{strategy_name}[/bold]")

        retrieved_indices = []

        for benchmark in benchmark_queries:
            query = benchmark["query"]
            relevant_indices = set(benchmark["relevant_indices"])

            results = rag.search(query, k=10, use_reranking=use_reranking)
            indices = [r.idx for r in results["results"]]
            retrieved_indices.append(indices)

        relevant_indices_list = [set(bq["relevant_indices"]) for bq in benchmark_queries]

        metrics = RetrieverEvaluator.evaluate(
            retrieved_indices,
            relevant_indices_list,
            k=10
        )

        all_metrics[strategy_name] = metrics

        # Display metrics
        table = Table(title=f"{strategy_name} - Retrieval Metrics", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Score", style="green")

        table.add_row("MRR", f"{metrics.mrr:.4f}")
        table.add_row("NDCG@10", f"{metrics.ndcg:.4f}")
        table.add_row("Precision@10", f"{metrics.precision_at_k:.4f}")
        table.add_row("Recall@10", f"{metrics.recall_at_k:.4f}")
        table.add_row("MAP@10", f"{metrics.map_at_k:.4f}")
        table.add_row("Hit Rate", f"{metrics.hit_rate:.4f}")

        console.print(table)

    # Improvement analysis
    if len(all_metrics) == 2:
        console.print("\n[bold cyan]Performance Improvement:[/bold cyan]")
        baseline = list(all_metrics.values())[0]
        improved = list(all_metrics.values())[1]

        ndcg_improvement = ((improved.ndcg - baseline.ndcg) / baseline.ndcg * 100) if baseline.ndcg > 0 else 0
        precision_improvement = ((improved.precision_at_k - baseline.precision_at_k) / baseline.precision_at_k * 100) if baseline.precision_at_k > 0 else 0

        console.print(f"  NDCG Improvement: {ndcg_improvement:+.1f}%")
        console.print(f"  Precision Improvement: {precision_improvement:+.1f}%")


@cli.command()
@click.option("--query", prompt="Enter your query", help="Search query")
@click.option("--k", default=5, help="Number of results to return")
@click.option("--no-rerank", is_flag=True, help="Disable re-ranking")
def search(query, k, no_rerank):
    """Search for relevant discussions."""
    rag = RAGSystem()
    texts, metadata = RedditDataLoader.create_sample_dataset()
    rag.load_data(texts, metadata)

    results = rag.search(query, k=k, use_reranking=not no_rerank)

    console.print(f"\n[bold]Results for: {query}[/bold]\n")

    for i, result in enumerate(results["results"], 1):
        console.print(f"[bold cyan]{i}.[/bold cyan] Score: {result.final_score:.3f}")
        console.print(f"   {result.text[:80]}...")
        console.print(f"   👍 {result.metadata.get('upvotes', 0)} | 🏆 {result.metadata.get('awards', 0)}\n")


if __name__ == "__main__":
    cli()
