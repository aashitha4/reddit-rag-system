"""Answer generation using Claude with source attribution."""

import os
from anthropic import Anthropic
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class GeneratedAnswer:
    """Generated answer with source attribution."""
    answer: str
    sources: List[Dict]
    confidence: float


class RAGAnswerGenerator:
    """Generate grounded answers using Claude with retrieved sources."""

    def __init__(self, api_key: str = None):
        """
        Initialize answer generator.

        Args:
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
        """
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = "claude-3-5-sonnet-20241022"

    def generate(
        self,
        query: str,
        ranked_results: List,
        num_sources: int = 3
    ) -> GeneratedAnswer:
        """
        Generate answer from ranked retrieval results.

        Args:
            query: Original user query
            ranked_results: List of RankedResult objects from re-ranker
            num_sources: Number of top sources to use

        Returns:
            GeneratedAnswer with answer and attribution
        """
        # Build context from top results
        sources = []
        context_text = "## Retrieved Discussion Posts:\n\n"

        for i, result in enumerate(ranked_results[:num_sources], 1):
            source_info = {
                "rank": i,
                "text": result.text,
                "upvotes": result.metadata.get("upvotes", 0),
                "awards": result.metadata.get("awards", 0),
                "relevance_score": result.final_score,
                "url": result.metadata.get("url", "")
            }
            sources.append(source_info)

            context_text += f"**Post {i}** (Upvotes: {source_info['upvotes']}, Relevance: {source_info['relevance_score']:.2f})\n"
            context_text += f"{result.text}\n\n"

        # Create prompt for Claude
        prompt = f"""You are a helpful assistant that synthesizes information from Reddit discussions.

Based on the following Reddit discussion posts retrieved for the query, provide a comprehensive and accurate answer.

Query: {query}

{context_text}

Please:
1. Synthesize the key insights from these discussions
2. Provide a well-structured answer
3. Acknowledge if there are conflicting viewpoints
4. Indicate which post(s) support each point (e.g., "According to Post 1...")
5. Be honest about confidence level

Answer:"""

        # Generate answer
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )

        answer_text = message.content[0].text

        # Calculate confidence based on scores
        confidence = sum(s["relevance_score"] for s in sources) / len(sources) if sources else 0.0

        return GeneratedAnswer(
            answer=answer_text,
            sources=sources,
            confidence=min(1.0, confidence)
        )

    def stream_generate(
        self,
        query: str,
        ranked_results: List,
        num_sources: int = 3
    ):
        """
        Stream answer generation for real-time output.

        Args:
            query: Original user query
            ranked_results: List of RankedResult objects
            num_sources: Number of sources to use

        Yields:
            Text chunks of the generated answer
        """
        sources = []
        context_text = "## Retrieved Discussion Posts:\n\n"

        for i, result in enumerate(ranked_results[:num_sources], 1):
            sources.append({
                "rank": i,
                "text": result.text,
                "upvotes": result.metadata.get("upvotes", 0),
                "awards": result.metadata.get("awards", 0),
                "relevance_score": result.final_score
            })
            context_text += f"**Post {i}** (Upvotes: {sources[-1]['upvotes']}, Relevance: {sources[-1]['relevance_score']:.2f})\n"
            context_text += f"{result.text}\n\n"

        prompt = f"""You are a helpful assistant that synthesizes information from Reddit discussions.

Query: {query}

{context_text}

Please synthesize the key insights and provide a comprehensive answer, referencing which posts support each point."""

        with self.client.messages.stream(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        ) as stream:
            for text in stream.text_stream:
                yield text
