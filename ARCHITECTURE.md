# System Architecture

## Overview

Reddit Discussion RAG System is a retrieval-augmented generation pipeline optimized for synthesizing information from multiple sources and generating grounded answers.

```
┌─────────────────────────────────────────────────────────────┐
│                    Reddit Discussions DB                     │
│         (10+ million posts, comments, metadata)              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │   Text Preprocessing       │
        │   - Tokenization           │
        │   - Deduplication          │
        └────────────┬───────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │  Embedding Generation      │
        │  - Sentence Transformers   │
        │  - 384-dim vectors         │
        └────────────┬───────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │   FAISS Indexing           │
        │   - IndexFlatL2            │
        │   - Similarity search      │
        └────────────────────────────┘
                     │
      ┌──────────────┴──────────────┐
      │                             │
      ▼                             ▼
   Query         ┌──────────────────────────────┐
    │            │  Dense Retrieval             │
    │            │  - Top-k nearest neighbors   │
    │            │  - L2 distance scoring       │
    │            └──────────────┬───────────────┘
    │                          │
    │                    ┌─────▼──────┐
    │                    │ Initial     │
    │                    │ Results (k) │
    │                    └─────┬──────┘
    │                          │
    │             ┌────────────┴───────────┐
    │             │                        │
    │             ▼                        ▼
    │        ┌─────────────┐          ┌──────────────┐
    │        │ Retrieval   │          │ Community    │
    │        │ Score       │          │ Score        │
    │        │ (L2 dist)   │          │ (upvotes +   │
    │        └──────┬──────┘          │  awards +    │
    │               │                 │  time decay) │
    │               │                 └──────┬───────┘
    │               │                        │
    │               │      ┌─────────────────┘
    │               │      │
    │               ▼      ▼
    │        ┌────────────────────────┐
    │        │ Normalize Scores       │
    │        │ [0, 1] Range           │
    │        └───────────┬────────────┘
    │                    │
    │      ┌─────────────┴──────────────┐
    │      │                            │
    │      ▼                            ▼
    │  Cross-Encoder         Semantic Similarity
    │  (ms-marco)            (Embedding-based)
    │   Re-ranking            Re-ranking
    │                         
    │      ┌─────────────┬──────────────┐
    │      │             │              │
    │      ▼             ▼              ▼
    └─────►  weighted_score = w1*retrieval + w2*semantic + w3*community
             │
             │ Sort by final_score, return top-k
             │
             ▼
        ┌──────────────────────┐
        │  Re-ranked Results   │
        │  (top-k)             │
        └──────────┬───────────┘
                   │
                   ▼
        ┌──────────────────────────┐
        │  Claude 3.5 Sonnet       │
        │  - Build context         │
        │  - Generate answer       │
        │  - Add source refs       │
        └──────────┬───────────────┘
                   │
                   ▼
        ┌──────────────────────────┐
        │  Generated Answer        │
        │  + Source Attribution    │
        │  + Confidence Score      │
        └──────────────────────────┘
```

## Component Details

### 1. Embedding Generation (`src/embeddings.py`)

**Purpose**: Convert text to semantic vectors

**Model**: `all-MiniLM-L6-v2`
- Lightweight (22M parameters)
- Fast inference (384 dimensions)
- Good semantic understanding
- Trained on 215M+ text pairs

**Alternative Models**:
- `all-mpnet-base-v2`: More powerful, slower
- `all-MiniLM-L12-v2`: Better quality
- Multilingual variants for multi-language support

**Key Features**:
- Batch encoding support
- Configuration persistence
- Model caching

### 2. Dense Retrieval (`src/retrieval.py`)

**Purpose**: Fast semantic search using vector similarity

**Index Type**: `IndexFlatL2`
- L2 (Euclidean) distance for similarity
- Exact nearest neighbor search
- O(nd) complexity, fine for <1M docs
- Alternatives: IVF, HNSW for larger indices

**Search Flow**:
1. Encode query to vector
2. Find k-nearest neighbors in embedding space
3. Return with L2 distances
4. Convert distance to relevance score

**Complexity**:
- Indexing: O(nd) where n = docs, d = dimensions
- Search: O(nd) per query
- Space: O(nd)

### 3. Multi-Stage Re-ranking (`src/reranker.py`)

**Purpose**: Improve ranking using semantic relevance and community signals

**Re-ranking Stages**:

#### Stage 1: Retrieval Score
- Input: L2 distance from FAISS
- Formula: `1 / (1 + distance)`
- Range: [0, 1]
- Interpretation: Semantic similarity

#### Stage 2: Cross-Encoder Semantic Score
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Input: (query, document) pair
- Output: Relevance score [0, 5]
- Normalized to [0, 1]

#### Stage 3: Community Score
- Upvotes: Direct relevance indicator
- Awards: Stronger signal (5x weight)
- Time Decay: `1 / ln(days_old + 2)`
  - Recency matters
  - Prevents stale content dominance
- Formula: `(upvotes + 5*awards) * time_decay`

#### Final Combination
```
final_score = 0.3 * retrieval_score + 0.4 * semantic_score + 0.3 * community_score
```

**Why Multiple Signals?**
- Retrieval: Base semantic relevance
- Cross-encoder: Fine-grained relevance without computing for all pairs
- Community: Quality validation from millions of users

### 4. Retrieval Evaluation (`src/evaluator.py`)

**Purpose**: Quantify retrieval quality using IR metrics

**Metrics Implemented**:

#### Mean Reciprocal Rank (MRR)
- Rank of first relevant result
- Penalizes relevant results appearing late
- Perfect: 1.0 (first result relevant)

#### NDCG (Normalized Discounted Cumulative Gain)
- Accounts for ranking position
- Considers relevance gradations
- Perfect: 1.0 (ideal ranking)
- Formula:
  ```
  DCG@k = Σ(rel_i / log2(i+1))
  NDCG = DCG / ideal_DCG
  ```

#### Precision@k
- Fraction of top-k results that are relevant
- Good: High precision = few false positives

#### Recall@k
- Fraction of relevant items retrieved
- Good: High recall = found most relevant items

#### MAP (Mean Average Precision)
- Average precision across all query positions
- Balances precision and recall

#### Hit Rate
- Binary: Did we retrieve any relevant result?
- Percentage of queries with ≥1 relevant result

### 5. Answer Generation (`src/generator.py`)

**Purpose**: Generate grounded answers from retrieved content

**Model**: Claude 3.5 Sonnet
- State-of-the-art reasoning
- Handles complex synthesis
- 200k context window
- Real-time streaming

**Generation Process**:
1. Retrieve top-k results
2. Build context from results
3. Create few-shot prompt
4. Generate answer with source references
5. Stream output for real-time display

**Key Features**:
- Source attribution (Post 1, Post 2, etc.)
- Confidence scoring based on retrieval scores
- Handling conflicting information
- Honest about uncertainty

### 6. Data Loading (`src/data_loader.py`)

**Purpose**: Handle Reddit discussion data

**Supported Formats**:
- JSON with metadata
- Flexible schema

**Metadata Fields**:
- `text`: Discussion content
- `upvotes`: Reddit upvote count
- `awards`: Reddit awards count
- `timestamp`: Unix timestamp
- `url`: Reddit discussion URL
- `subreddit`: Source subreddit

## Performance Characteristics

### Embedding Speed
- 384-dim embeddings at ~1000 docs/sec on CPU
- 10,000 docs: ~10 seconds
- 1,000,000 docs: ~1000 seconds

### Search Speed
- FAISS search: ~1ms per query (100k docs)
- Cross-encoder re-ranking: ~20ms per query
- Total latency: <100ms for typical queries

### Memory Usage
- Embeddings: ~400 bytes per document
- 1M documents: ~400 MB
- FAISS index: Minimal overhead
- Cross-encoder: ~350 MB

## Scaling Strategies

### For Large-Scale Retrieval
1. Use GPU-accelerated FAISS (`IndexFlatL2GPU`)
2. Switch to hierarchical index (IVF)
3. Implement approximate nearest neighbor (HNSW)
4. Use cloud vector DBs (Pinecone, Weaviate)

### For Faster Re-ranking
1. Cache cross-encoder predictions
2. Retrieve more candidates, re-rank fewer
3. Use quantization for cross-encoder
4. Parallel re-ranking on GPU

### For Real-time Systems
1. Update indices incrementally
2. Use approximate indices
3. Batch queries for efficiency
4. Stream answers to users

## Trade-offs

### Retrieval vs Accuracy
- Retrieving more documents increases coverage
- Improves recall, may hurt precision
- Optimization: Tune k based on query type

### Speed vs Quality
- Cross-encoder improves quality but slower
- Can be optional for real-time requirements
- Offline re-ranking after initial retrieval

### Community Signals vs Semantic
- Community signals: High-quality community validation
- Semantic: Catch niche but highly relevant posts
- Combination: Best of both worlds

## Future Enhancements

1. **Hybrid Retrieval**: Combine dense + sparse (BM25)
2. **Query Expansion**: Use LLM to generate query variants
3. **Chain-of-Thought**: Multi-hop reasoning over documents
4. **Fact Verification**: Verify claims with evidence
5. **Multilingual**: Support queries in multiple languages
6. **Filtering**: Add metadata/category filters
7. **Personalization**: User preference signals
8. **Active Learning**: Learn from user feedback

## References

- [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906)
- [Learning to Rank](https://learning2rank.istanford.edu/)
- [Cross-Encoder Re-ranking](https://www.sbert.net/docs/cross_encoders/bi_encoders.html)
- [NDCG Evaluation](https://en.wikipedia.org/wiki/Discounted_cumulative_gain)
- [RAG Papers](https://arxiv.org/abs/2005.11401)
