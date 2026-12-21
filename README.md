# Multimodal RAG Search Engine

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![RAG](https://img.shields.io/badge/AI-RAG-orange)
![uv](https://img.shields.io/badge/Package_Manager-uv-purple)
![Ruff](https://img.shields.io/badge/Code_Quality-Ruff-green)

## Overview

A modular, multimodal retrieval-augmented generation (RAG) search engine built in Python that combines traditional information retrieval, semantic embeddings, and large language models to retrieve, rank, evaluate, and synthesize information from a movie dataset.

The system supports keyword-based, semantic, hybrid, and image-based retrieval alongside intelligent query enhancement and context-aware answer generation.

## Features

| Component | Capabilities |
|---|---|
| Keyword Search | Inverted indexes, tokenization, stemming, TF-IDF, and BM25 |
| Semantic Search | Vector embeddings, cosine similarity, and document chunking |
| Hybrid Search | Weighted score fusion and Reciprocal Rank Fusion (RRF) |
| Query Enhancement | Spelling correction, query rewriting, and expansion |
| Reranking | Individual LLM scoring, batch ranking, and cross-encoder ranking |
| Search Evaluation | Precision@k, Recall@k, F1 score, and LLM relevance scoring |
| Augmented Generation | RAG, summarization, source citations, and question answering |
| Multimodal Search | Image-assisted query rewriting and CLIP-based image-to-text retrieval |

## System Architecture

```mermaid
flowchart TD
    A[Text Query] --> B[Optional Query Enhancement]
    B --> C[BM25 Keyword Search]
    B --> D[Semantic Search]
    C --> E[Hybrid Search Fusion]
    D --> E
    E --> F[Optional Reranking]
    F --> G[Ranked Results]
    G --> H[Search Evaluation]
    G --> I[Retrieval-Augmented Generation]
    I --> J[Generated Response]

    K[Image Query] --> L[CLIP Image Encoder]
    M[Movie Documents] --> N[CLIP Text Encoder]
    L --> O[Cosine Similarity]
    N --> O
    O --> P[Ranked Movie Results]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Application development |
| NumPy | Numerical computation and vector operations |
| NLTK | Natural language preprocessing |
| Sentence Transformers | Semantic embeddings and reranking |
| CLIP and Pillow | Multimodal embeddings and image processing |
| OpenRouter and OpenAI SDK | LLM integration |
| argparse | Command-line interfaces |
| uv and Ruff | Dependency management and code quality |

### AI Models

- **all-MiniLM-L6-v2:** Semantic text embeddings
- **clip-ViT-B-32:** Multimodal image and text embeddings
- **cross-encoder/ms-marco-TinyBERT-L2-v2:** Result reranking
- **openrouter/free:** LLM-powered functionality

## Getting Started

### Prerequisites

- Python 3.12+
- uv package manager
- Boot.dev movie dataset and supporting data files
- OpenRouter API key for LLM-powered features

### Installation

```bash
git clone https://github.com/Fang-Faeris/rag-search-engine.git
cd rag-search-engine
uv sync
```

### Data Setup

Obtain the supporting files from the Boot.dev RAG Search Engine course and place them in the `data/` directory:

```text
data/
├── movies.json
├── stopwords.txt
├── golden_dataset.json
└── paddington.jpeg
```

For LLM-powered functionality, create a `.env` file in the project root:

```dotenv
OPENROUTER_API_KEY=your_api_key_here
```

Datasets, generated caches, and API credentials are excluded from version control.

### Build Indexes and Embeddings

```bash
uv run cli/keyword_search_cli.py build
uv run cli/semantic_search_cli.py verify-embeddings
uv run cli/semantic_search_cli.py embed-chunks
```

Initial execution may take several minutes while models are downloaded and embeddings are generated.

## Usage

### Keyword Search

```bash
uv run cli/keyword_search_cli.py bm25search "dinosaur park" --limit 5
```

### Semantic Search

```bash
uv run cli/semantic_search_cli.py search-chunked "prehistoric creatures" --limit 5
```

### Hybrid Search

```bash
uv run cli/hybrid_search_cli.py rrf-search "dinosaur park" --limit 5
```

### Query Enhancement and Reranking

```bash
uv run cli/hybrid_search_cli.py rrf-search "bear movie" --enhance rewrite --rerank-method cross_encoder
```

### Retrieval-Augmented Generation

```bash
uv run cli/augmented_generation_cli.py question "What is Jurassic Park about?"
```

### Multimodal Search

```bash
uv run cli/multimodal_search_cli.py image-search data/paddington.jpeg
```

Additional commands and configuration options are available through each CLI's `--help` argument.

## Search Evaluation

Retrieval performance is evaluated against a golden dataset containing predefined queries and relevant movie titles.

```bash
uv run cli/evaluation_cli.py --limit 5
```

| Metric | Description |
|---|---|
| Precision@k | Proportion of retrieved results that are relevant |
| Recall@k | Proportion of known relevant documents retrieved |
| F1 Score | Harmonic mean of precision and recall |

The system also supports LLM-based relevance evaluation:

```bash
uv run cli/hybrid_search_cli.py rrf-search "dinosaur" --evaluate
```

## Engineering and Design Decisions

- **Modular architecture:** Separates command-line interfaces from application logic.
- **Shared configuration:** Centralizes constants, file paths, model names, and typed data structures.
- **Caching:** Persists keyword indexes and semantic embeddings to reduce repeated computation.
- **Reusable utilities:** Reduces duplicated logic across retrieval and generation pipelines.
- **Validation and logging:** Improves reliability and provides visibility into search rankings.
- **Code quality:** Uses Ruff, type annotations, and Conventional Commits.

## Limitations and Future Improvements

The current implementation uses local similarity comparisons, regenerates CLIP text embeddings during image searches, and depends on external LLM availability for generative features.

Potential improvements include:

- Caching multimodal embeddings.
- Expanding automated testing and performance benchmarking.
- Integrating a dedicated vector database.
- Developing a REST API and interactive search interface.

## Acknowledgments

Developed as part of the Boot.dev RAG Search Engine course, with additional architectural refactoring, reusable utilities, type annotations, validation, and debugging improvements implemented throughout development.
