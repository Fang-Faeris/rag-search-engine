import json
import os
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from .search_utils import (
    CACHE_DIR,
    CHUNK_EMBEDDINGS_PATH,
    CHUNK_METADATA_PATH,
    ChunkMetadata,
    ChunkScore,
    EMBEDDING_CHUNK_OVERLAP,
    EMBEDDING_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SEARCH_LIMIT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LIMIT,
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_MODEL_NAME,
    Movie,
    MOVIE_EMBEDDINGS_PATH,
    SearchResult,
    load_movies,
)


EmbeddingArray = NDArray[Any]


class SemanticSearch:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings: EmbeddingArray | None = None
        self.documents: list[Movie] | None = None
        self.document_map: dict[int, Movie] = {}

    def generate_embedding(self, text: str) -> EmbeddingArray:
        """Generate a numerical embedding for a single text input."""
        if not text or not text.strip():
            raise ValueError("cannot generate embedding for empty text")
        return self.model.encode([text])[0]

    def _set_documents(self, documents: list[Movie]) -> None:
        """Store documents and create a lookup map by document ID."""
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

    def build_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        """Generate and cache embeddings for a collection of documents."""
        self._set_documents(documents)
        texts = [f"{doc['title']}: {doc['description']}" for doc in documents]

        self.embeddings = self.model.encode(texts, show_progress_bar=True)
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        """Load cached embeddings or generate them if necessary."""
        self._set_documents(documents)
        if os.path.exists(MOVIE_EMBEDDINGS_PATH):
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query: str, limit: int = DEFAULT_LIMIT) -> list[SearchResult]:
        """Rank documents by cosine similarity to the query embedding."""
        if self.embeddings is None or self.documents is None:
            raise ValueError("No embeddings or documents loaded. Call `load_or_create_embeddings` first.")
        
        query_embedding = self.generate_embedding(query)
        results: list[SearchResult] = []

        for movie, embed in zip(self.documents, self.embeddings, strict=True):
            score = cosine_similarity(query_embedding, embed)
            results.append({**movie, "score": score})
        
        results.sort(key=lambda result: result["score"], reverse=True)
        return results[:limit]


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        super().__init__(model_name)
        self.chunk_embeddings: EmbeddingArray | None = None
        self.chunk_metadata: list[ChunkMetadata] | None = None

    def build_chunk_embeddings(
        self, documents: list[Movie]
    ) -> EmbeddingArray:
        """Generate and cache embeddings for document chunks."""
        self._set_documents(documents)
        chunks: list[str] = []
        chunks_metadata: list[ChunkMetadata] = []

        for movie_idx, doc in enumerate(documents):
            description = doc["description"]
            if not description.strip():
                continue
            doc_chunks = semantic_chunking(
                description,
                EMBEDDING_CHUNK_SIZE,
                EMBEDDING_CHUNK_OVERLAP,
            )

            for chunk_idx, chunk in enumerate(doc_chunks):
                chunks.append(chunk)
                chunks_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": len(doc_chunks),
                    }
                )

        self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)

        self.chunk_metadata = chunks_metadata
        with open(CHUNK_METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "chunks": chunks_metadata,
                    "total_chunks": len(chunks)
                },
                file,
                indent=2
                )

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(
        self, documents: list[Movie]
    ) -> EmbeddingArray:
        """Load cached chunk embeddings or generate them if necessary."""
        self._set_documents(documents)
        if (
            os.path.exists(CHUNK_EMBEDDINGS_PATH)
            and os.path.exists(CHUNK_METADATA_PATH)
        ):
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH, "r", encoding="utf-8") as file:
                self.chunk_metadata = json.load(file)["chunks"]
            
            if len(self.chunk_embeddings) == len(self.chunk_metadata):
                return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)

    def search_chunks(
        self,
        query: str,
        limit: int = DEFAULT_CHUNK_SEARCH_LIMIT,
    ) -> list[SearchResult]:
        """Rank documents by their highest chunk similarity score."""
        if (
            self.chunk_embeddings is None
            or self.chunk_metadata is None
            or self.documents is None
        ):
            raise ValueError("No embeddings or documents loaded")

        query_embedding = self.generate_embedding(query)
        chunk_scores: list[ChunkScore] = []

        for embedding, metadata in zip(
            self.chunk_embeddings,
            self.chunk_metadata,
            strict=True,
        ):
            score = cosine_similarity(query_embedding, embedding)
            chunk_scores.append(
                {
                    "chunk_idx": metadata["chunk_idx"],
                    "movie_idx": metadata["movie_idx"],
                    "score": score
                }
            )

        movie_scores: dict[int, float] = {}
        for chunk in chunk_scores:
            movie_idx = chunk["movie_idx"]
            score = chunk["score"]
            if movie_idx not in movie_scores or score > movie_scores[movie_idx]:
                movie_scores[movie_idx] = score

        ranked_movies = sorted(
            movie_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        results: list[SearchResult] = []
        for movie_idx, score in ranked_movies[:limit]:
            movie = self.documents[movie_idx]
            results.append(
                {
                    **movie,
                    "score": round(score, 3),
                }
            )

        return results


def verify_model() -> None:
    """Verify that the semantic search model loads correctly."""
    search_instance = SemanticSearch()
    print(f"Model loaded: {search_instance.model}")
    print(f"Max sequence length: {search_instance.model.max_seq_length}")


def embed_text(text: str) -> None:
    """Generate a text embedding and display its dimensions."""
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embeddings() -> None:
    """Verify the number and dimensions of document embeddings."""
    search_instance = SemanticSearch()
    documents = load_movies()
    embeddings = search_instance.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def embed_query_text(query: str) -> None:
    """Generate and display an embedding for a search query."""
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def cosine_similarity(vec1: EmbeddingArray, vec2: EmbeddingArray) -> float:
    """Calculate the cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(dot_product / (norm1 * norm2))


def semantic_search(query: str, limit: int = DEFAULT_LIMIT) -> None:
    """Perform a semantic search and display the top-ranked results."""
    search_instance = SemanticSearch()
    search_instance.load_or_create_embeddings(load_movies())
    results = search_instance.search(query, limit)
    for i, res in enumerate(results, start=1):
        print(f"{i}. {res['title']} (score: {res['score']:.4f})")
        print(f"  {res['description'][:100]}...\n")


def _create_chunks(
    units: list[str],
    chunk_size: int,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Group text units into chunks with optional overlap."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be nonnegative and less than chunk size.")
    
    chunks: list[str] = []
    for start in range(0, len(units), chunk_size - overlap):
        end = start + chunk_size
        chunks.append(" ".join(units[start:end]))
        
        if end >= len(units):
            break

    return chunks


def fixed_size_chunking(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into fixed-size chunks based on word count."""
    words = text.split()
    return _create_chunks(words, chunk_size, overlap)


def chunk_command(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> None:
    """Split text into chunks and display the results."""
    chunked_text = fixed_size_chunking(text, chunk_size, overlap)
    print(f"Chunking {len(text)} characters")
    for i, chunk in enumerate(chunked_text, start=1):
        print(f"{i}. {chunk}")


def semantic_chunking(
    text: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks based on sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in parts if s.strip()]
    return _create_chunks(sentences, max_chunk_size, overlap)


def semantic_chunk_command(
    text: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> None:
    """Split text into semantic chunks and display the results."""
    chunks = semantic_chunking(text, max_chunk_size, overlap)
    print(f"Semantically chunking {len(text)} characters")
    for i, chunk in enumerate(chunks, start=1):
        print(f"{i}. {chunk}")


def embed_chunks_command() -> None:
    """Generate or load document chunk embeddings and display their count."""
    search_instance = ChunkedSemanticSearch()
    embeddings = search_instance.load_or_create_chunk_embeddings(load_movies())
    print(f"Generated {len(embeddings)} chunked embeddings")


def search_chunked_command(query: str, limit: int = DEFAULT_LIMIT) -> None:
    """Perform a chunked semantic search and display ranked results."""
    search_instance = ChunkedSemanticSearch()
    search_instance.load_or_create_chunk_embeddings(load_movies())
    results = search_instance.search_chunks(query, limit)

    for i, result in enumerate(results, start=1):
        print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
        print(f"   {result['description'][:100]}...")