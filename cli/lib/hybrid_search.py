from .keyword_search import InvertedIndex
from .search_utils import (
    DEFAULT_LIMIT,
    DEFAULT_RRF_SEARCH_LIMIT,
    Movie,
    SearchResult,
)
from .semantic_search import ChunkedSemanticSearch


class HybridSearch:
    """Combine keyword and semantic search for document retrieval."""

    def __init__(self, documents: list[Movie]) -> None:
        self.documents = documents

        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.index = InvertedIndex()

        try:
            self.index.load()
        except FileNotFoundError:
            self.index = InvertedIndex()
            self.index.build(documents)
            self.index.save()

    def _bm25_search(self, query: str, limit: int) -> list[SearchResult]:
        """Retrieve ranked documents using BM25 keyword search."""
        return self.index.bm25_search(query, limit)

    def weighted_search(
        self, query: str, alpha: float, limit: int = DEFAULT_LIMIT
    ) -> list[SearchResult]:
        """Combine keyword and semantic scores using a weighted average."""
        raise NotImplementedError("Weighted hybrid search is not implemented yet.")

    def rrf_search(
        self, query: str, k: int, limit: int = DEFAULT_RRF_SEARCH_LIMIT
    ) -> list[SearchResult]:
        """Combine keyword and semantic rankings using reciprocal rank fusion."""
        raise NotImplementedError("RRF hybrid search is not implemented yet.")


def normalize_scores(scores: list[float]) -> list[float]:
    """Normalize scores to a range between zero and one."""
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if min_score == max_score:
        return [1.0 for _ in scores]

    return [(score - min_score) / (max_score - min_score) for score in scores]


def normalize_command(scores: list[float]) -> None:
    """Normalize scores and display the resulting values."""
    normalized_scores = normalize_scores(scores)

    for score in normalized_scores:
        print(f"* {score:.4f}")
