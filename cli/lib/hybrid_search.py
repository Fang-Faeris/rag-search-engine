import logging

from .keyword_search import InvertedIndex
from .llm_evaluation import evaluate_results
from .query_enhancement import enhance_query
from .reranking import rerank_results
from .search_utils import (
    DEFAULT_ALPHA,
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    DEFAULT_RRF_SEARCH_LIMIT,
    HYBRID_CANDIDATE_MULTIPLIER,
    RERANK_CANDIDATE_MULTIPLIER,
    EnhancementMethod,
    HybridSearchResult,
    Movie,
    RerankedSearchResult,
    RerankMethod,
    RRFSearchResult,
    SearchResult,
    load_movies,
)
from .semantic_search import ChunkedSemanticSearch

logger = logging.getLogger(__name__)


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

    def _get_candidates(
        self, query: str, limit: int
    ) -> tuple[list[SearchResult], list[SearchResult]]:
        """Retrieve candidate documents from both search engines."""
        candidate_limit = limit * HYBRID_CANDIDATE_MULTIPLIER

        bm25_results = self._bm25_search(query, candidate_limit)
        semantic_results = self.semantic_search.search_chunks(query, candidate_limit)

        return bm25_results, semantic_results

    def _bm25_search(self, query: str, limit: int) -> list[SearchResult]:
        """Retrieve ranked documents using BM25 keyword search."""
        return self.index.bm25_search(query, limit)

    def weighted_search(
        self,
        query: str,
        alpha: float = DEFAULT_ALPHA,
        limit: int = DEFAULT_LIMIT,
    ) -> list[HybridSearchResult]:
        """Combine keyword and semantic scores using a weighted average."""
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between zero and one.")

        if limit < 0:
            raise ValueError("Limit must be nonnegative.")

        if limit == 0:
            return []

        bm25_results, semantic_results = self._get_candidates(query, limit)

        bm25_scores = normalize_scores([result["score"] for result in bm25_results])
        semantic_scores = normalize_scores(
            [result["score"] for result in semantic_results]
        )

        combined_results: dict[int, HybridSearchResult] = {}
        for result, score in zip(bm25_results, bm25_scores, strict=True):
            movie_id = result["id"]
            combined_results[movie_id] = {
                **result,
                "bm25_score": score,
                "semantic_score": 0.0,
                "score": 0.0,
            }

        for result, score in zip(semantic_results, semantic_scores, strict=True):
            movie_id = result["id"]
            if movie_id in combined_results:
                combined_results[movie_id]["semantic_score"] = score
            else:
                combined_results[movie_id] = {
                    **result,
                    "bm25_score": 0.0,
                    "semantic_score": score,
                    "score": 0.0,
                }

        for result in combined_results.values():
            result["score"] = hybrid_score(
                result["bm25_score"], result["semantic_score"], alpha
            )

        ranked_results = sorted(
            combined_results.values(),
            key=lambda result: result["score"],
            reverse=True,
        )

        return ranked_results[:limit]

    def rrf_search(
        self, query: str, k: int = DEFAULT_RRF_K, limit: int = DEFAULT_RRF_SEARCH_LIMIT
    ) -> list[RRFSearchResult]:
        """Combine keyword and semantic rankings using reciprocal rank fusion."""
        if k < 0:
            raise ValueError("K must be nonnegative.")
        if limit < 0:
            raise ValueError("Limit must be nonnegative.")

        if limit == 0:
            return []

        bm25_results, semantic_results = self._get_candidates(query, limit)
        combined_results: dict[int, RRFSearchResult] = {}

        for rank, result in enumerate(bm25_results, start=1):
            movie_id = result["id"]

            combined_results[movie_id] = {
                **result,
                "bm25_rank": rank,
                "semantic_rank": None,
                "score": rrf_score(rank, k),
            }

        for rank, result in enumerate(semantic_results, start=1):
            movie_id = result["id"]

            if movie_id in combined_results:
                combined_results[movie_id]["semantic_rank"] = rank
                combined_results[movie_id]["score"] += rrf_score(rank, k)
            else:
                combined_results[movie_id] = {
                    **result,
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "score": rrf_score(rank, k),
                }

        ranked_results = sorted(
            combined_results.values(),
            key=lambda result: result["score"],
            reverse=True,
        )

        return ranked_results[:limit]


def normalize_scores(scores: list[float]) -> list[float]:
    """Normalize scores to a range between zero and one."""
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if min_score == max_score:
        return [1.0 for _ in scores]

    return [(score - min_score) / (max_score - min_score) for score in scores]


def hybrid_score(
    bm25_score: float,
    semantic_score: float,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Combine normalized keyword and semantic relevance scores."""
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = DEFAULT_RRF_K) -> float:
    """Calculate the reciprocal rank contribution."""
    return 1 / (k + rank)


def normalize_command(scores: list[float]) -> None:
    """Normalize scores and display the resulting values."""
    normalized_scores = normalize_scores(scores)

    for score in normalized_scores:
        print(f"* {score:.4f}")


def weighted_search_command(
    query: str,
    alpha: float = DEFAULT_ALPHA,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Perform a weighted hybrid search and display ranked results."""
    search_instance = HybridSearch(load_movies())
    results = search_instance.weighted_search(query, alpha, limit)

    for i, result in enumerate(results, start=1):
        print(f"{i}. {result['title']}")
        print(f"   Hybrid Score: {result['score']:.3f}")
        print(
            f"   BM25: {result['bm25_score']:.3f}, "
            f"Semantic: {result['semantic_score']:.3f}"
        )
        print(f"   {result['description'][:100]}...")


def log_search_results(
    stage: str,
    results: list[RRFSearchResult] | list[RerankedSearchResult],
) -> None:
    """Log search results with their ranking information."""
    if not logger.isEnabledFor(logging.DEBUG):
        return

    lines = [
        f"{'Rank':>4}  {'BM25':>5}  {'Semantic':>8}  {'RRF':>8}  {'Rerank':>8}  Title",
        "-" * 90,
    ]

    for i, movie in enumerate(results, start=1):
        bm25_rank = movie["bm25_rank"]
        semantic_rank = movie["semantic_rank"]

        bm25 = str(bm25_rank) if bm25_rank is not None else "N/A"
        semantic = str(semantic_rank) if semantic_rank is not None else "N/A"

        rerank = "N/A"

        if "cross_encoder_score" in movie:
            rerank = f"{movie['cross_encoder_score']:.3f}"
        elif "rerank_score" in movie:
            rerank = f"{movie['rerank_score']:.3f}"
        elif "rerank_rank" in movie:
            rerank = str(movie["rerank_rank"])

        lines.append(
            f"{i:>4}  {bm25:>5}  {semantic:>8}  "
            f"{movie['score']:>8.4f}  {rerank:>8}  {movie['title']}"
        )

    logger.debug(
        "%s (%d results):\n%s",
        stage,
        len(results),
        "\n".join(lines),
    )


def rrf_search_command(
    query: str,
    k: int = DEFAULT_RRF_K,
    limit: int = DEFAULT_LIMIT,
    enhance: EnhancementMethod | None = None,
    rerank_method: RerankMethod | None = None,
    evaluate: bool = False,
) -> None:
    """Perform an RRF hybrid search and display ranked results."""
    original_query = query

    logger.debug("Original query: %s", query)

    if enhance is not None:
        enhanced_query = enhance_query(query, enhance)

        print(f"Enhanced query ({enhance}): '{query}' -> '{enhanced_query}'\n")

        query = enhanced_query

    logger.debug("Query after enhancement: %s", query)

    search_limit = limit

    if rerank_method is not None:
        search_limit *= RERANK_CANDIDATE_MULTIPLIER

    search_instance = HybridSearch(load_movies())

    results: list[RRFSearchResult] | list[RerankedSearchResult]
    results = search_instance.rrf_search(query, k, search_limit)

    log_search_results("RRF search results", results)

    if rerank_method is not None:
        print(f"Re-ranking top {len(results)} results using {rerank_method} method...")

        results = rerank_results(query, results, rerank_method)

        log_search_results("Reranked search results", results)

    final_results = results[:limit]

    log_search_results("Final search results", final_results)

    print(f"Reciprocal Rank Fusion Results for '{query}' (k={k}):\n")

    for i, result in enumerate(final_results, start=1):
        print(f"{i}. {result['title']}")

        if "rerank_score" in result:
            print(f"   Re-rank Score: {result['rerank_score']:.3f}/10")
        if "rerank_rank" in result:
            print(f"   Re-rank Rank: {result['rerank_rank']}")
        if "cross_encoder_score" in result:
            print(f"   Cross Encoder Score: {result['cross_encoder_score']:.3f}")

        print(f"   RRF Score: {result['score']:.3f}")
        print(
            f"   BM25 Rank: {result['bm25_rank']}, "
            f"Semantic Rank: {result['semantic_rank']}"
        )
        print(f"   {result['description'][:100]}...")
        print()

    if evaluate:
        scores = evaluate_results(original_query, final_results)

        for i, (result, score) in enumerate(
            zip(final_results, scores, strict=True),
            start=1,
        ):
            print(f"{i}. {result['title']}: {score}/3")
