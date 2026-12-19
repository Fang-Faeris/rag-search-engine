from time import sleep

from .llm_utils import generate_llm_response
from .search_utils import (
    RERANK_REQUEST_DELAY,
    RerankedSearchResult,
    RerankMethod,
    RRFSearchResult,
)


def score_movie(query: str, movie: RRFSearchResult) -> float:
    """Evaluate a movie's relevance to a search query using an LLM."""
    prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {movie["title"]} - {movie["description"]}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""

    response = generate_llm_response(prompt)
    score = float(response)

    if not 0 <= score <= 10:
        raise ValueError("Reranking score must be between 0 and 10.")

    return score


def rerank_individual(
    query: str,
    results: list[RRFSearchResult],
) -> list[RerankedSearchResult]:
    """Rerank search results by evaluating each movie individually."""
    reranked_results: list[RerankedSearchResult] = []

    for i, movie in enumerate(results):
        score = score_movie(query, movie)

        reranked_results.append(
            {
                **movie,
                "rerank_score": score,
            }
        )

        if i < len(results) - 1:
            sleep(RERANK_REQUEST_DELAY)

    return sorted(
        reranked_results,
        key=lambda result: result["rerank_score"],
        reverse=True,
    )


def rerank_results(
    query: str,
    results: list[RRFSearchResult],
    method: RerankMethod,
) -> list[RerankedSearchResult]:
    """Apply the requested reranking method."""
    match method:
        case "individual":
            return rerank_individual(query, results)
        case _:
            raise ValueError(f"Unsupported reranking method: {method}")
