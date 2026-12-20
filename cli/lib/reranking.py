import json
from time import sleep

from sentence_transformers import CrossEncoder

from .llm_utils import generate_llm_response
from .search_utils import (
    DEFAULT_CROSS_ENCODER_MODEL,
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


def rerank_batch(
    query: str,
    results: list[RRFSearchResult],
) -> list[RerankedSearchResult]:
    """Rerank search results using a single LLM request."""
    if not results:
        return []

    movie_list_str = "\n".join(
        f"ID: {movie['id']} - {movie['title']}: {movie['description']}"
        for movie in results
    )

    prompt = f"""Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
{movie_list_str}

Return the movie IDs in order of relevance, best match first.
Include every provided movie ID exactly once.
Do not include IDs that were not provided.

Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown.
Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]

Ranking:"""

    response = generate_llm_response(prompt)
    ranked_ids = json.loads(response)

    if not isinstance(ranked_ids, list) or not all(
        type(movie_id) is int for movie_id in ranked_ids
    ):
        raise ValueError("Expected a JSON array of movie IDs.")

    expected_ids = {movie["id"] for movie in results}

    # Remove unknown and duplicate IDs while preserving ranking order.
    ranked_ids = list(
        dict.fromkeys(movie_id for movie_id in ranked_ids if movie_id in expected_ids)
    )

    # Append omitted movies in their original RRF order.
    ranked_ids.extend(movie["id"] for movie in results if movie["id"] not in ranked_ids)

    movie_ranks = {movie_id: rank for rank, movie_id in enumerate(ranked_ids, start=1)}

    reranked_results: list[RerankedSearchResult] = []

    for movie in results:
        reranked_results.append(
            {
                **movie,
                "rerank_rank": movie_ranks[movie["id"]],
            }
        )

    return sorted(
        reranked_results,
        key=lambda result: result["rerank_rank"],
    )


def rerank_cross_encoder(
    query: str,
    results: list[RRFSearchResult],
) -> list[RerankedSearchResult]:
    """Rerank search results using a cross-encoder model."""
    if not results:
        return []

    pairs = [[query, f"{movie['title']} - {movie['description']}"] for movie in results]

    cross_encoder = CrossEncoder(DEFAULT_CROSS_ENCODER_MODEL)

    scores = cross_encoder.predict(pairs)

    reranked_results: list[RerankedSearchResult] = []

    for movie, score in zip(results, scores, strict=True):
        reranked_results.append(
            {
                **movie,
                "cross_encoder_score": float(score),
            }
        )

    return sorted(
        reranked_results,
        key=lambda result: result["cross_encoder_score"],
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
        case "batch":
            return rerank_batch(query, results)
        case "cross_encoder":
            return rerank_cross_encoder(query, results)
        case _:
            raise ValueError(f"Unsupported reranking method: {method}")
