import json

from .llm_utils import generate_llm_response
from .search_utils import RerankedSearchResult, RRFSearchResult


def evaluate_results(
    query: str,
    results: list[RRFSearchResult] | list[RerankedSearchResult],
) -> list[int]:
    """Evaluate search result relevance using an LLM."""
    if not results:
        return []

    formatted_results = "\n".join(
        f"{i}. {movie['title']} - {movie['description']}"
        for i, movie in enumerate(results, start=1)
    )

    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{formatted_results}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return exactly one score for each provided document.
Return the scores in the same order as the documents.

Return ONLY a valid JSON list of integers.
Do not include Markdown or explanatory text.

For example:
[2, 0, 3, 2, 0, 1]"""

    response = generate_llm_response(prompt)
    scores = json.loads(response)

    if (
        not isinstance(scores, list)
        or not all(type(score) is int and 0 <= score <= 3 for score in scores)
        or len(scores) != len(results)
    ):
        raise ValueError("Expected score of 0-3 for all results")

    return scores
