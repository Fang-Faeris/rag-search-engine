from .llm_utils import EmptyLLMResponseError, generate_llm_response
from .search_utils import EnhancementMethod


def enhance_query(
    query: str,
    method: EnhancementMethod | None = None,
) -> str:
    """Apply the requested query enhancement method."""
    match method:
        case "spell":
            return correct_spelling(query)
        case "rewrite":
            return rewrite_query(query)
        case "expand":
            return expand_query(query)
        case _:
            return query


def _generate_enhanced_query(query: str, prompt: str) -> str:
    """Generate an enhanced query, falling back to the original if empty."""
    try:
        enhanced_query = generate_llm_response(prompt)
    except EmptyLLMResponseError:
        return query

    enhanced_query = enhanced_query.removeprefix('"').removesuffix('"').strip()

    return enhanced_query if enhanced_query else query


def correct_spelling(query: str) -> str:
    """Correct spelling errors while preserving the original query."""
    prompt = f"""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""
    return _generate_enhanced_query(query, prompt)


def rewrite_query(query: str) -> str:
    """Rewrite vague movie queries into concise, searchable terms."""
    prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""

    return _generate_enhanced_query(query, prompt)


def expand_query(query: str) -> str:
    """Expand a movie search query with relevant terms and synonyms."""
    prompt = f"""Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Do not repeat terms from the original query.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "horror grizzly terrifying film"
- "action movie with bear" -> "thriller chase fight adventure"
- "comedy with bear" -> "funny humor lighthearted"

User query: "{query}"
"""

    additional_terms = _generate_enhanced_query(query, prompt)

    if additional_terms == query:
        return query

    return f"{query} {additional_terms}"
