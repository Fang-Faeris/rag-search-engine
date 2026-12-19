from .llm_utils import EmptyLLMResponseError, generate_llm_response
from .search_utils import EnhancementMethod


def correct_spelling(query: str) -> str:
    """Correct spelling errors while preserving the original query."""
    prompt = f"""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""

    try:
        corrected_query = generate_llm_response(prompt)
    except EmptyLLMResponseError:
        return query

    corrected_query = corrected_query.removeprefix('"').removesuffix('"').strip()

    return corrected_query if corrected_query else query


def enhance_query(
    query: str,
    method: EnhancementMethod | None = None,
) -> str:
    """Apply the requested query enhancement method."""
    match method:
        case "spell":
            return correct_spelling(query)
        case _:
            return query
