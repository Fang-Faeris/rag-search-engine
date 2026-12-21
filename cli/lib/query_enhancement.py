import base64
import mimetypes

from openai.types.chat import ChatCompletionMessageParam

from .llm_utils import EmptyLLMResponseError, create_llm_client, generate_llm_response
from .search_utils import DEFAULT_LLM_MODEL, EnhancementMethod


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


def rewrite_image_query(
    image_path: str,
    query: str,
) -> tuple[str, int | None]:
    """Rewrite a search query using visual and textual information."""
    data_url = encode_image(image_path)
    prompt = build_image_rewrite_prompt()

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                },
                {"type": "text", "text": query.strip()},
            ],
        }
    ]

    client = create_llm_client()

    response = client.chat.completions.create(
        model=DEFAULT_LLM_MODEL,
        messages=messages,
    )

    content = response.choices[0].message.content

    if not content or not content.strip():
        raise RuntimeError("No text in API response")

    total_tokens = response.usage.total_tokens if response.usage is not None else None

    return content.strip(), total_tokens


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


def build_image_rewrite_prompt() -> str:
    """Build the prompt for multimodal query rewriting."""
    return """Given the included image and text query, rewrite the text
query to improve search results from a movie database.

Make sure to:
- Synthesize visual and textual information.
- Focus on movie-specific details (actors, scenes, style, etc.).
- Return only the rewritten query, without any additional commentary."""


def encode_image(image_path: str) -> str:
    """Encode an image file as a base64 data URL."""
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"

    with open(image_path, "rb") as file:
        image = file.read()

    encoded_image = base64.b64encode(image).decode("utf-8")

    return f"data:{mime};base64,{encoded_image}"


def describe_image_command(
    image_path: str,
    query: str,
) -> None:
    """Rewrite an image-based query and display the results."""
    rewritten_query, total_tokens = rewrite_image_query(
        image_path,
        query,
    )

    print(f"Rewritten query: {rewritten_query}")

    if total_tokens is not None:
        print(f"Total tokens:    {total_tokens}")
