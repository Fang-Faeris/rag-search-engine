import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from .search_utils import DEFAULT_LLM_MODEL, OPENROUTER_BASE_URL


def create_llm_client() -> OpenAI:
    """Create an authenticated OpenRouter API client."""
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
    )


def generate_llm_response(
    prompt: str,
    model: str = DEFAULT_LLM_MODEL,
) -> str:
    """Generate and return a text response from the LLM."""
    client = create_llm_client()

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": prompt,
        },
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    content = response.choices[0].message.content

    if not content or not content.strip():
        raise EmptyLLMResponseError("LLM response contains no text")

    return content.strip()


class EmptyLLMResponseError(RuntimeError):
    """Indicate that an LLM returned no usable text."""
