from collections.abc import Callable

from .hybrid_search import HybridSearch
from .llm_utils import generate_llm_response
from .search_utils import (
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    RAGResult,
    RRFSearchResult,
    load_movies,
)


def retrieve_documents(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> list[RRFSearchResult]:
    """Retrieve relevant documents using hybrid RRF search."""
    if limit <= 0:
        raise ValueError("Limit must be greater than zero.")

    search_instance = HybridSearch(load_movies())

    return search_instance.rrf_search(
        query,
        k=DEFAULT_RRF_K,
        limit=limit,
    )


def format_documents(
    results: list[RRFSearchResult],
) -> str:
    """Format retrieved documents for inclusion in an LLM prompt."""
    return "\n\n".join(
        f"[{i}] {movie['title']}\n{movie['description']}"
        for i, movie in enumerate(results, start=1)
    )


def build_rag_prompt(query: str, docs: str) -> str:
    """Build a prompt for retrieval-augmented generation."""
    return f"""You are a RAG agent for Webflyx, a movie streaming service.

Your task is to provide a natural-language answer to the user's query
based on documents retrieved during search.

Provide a comprehensive answer that addresses the user's query.
Ground your answer in the provided documents.
If the documents contain insufficient information, acknowledge that limitation.

Query: {query}

Documents:
{docs}

Answer:"""


def build_summary_prompt(query: str, docs: str) -> str:
    """Build a prompt for multi-document summarization."""
    return f"""Provide information useful to the query below by
synthesizing data from multiple search results in detail.

The goal is to provide comprehensive information so that users
know what their options are.

Your response should be information-dense and concise, with
several key pieces of information about the genre, plot, and
other relevant details of each movie.

This should be tailored to Webflyx users. Webflyx is a movie
streaming service.

Ground your summary in the provided documents.
Do not invent information that is not supported by them.

Query: {query}

Search results:
{docs}

Provide a comprehensive 3-4 sentence answer that combines
information from multiple sources:"""


def build_citations_prompt(query: str, docs: str) -> str:
    """Build a prompt for citation-aware answer generation."""
    return f"""Answer the query below and give information based on
the provided documents.

The answer should be tailored to users of Webflyx, a movie
streaming service.

If not enough information is available to provide a good answer,
say so, but give the best answer possible while citing the
sources available.

Query: {query}

Documents:
{docs}

Instructions:
- Provide a comprehensive answer that addresses the query.
- Cite sources in the format [1], [2], etc. when referencing information.
- Use the document numbers provided above.
- Only cite documents that support the associated information.
- Do not invent sources or citation numbers.
- If sources disagree, mention the different viewpoints.
- If the answer isn't in the provided documents, say
  "I don't have enough information".
- Be direct and informative.

Answer:"""


def build_question_prompt(question: str, docs: str) -> str:
    """Build a prompt for conversational question answering."""
    return f"""Answer the user's question based on the provided
movies that are available on Webflyx, a streaming service.

Question: {question}

Documents:
{docs}

Instructions:
- Answer questions directly and concisely.
- Be casual and conversational.
- Avoid exaggerated or overly promotional language.
- Talk like a normal person would in a chat conversation.
- Ground your answer in the provided documents.
- If the documents contain insufficient information,
  acknowledge that limitation.

Answer:"""


def generate_response(
    query: str,
    prompt_builder: Callable[[str, str], str],
    limit: int = DEFAULT_LIMIT,
) -> RAGResult:
    """Generate an LLM response using retrieved documents."""
    results = retrieve_documents(query, limit)
    docs = format_documents(results)

    prompt = prompt_builder(query, docs)
    response = generate_llm_response(prompt)

    return {
        "results": results,
        "response": response,
    }


def display_generated_response(
    result: RAGResult,
    heading: str,
) -> None:
    """Display retrieved documents and the generated response."""
    print("Search Results:")

    for movie in result["results"]:
        print(f"- {movie['title']}")

    print(f"\n{heading}:")
    print(result["response"])


def generation_command(
    query: str,
    prompt_builder: Callable[[str, str], str],
    heading: str,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Generate and display a response using the specified prompt."""
    result = generate_response(query, prompt_builder, limit)

    display_generated_response(result, heading)


def rag_command(query: str) -> None:
    """Perform retrieval-augmented generation."""
    generation_command(
        query,
        build_rag_prompt,
        "RAG Response",
    )


def summarize_command(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Summarize retrieved documents."""
    generation_command(
        query,
        build_summary_prompt,
        "LLM Summary",
        limit,
    )


def citations_command(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Generate an answer with source citations."""
    generation_command(
        query,
        build_citations_prompt,
        "LLM Answer",
        limit,
    )


def question_command(
    question: str,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Generate a conversational answer to a question."""
    generation_command(
        question,
        build_question_prompt,
        "Answer",
        limit,
    )
