from .hybrid_search import HybridSearch
from .llm_utils import generate_llm_response
from .search_utils import (
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    RAGResult,
    RRFSearchResult,
    load_movies,
)


def generate_rag_response(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> RAGResult:
    """Generate a context-aware answer using retrieved documents."""
    results = retrieve_documents(query, limit)
    docs = format_documents(results)

    prompt = f"""You are a RAG agent for Webflyx, a movie streaming service.

Your task is to provide a natural-language answer to the user's query
based on documents retrieved during search.

Provide a comprehensive answer that addresses the user's query.
Ground your answer in the provided documents.
If the documents contain insufficient information, acknowledge that limitation.

Query: {query}

Documents:
{docs}

Answer:"""

    response = generate_llm_response(prompt)

    return {
        "results": results,
        "response": response,
    }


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


def generate_summary(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> RAGResult:
    """Synthesize information from multiple retrieved documents."""
    results = retrieve_documents(query, limit)
    docs = format_documents(results)

    prompt = f"""Provide information useful to the query below by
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

    response = generate_llm_response(prompt)

    return {
        "results": results,
        "response": response,
    }


def generate_cited_response(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> RAGResult:
    """Generate an answer with citations to retrieved documents."""
    results = retrieve_documents(query, limit)
    docs = format_documents(results)

    prompt = f"""Answer the query below and give information based on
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


def rag_command(query: str) -> None:
    """Perform retrieval-augmented generation and display the results."""
    rag_result = generate_rag_response(query)

    display_generated_response(rag_result, "RAG Response")


def summarize_command(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Summarize retrieved documents and display the results."""
    summary_result = generate_summary(query, limit)

    display_generated_response(summary_result, "LLM Summary")


def citations_command(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> None:
    """Generate and display an answer with source citations."""
    cited_result = generate_cited_response(query, limit)

    display_generated_response(cited_result, "LLM Answer")
