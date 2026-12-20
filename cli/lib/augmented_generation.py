from .hybrid_search import HybridSearch
from .llm_utils import generate_llm_response
from .search_utils import (
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    RAGResult,
    load_movies,
)


def generate_rag_response(
    query: str,
    limit: int = DEFAULT_LIMIT,
) -> RAGResult:
    """Generate a context-aware answer using retrieved documents."""
    search_instance = HybridSearch(load_movies())

    results = search_instance.rrf_search(
        query,
        k=DEFAULT_RRF_K,
        limit=limit,
    )

    docs = "\n\n".join(
        f"{i}. {movie['title']}\n{movie['description']}"
        for i, movie in enumerate(results, start=1)
    )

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


def rag_command(query: str) -> None:
    """Perform retrieval-augmented generation and display the results."""
    rag_result = generate_rag_response(query)

    print("Search Results:")
    for result in rag_result["results"]:
        print(f"- {result['title']}")

    print("\nRAG Response:")
    print(rag_result["response"])
