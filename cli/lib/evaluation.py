from .hybrid_search import HybridSearch
from .search_utils import (
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    load_golden_dataset,
    load_movies,
)


def precision_at_k(
    retrieved_docs: list[str],
    relevant_docs: list[str],
    k: int,
) -> float:
    """Calculate precision at k for retrieved documents."""
    if k <= 0:
        raise ValueError("Number of results must be greater than 0")

    set_relevant_docs = set(relevant_docs)
    relevant_count = 0

    for doc in retrieved_docs[:k]:
        if doc in set_relevant_docs:
            relevant_count += 1

    return relevant_count / k


def evaluation_command(limit: int = DEFAULT_LIMIT) -> None:
    """Evaluate search performance against the golden dataset."""
    if limit <= 0:
        raise ValueError("Limit must be greater than zero.")

    test_cases = load_golden_dataset()
    search_instance = HybridSearch(load_movies())

    print(f"k={limit}\n")

    for test_case in test_cases:
        query = test_case["query"]
        relevant_docs = test_case["relevant_docs"]

        results = search_instance.rrf_search(
            query,
            k=DEFAULT_RRF_K,
            limit=limit,
        )
        retrieved_docs = [movie["title"] for movie in results]
        precision = precision_at_k(
            retrieved_docs,
            relevant_docs,
            limit,
        )

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Retrieved: {', '.join(retrieved_docs)}")
        print(f"  - Relevant: {', '.join(relevant_docs)}")
        print()
