from .hybrid_search import HybridSearch
from .search_utils import (
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    EvaluationResult,
    load_golden_dataset,
    load_movies,
)


def relevant_count(
    retrieved_docs: list[str],
    relevant_docs: set[str],
    k: int,
) -> int:
    """Count relevant documents retrieved within the top k results."""
    if k <= 0:
        raise ValueError("Number of results must be greater than 0")

    return len(relevant_docs.intersection(retrieved_docs[:k]))


def precision_at_k(
    retrieved_docs: list[str],
    relevant_docs: set[str],
    k: int,
) -> float:
    """Calculate precision at k for retrieved documents."""
    return relevant_count(retrieved_docs, relevant_docs, k) / k


def recall_at_k(
    retrieved_docs: list[str],
    relevant_docs: set[str],
    k: int,
) -> float:
    """Calculate recall at k for retrieved documents."""
    count = relevant_count(retrieved_docs, relevant_docs, k)
    total_relevant = len(relevant_docs)

    if total_relevant == 0:
        return 0.0

    return count / total_relevant


def f1_score(
    precision: float,
    recall: float,
) -> float:
    """Calculate the harmonic mean of precision and recall."""
    if precision == 0 or recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def evaluate_search(
    limit: int = DEFAULT_LIMIT,
) -> list[EvaluationResult]:
    """Evaluate search performance against the golden dataset."""
    if limit <= 0:
        raise ValueError("Limit must be greater than zero.")

    test_cases = load_golden_dataset()
    search_instance = HybridSearch(load_movies())

    evaluation_results: list[EvaluationResult] = []

    for test_case in test_cases:
        query = test_case["query"]
        relevant_docs = set(test_case["relevant_docs"])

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

        recall = recall_at_k(
            retrieved_docs,
            relevant_docs,
            limit,
        )

        f1 = f1_score(precision, recall)

        evaluation_results.append(
            {
                "query": query,
                "retrieved_docs": retrieved_docs,
                "relevant_docs": test_case["relevant_docs"],
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
        )

    return evaluation_results


def evaluation_command(limit: int = DEFAULT_LIMIT) -> None:
    """Run search evaluation and display the results."""
    evaluation_results = evaluate_search(limit)

    print(f"k={limit}\n")

    for result in evaluation_results:
        print(f"- Query: {result['query']}")
        print(f"  - Precision@{limit}: {result['precision']:.4f}")
        print(f"  - Recall@{limit}: {result['recall']:.4f}")
        print(f"  - F1 Score: {result['f1_score']:.4f}")
        print(f"  - Retrieved: {', '.join(result['retrieved_docs'])}")
        print(f"  - Relevant: {', '.join(result['relevant_docs'])}")
        print()
