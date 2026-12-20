import argparse

from lib.augmented_generation import (
    citations_command,
    question_command,
    rag_command,
    summarize_command,
)
from lib.search_utils import DEFAULT_LIMIT


def main() -> None:
    """Parse and execute retrieval-augmented generation commands."""
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")

    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
    )

    rag_parser = subparsers.add_parser(
        "rag",
        help="Perform RAG (search + generate answer)",
    )

    rag_parser.add_argument(
        "query",
        type=str,
        help="Search query for RAG",
    )

    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Summarize information from multiple search results",
    )

    summarize_parser.add_argument(
        "query",
        type=str,
        help="Search query for summarization",
    )

    summarize_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Number of search results to summarize",
    )

    citations_parser = subparsers.add_parser(
        "citations",
        help="Generate an answer with source citations",
    )

    citations_parser.add_argument(
        "query",
        type=str,
        help="Search query for citation-aware generation",
    )

    citations_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Number of search results to use as sources",
    )

    question_parser = subparsers.add_parser(
        "question",
        help="Answer a question using retrieved documents",
    )

    question_parser.add_argument(
        "question",
        type=str,
        help="Question to answer",
    )

    question_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Number of search results to use as context",
    )

    args = parser.parse_args()

    match args.command:
        case "rag":
            rag_command(args.query)
        case "summarize":
            summarize_command(args.query, args.limit)
        case "citations":
            citations_command(args.query, args.limit)
        case "question":
            question_command(args.question, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
