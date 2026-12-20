import argparse
import logging
from typing import get_args

from lib.hybrid_search import (
    normalize_command,
    rrf_search_command,
    weighted_search_command,
)
from lib.search_utils import (
    DEFAULT_ALPHA,
    DEFAULT_LIMIT,
    DEFAULT_RRF_K,
    EnhancementMethod,
    RerankMethod,
)


def main() -> None:
    """Parse and execute hybrid search commands."""
    logging.basicConfig(
        level=logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )

    logging.getLogger("lib.hybrid_search").setLevel(logging.DEBUG)

    parser = argparse.ArgumentParser(description="Hybrid Search CLI")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser(
        "normalize", help="Normalize scores using min-max normalization"
    )
    normalize_parser.add_argument(
        "scores",
        type=float,
        nargs="*",
        help="Scores to normalize",
    )

    weighted_search_parser = subparsers.add_parser(
        "weighted-search",
        help="Performs a keyword and semantic search and normalizes the results to weight together",
    )
    weighted_search_parser.add_argument("query", type=str, help="Text to search for")
    weighted_search_parser.add_argument(
        "--alpha", type=float, default=DEFAULT_ALPHA, help="Optional alpha parameter"
    )
    weighted_search_parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)

    rrf_search_parser = subparsers.add_parser(
        "rrf-search", help="Perform reciprocal rank fusion"
    )
    rrf_search_parser.add_argument("query", type=str, help="Text to search for")
    rrf_search_parser.add_argument(
        "-k",
        "--k",
        type=int,
        default=DEFAULT_RRF_K,
        help="Reciprocal rank fusion constant",
    )
    rrf_search_parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT, help="How many results to print"
    )
    rrf_search_parser.add_argument(
        "--enhance",
        type=str,
        choices=get_args(EnhancementMethod),
        help="Query enhancement method",
    )
    rrf_search_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=get_args(RerankMethod),
        help="Search result reranking method",
    )
    rrf_search_parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate search result relevance using an LLM",
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalize_command(args.scores)
        case "weighted-search":
            weighted_search_command(args.query, args.alpha, args.limit)
        case "rrf-search":
            rrf_search_command(
                args.query,
                args.k,
                args.limit,
                args.enhance,
                args.rerank_method,
                args.evaluate,
            )
        case _:
            # Display help when no command is provided.
            parser.print_help()


if __name__ == "__main__":
    main()
