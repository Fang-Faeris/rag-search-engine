import argparse

from lib.semantic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    DEFAULT_LIMIT,
    semantic_search,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify that the embedding model is loaded")

    single_embed_text_parser = subparsers.add_parser("embed-text", help="Generate an embedding for a single text")
    single_embed_text_parser.add_argument("text", type=str, help="Text to embed")

    subparsers.add_parser("verify-embeddings", help="Verify that the embeddings are loaded")

    embed_query_parser = subparsers.add_parser("embed-query", help="Convert search queries into vecotrs")
    embed_query_parser.add_argument("query", type=str, help="Query to convert")

    search_parser = subparsers.add_parser("search", help="Perform a semantic search and display the top-ranked results.")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Limit the number of results returned")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case "embed-query":
            embed_query_text(args.query)
        case "search":
            semantic_search(args.query, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()