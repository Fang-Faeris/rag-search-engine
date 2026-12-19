import argparse

from lib.search_utils import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LIMIT,
    DEFAULT_MAX_CHUNK_SIZE,
)
from lib.semantic_search import (
    chunk_command,
    embed_chunks_command,
    embed_query_command,
    embed_text_command,
    search_chunked_command,
    semantic_chunk_command,
    semantic_search_command,
    verify_embeddings_command,
    verify_model_command,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify that the embedding model is loaded")

    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Generate an embedding for a single text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text to embed")

    subparsers.add_parser(
        "verify-embeddings", help="Verify that the embeddings are loaded"
    )

    embed_query_parser = subparsers.add_parser(
        "embed-query", help="Convert search queries into vectors"
    )
    embed_query_parser.add_argument("query", type=str, help="Query to convert")

    search_parser = subparsers.add_parser(
        "search", help="Perform a semantic search and display the top-ranked results"
    )
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Limit the number of results returned",
    )

    chunk_parser = subparsers.add_parser(
        "chunk", help="Split text into fixed-sized chunks with optional overlap"
    )
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Number of words per chunk",
    )
    chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Number of words to overlap between chunks",
    )

    semantic_chunk_parser = subparsers.add_parser(
        "semantic-chunk",
        help="Split text into chunks while preserving sentence boundaries",
    )
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=DEFAULT_MAX_CHUNK_SIZE,
        help="Maximum number of sentences per chunk",
    )
    semantic_chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Number of overlapping sentences between chunks",
    )

    subparsers.add_parser(
        "embed-chunks",
        help="Generate embeddings for document chunks",
    )

    search_chunked_parser = subparsers.add_parser(
        "search-chunked",
        help="Perform a chunked semantic search and display ranked movies",
    )
    search_chunked_parser.add_argument(
        "query",
        type=str,
        help="Search query",
    )
    search_chunked_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Limit the number of results returned",
    )

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model_command()
        case "embed-text":
            embed_text_command(args.text)
        case "verify-embeddings":
            verify_embeddings_command()
        case "embed-query":
            embed_query_command(args.query)
        case "search":
            semantic_search_command(args.query, args.limit)
        case "chunk":
            chunk_command(args.text, args.chunk_size, args.overlap)
        case "semantic-chunk":
            semantic_chunk_command(args.text, args.max_chunk_size, args.overlap)
        case "embed-chunks":
            embed_chunks_command()
        case "search-chunked":
            search_chunked_command(args.query, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
