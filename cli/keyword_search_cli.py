import argparse

from lib.keyword_search import search_command, build_command, InvertedIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Build the inverted index")

    args = parser.parse_args()

    match args.command:
        case "search":
            """print the search query here"""
            print(f"Searching for: {args.query}")
            results = search_command(args.query)
            for i, movie in enumerate(results, start=1):
                print(f"{i}. {movie["title"]}")
        case "build":
            build_command()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()