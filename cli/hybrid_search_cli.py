import argparse

from lib.hybrid_search import (
    normalize_command,
)


def main() -> None:
    """Parse and execute hybrid search commands."""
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

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalize_command(args.scores)
        case _:
            # Display help when no command is provided.
            parser.print_help()


if __name__ == "__main__":
    main()
