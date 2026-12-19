import argparse


def main() -> None:
    """Parse and execute hybrid search commands."""
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    parser.add_subparsers(dest="command", help="Available commands")

    args = parser.parse_args()

    match args.command:
        case _:
            # Display help when no command is provided.
            parser.print_help()


if __name__ == "__main__":
    main()
