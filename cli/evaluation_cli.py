import argparse

from lib.evaluation import evaluation_command
from lib.search_utils import DEFAULT_LIMIT


def main() -> None:
    """Parse and execute search evaluation."""
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()

    evaluation_command(args.limit)


if __name__ == "__main__":
    main()
