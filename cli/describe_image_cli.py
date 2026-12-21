import argparse

from lib.query_enhancement import describe_image_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Query Rewriting CLI")

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image file",
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Text query to rewrite based on the image",
    )

    args = parser.parse_args()

    describe_image_command(args.image, args.query)


if __name__ == "__main__":
    main()
