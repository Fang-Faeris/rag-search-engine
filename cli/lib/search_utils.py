import json
import os

# Movie File Path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")

# Variables for the search functionality
DEFAULT_LIMIT = 5

def load_movies() -> list[dict]:
    """Load the movies from the JSON file."""
    with open(DATA_PATH, "r") as file:
        data = json.load(file)
    return data["movies"]