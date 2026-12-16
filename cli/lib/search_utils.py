import json
import os
from typing import TypedDict

class Movie(TypedDict):
    id: int
    title: str
    description: str

# Movie File Path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")

CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
INDEX_PATH = os.path.join(CACHE_DIR, "index.pkl")
DOCMAP_PATH = os.path.join(CACHE_DIR, "docmap.pkl")
TERM_FREQ_PATH = os.path.join(CACHE_DIR, "term_frequencies.pkl")

# Variables for the search functionality
DEFAULT_LIMIT = 5

def load_movies() -> list[dict]:
    """Load the movies from the JSON file."""
    with open(DATA_PATH, "r") as file:
        data = json.load(file)
    return data["movies"]

def load_stopwords() -> list[str]:
    """Load the stopwords from the txt file."""
    with open(STOPWORDS_PATH, "r", encoding="utf-8") as file:
        stopwords = file.read().splitlines()
    return stopwords