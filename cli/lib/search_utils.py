import json
import os
from typing import TypedDict

class Movie(TypedDict):
    id: int
    title: str
    description: str

class SearchResult(TypedDict):
    id: int
    title: str
    description: str
    score: float


# Movie File Path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")

# Cache Directory and File Paths
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
INDEX_PATH = os.path.join(CACHE_DIR, "index.pkl")
DOCMAP_PATH = os.path.join(CACHE_DIR, "docmap.pkl")
TERM_FREQ_PATH = os.path.join(CACHE_DIR, "term_frequencies.pkl")
DOC_LENGTHS_PATH = os.path.join(CACHE_DIR, "doc_lengths.pkl")
MOVIE_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "movie_embeddings.npy")

# Constants
DEFAULT_LIMIT = 5
BM25_K1 = 1.5
BM25_B = 0.75
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 200
DEFAULT_CHUNK_OVERLAP = 0

def load_movies() -> list[Movie]:
    """Load the movies from the JSON file."""
    with open(DATA_PATH, "r") as file:
        data = json.load(file)
    return data["movies"]

def load_stopwords() -> list[str]:
    """Load the stopwords from the txt file."""
    with open(STOPWORDS_PATH, "r", encoding="utf-8") as file:
        stopwords = file.read().splitlines()
    return stopwords