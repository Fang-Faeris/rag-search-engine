import json
import os
from typing import Any, Literal, NotRequired, TypedDict

from numpy.typing import NDArray

EmbeddingArray = NDArray[Any]


class Movie(TypedDict):
    id: int
    title: str
    description: str


class SearchResult(Movie):
    score: float


class HybridSearchResult(SearchResult):
    bm25_score: float
    semantic_score: float


class RRFSearchResult(SearchResult):
    bm25_rank: int | None
    semantic_rank: int | None


class ChunkMetadata(TypedDict):
    movie_idx: int
    chunk_idx: int
    total_chunks: int


class ChunkScore(TypedDict):
    chunk_idx: int
    movie_idx: int
    score: float


class RerankedSearchResult(RRFSearchResult):
    rerank_score: NotRequired[float]
    rerank_rank: NotRequired[int]
    cross_encoder_score: NotRequired[float]


class EvaluationTestCase(TypedDict):
    query: str
    relevant_docs: list[str]


class EvaluationResult(TypedDict):
    query: str
    retrieved_docs: list[str]
    relevant_docs: list[str]
    precision: float
    recall: float
    f1_score: float


class RAGResult(TypedDict):
    results: list[RRFSearchResult]
    response: str


EnhancementMethod = Literal["spell", "rewrite", "expand"]
RerankMethod = Literal["individual", "batch", "cross_encoder"]


# Data Directory and File Paths
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")
GOLDEN_DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "golden_dataset.json")

# Cache Directory and File Paths
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
INDEX_PATH = os.path.join(CACHE_DIR, "index.pkl")
DOCMAP_PATH = os.path.join(CACHE_DIR, "docmap.pkl")
TERM_FREQ_PATH = os.path.join(CACHE_DIR, "term_frequencies.pkl")
DOC_LENGTHS_PATH = os.path.join(CACHE_DIR, "doc_lengths.pkl")
MOVIE_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "movie_embeddings.npy")
CHUNK_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "chunk_embeddings.npy")
CHUNK_METADATA_PATH = os.path.join(CACHE_DIR, "chunk_metadata.json")


# BM25 Constants
BM25_K1 = 1.5
BM25_B = 0.75

# Embedding Constants
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

# Chunking Constants
DEFAULT_CHUNK_SIZE = 200
DEFAULT_CHUNK_OVERLAP = 0
DEFAULT_MAX_CHUNK_SIZE = 4

# Chunk Embedding Constants
EMBEDDING_CHUNK_SIZE = 4
EMBEDDING_CHUNK_OVERLAP = 1

# Search Constants
DEFAULT_LIMIT = 5
DEFAULT_CHUNK_SEARCH_LIMIT = 10

# Hybrid Search Constants
DEFAULT_ALPHA = 0.5
DEFAULT_RRF_K = 60
DEFAULT_RRF_SEARCH_LIMIT = 10
HYBRID_CANDIDATE_MULTIPLIER = 500

# LLM Constants
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "openrouter/free"
DEFAULT_CLIP_MODEL_NAME = "clip-ViT-B-32"

# Reranking Constants
RERANK_CANDIDATE_MULTIPLIER = 5
RERANK_REQUEST_DELAY = 3
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"


def load_movies() -> list[Movie]:
    """Load the movies from the JSON file."""
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data["movies"]


def load_stopwords() -> list[str]:
    """Load stopwords from the text file."""
    with open(STOPWORDS_PATH, "r", encoding="utf-8") as file:
        return file.read().splitlines()


def load_golden_dataset() -> list[EvaluationTestCase]:
    """Load evaluation test cases from the golden dataset."""
    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["test_cases"]
