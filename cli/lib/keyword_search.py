import os
import pickle
import string
from collections import defaultdict

from nltk.stem import PorterStemmer

from .search_utils import (
    CACHE_DIR,
    DEFAULT_LIMIT,
    DOCMAP_PATH,
    INDEX_PATH,
    Movie,
    load_movies,
    load_stopwords,
)

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
STEMMER = PorterStemmer()

class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict(set)
        self.docmap: dict[int, Movie] = {}

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)

    def get_documents(self, term: str) -> list[int]:
        return sorted(self.index.get(term, []))

    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{movie['title']} {movie['description']}")

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(INDEX_PATH, "wb") as file:
            pickle.dump(self.index, file)
        with open(DOCMAP_PATH, "wb") as file:
            pickle.dump(self.docmap, file)

    def load(self) -> None:
        with open(INDEX_PATH, "rb") as file:
            self.index = pickle.load(file)
        with open(DOCMAP_PATH, "rb") as file:
            self.docmap = pickle.load(file)

def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()

def search_command(query: str, limit: int = DEFAULT_LIMIT) -> list[dict]:
    try:
        index = InvertedIndex()
        index.load()
    except FileNotFoundError:
        print("Inverted index not found. Please run the 'build' command first.")
        sys.exit(1)
    query_tokens = tokenize_text(query)  # tokenize once, outside the loop
    seen, results = set(), []
    for query_token in query_tokens:
        for doc_id in index.get_documents(query_token):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            results.append(index.docmap[doc_id])
            if len(results) >= limit:
                return results
    return results

def preprocess_text(text: str) -> str:
    """Preprocess the text by converting it to lowercase and removing punctuation"""
    text = text.lower()
    text = text.translate(PUNCTUATION_TABLE)
    return text

STOPWORDS = {preprocess_text(word) for word in load_stopwords()}

def tokenize_text(text: str) -> list[str]:
    """Normalize, tokenize, remove stopwords, and stem text."""
    preprocessed_text = preprocess_text(text)
    tokens = preprocessed_text.split()
    filtered_tokens = [token for token in tokens if token not in STOPWORDS]
    stemmed_tokens = [STEMMER.stem(token) for token in filtered_tokens]
    return stemmed_tokens