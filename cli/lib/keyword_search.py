import os
import pickle
import string

from nltk.stem import PorterStemmer

from .search_utils import (
    CACHE_DIR,
    DEFAULT_LIMIT,
    DOCMAP_PATH,
    INDEX_PATH,
    load_movies,
    load_stopwords,
)

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
STEMMER = PorterStemmer()

class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}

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
            self.__add_document(doc_id, f"{movie["title"] } {movie["description"]}")

    def save(self, ) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(INDEX_PATH, "wb") as file:
            pickle.dump(self.index, file)
        with open(DOCMAP_PATH, "wb") as file:
            pickle.dump(self.docmap, file)

def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()

    docs = index.get_documents("merida")
    print(f"First document for token 'merida' = {docs[0]}")

def search_command(query: str, limit: int = DEFAULT_LIMIT) -> list[dict]:
    movies = load_movies()
    query_tokens = tokenize_text(query)  # tokenize once, outside the loop
    results = []
    for movie in movies:
        title_tokens = tokenize_text(movie["title"])
        if has_matching_token(query_tokens, title_tokens):
            results.append(movie)
            if len(results) >= limit:
                break
    return results


def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    """Check whether any token from the query matches any title token"""
    return any(q == t for q in query_tokens for t in title_tokens)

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