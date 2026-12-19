import math
import os
import pickle
import string
import sys
from collections import Counter, defaultdict

from nltk.stem import PorterStemmer

from .search_utils import (
    BM25_B,
    BM25_K1,
    CACHE_DIR,
    DEFAULT_LIMIT,
    DOC_LENGTHS_PATH,
    DOCMAP_PATH,
    INDEX_PATH,
    TERM_FREQ_PATH,
    Movie,
    SearchResult,
    load_movies,
    load_stopwords,
)

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
STEMMER = PorterStemmer()


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = defaultdict(set)
        self.document_map: dict[int, Movie] = {}
        self.term_frequencies: dict[int, Counter[str]] = defaultdict(Counter)
        self.doc_lengths: dict[int, int] = {}
        self.avg_doc_length: float = 0.0

    def _add_document(self, doc_id: int, text: str) -> None:
        """Add a document's tokens and statistics to the index."""
        tokens = tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)
        self.doc_lengths[doc_id] = len(tokens)

    def get_documents(self, term: str) -> list[int]:
        """Return sorted document IDs containing the given term."""
        return sorted(self.index.get(term, []))

    def build(self, documents: list[Movie] | None = None) -> None:
        """Build the inverted index from a collection of movies."""
        movies = load_movies() if documents is None else documents
        for movie in movies:
            doc_id = movie["id"]
            self.document_map[doc_id] = movie
            self._add_document(doc_id, f"{movie['title']} {movie['description']}")
        self.avg_doc_length = self._get_avg_doc_length()

    def save(self) -> None:
        """Persist the inverted index and document statistics to disk."""
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(INDEX_PATH, "wb") as file:
            pickle.dump(self.index, file)
        with open(DOCMAP_PATH, "wb") as file:
            pickle.dump(self.document_map, file)
        with open(TERM_FREQ_PATH, "wb") as file:
            pickle.dump(self.term_frequencies, file)
        with open(DOC_LENGTHS_PATH, "wb") as file:
            pickle.dump(self.doc_lengths, file)

    def load(self) -> None:
        """Load the cached inverted index and document statistics."""
        with open(INDEX_PATH, "rb") as file:
            self.index = pickle.load(file)
        with open(DOCMAP_PATH, "rb") as file:
            self.document_map = pickle.load(file)
        with open(TERM_FREQ_PATH, "rb") as file:
            self.term_frequencies = pickle.load(file)
        with open(DOC_LENGTHS_PATH, "rb") as file:
            self.doc_lengths = pickle.load(file)
        self.avg_doc_length = self._get_avg_doc_length()

    def get_tf(self, doc_id: int, term: str) -> int:
        """Return the frequency of a term in a document."""
        return self.term_frequencies.get(doc_id, {}).get(term, 0)

    def get_idf(self, term: str) -> float:
        """Calculate the inverse document frequency of a term."""
        doc_count = len(self.document_map)
        term_doc_count = len(self.index.get(term, set()))
        return math.log((doc_count + 1) / (term_doc_count + 1))

    def get_tfidf(self, doc_id: int, term: str) -> float:
        """Calculate the TF-IDF score of a term in a document."""
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf

    def get_bm25_idf(self, term: str) -> float:
        """Calculate the BM25 inverse document frequency of a term."""
        term_doc_count = len(self.index.get(term, set()))
        doc_count = len(self.document_map)
        return math.log((doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1)

    def get_bm25_tf(
        self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
    ) -> float:
        """Calculate the length-normalized BM25 term frequency."""
        tf = self.get_tf(doc_id, term)
        length_norm = 1.0
        if self.avg_doc_length > 0:
            length_norm = (
                1 - b + b * (self.doc_lengths.get(doc_id, 0) / self.avg_doc_length)
            )
        return (tf * (k1 + 1)) / (tf + k1 * length_norm) if tf > 0 else 0.0

    def _get_avg_doc_length(self) -> float:
        """Calculate the average document length in tokens."""
        total_length = sum(self.doc_lengths.values())
        return total_length / len(self.doc_lengths) if self.doc_lengths else 0.0

    def bm25(self, doc_id: int, term: str) -> float:
        """Calculate a document's BM25 score for a single term."""
        tf = self.get_bm25_tf(doc_id, term)
        idf = self.get_bm25_idf(term)
        return tf * idf

    def bm25_search(self, query: str, limit: int = DEFAULT_LIMIT) -> list[SearchResult]:
        """Rank matching documents using BM25 relevance scores."""
        query_tokens = tokenize_text(query)
        scores: dict[int, float] = defaultdict(float)

        for token in query_tokens:
            for doc_id in self.get_documents(token):
                scores[doc_id] += self.bm25(doc_id, token)

        ranked_movies = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [
            {
                **self.document_map[doc_id],
                "score": score,
            }
            for doc_id, score in ranked_movies[:limit]
        ]


def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()


def search_command(query: str, limit: int = DEFAULT_LIMIT) -> list[Movie]:
    try:
        index = InvertedIndex()
        index.load()
    except FileNotFoundError:
        print("Inverted index not found. Please run the 'build' command first.")
        sys.exit(1)
    query_tokens = tokenize_text(query)  # tokenize once, outside the loop
    seen_doc_ids: set[int] = set()
    results: list[Movie] = []
    for query_token in query_tokens:
        for doc_id in index.get_documents(query_token):
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            results.append(index.document_map[doc_id])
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


def tokenize_term(term: str) -> str:
    """Tokenize a single term."""
    tokens = tokenize_text(term)
    if len(tokens) != 1:
        raise ValueError(f"Expected a single token, but got {len(tokens)} tokens.")
    return tokens[0]


def tf_command(doc_id: int, term: str) -> int:
    """Get the term frequency of a specific term in a specific document."""
    token = tokenize_term(term)
    index = InvertedIndex()
    index.load()
    return index.get_tf(doc_id, token)


def idf_command(term: str) -> float:
    """Get the inverse document frequency of a specific term."""
    index = InvertedIndex()
    index.load()
    return index.get_idf(tokenize_term(term))


def tfidf_command(doc_id: int, term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_tfidf(doc_id, tokenize_term(term))


def bm25_idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_bm25_idf(tokenize_term(term))


def bm25_tf_command(
    doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_bm25_tf(doc_id, tokenize_term(term), k1, b)


def bm25_search_command(query: str, limit: int = DEFAULT_LIMIT) -> list[SearchResult]:
    index = InvertedIndex()
    index.load()
    return index.bm25_search(query, limit)
