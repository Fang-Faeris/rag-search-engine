import string

from nltk.stem import PorterStemmer

from .search_utils import DEFAULT_LIMIT, load_movies, load_stopwords

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
STEMMER = PorterStemmer()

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