import string

from .search_utils import DEFAULT_LIMIT, load_movies

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)

def search_command(query: str, limit: int = DEFAULT_LIMIT) -> list[dict]:
    movies = load_movies()
    """convert the query to lowercase for case-insensitive search"""
    query_tokens = tokenize_text(query)
    results = []
    """Iterate through the movies and check if the query is in the title"""
    for movie in movies:
        title_tokens = tokenize_text(movie["title"])
        if any(
            query_token in title_token 
            for query_token in query_tokens 
            for title_token in title_tokens
        ):
            results.append(movie)
            if len(results) >= limit:
                break
    return results

def preprocess_text(text: str) -> str:
    """Preprocess the text by converting it to lowercase and removing punctuation"""
    text = text.lower()
    text = text.translate(PUNCTUATION_TABLE)
    return text

def tokenize_text(text: str) -> list[str]:
    """Tokenize the text into words"""
    return preprocess_text(text).split()