from .search_utils import load_movies, DEFAULT_LIMIT
import string

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)

def search_command(query: str, limit: int = DEFAULT_LIMIT):
    movies = load_movies()
    """convert the query to lowercase for case-insensitive search"""
    preprocessed_query = preprocess_text(query)
    results = []
    """Iterate through the movies and check if the query is in the title"""
    for movie in movies:
        if preprocessed_query in preprocess_text(movie["title"]):
            results.append(movie)
            if len(results) >= limit:
                break
    return results

def preprocess_text(text: str) -> str:
    """Preprocess the text by converting it to lowercase and removing punctuation"""
    text = text.lower()
    text = text.translate(PUNCTUATION_TABLE)
    return text