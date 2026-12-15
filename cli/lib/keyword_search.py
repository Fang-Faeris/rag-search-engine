from .search_utils import load_movies

def search_command(query: str, limit: int = 5):
    movies = load_movies()
    results = []
    for movie in movies:
        if query in movie["title"]:
            results.append(movie)
        if len(results) >= limit:
            break
    
    return results