from .search_utils import load_movies

def search_command(query: str, limit: int = 5):
    movies = load_movies()
    # convert the query to lowercase for case-insensitive search
    query = query.lower()
    results = []
    #Iterate through the movies and check if the query is in the title
    for movie in movies:
        if query in movie["title"].lower():
            results.append(movie)
        if len(results) >= limit:
            break
    
    return results