import json

def load_movies():
    ###Load the movies from the JSON file
    with open("data/movies.json", "r") as file:
        data = json.load(file)

    return data["movies"]