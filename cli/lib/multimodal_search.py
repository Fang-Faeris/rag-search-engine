from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import (
    DEFAULT_CLIP_MODEL_NAME,
    DEFAULT_LIMIT,
    EmbeddingArray,
    Movie,
    SearchResult,
    load_movies,
)
from .semantic_search import cosine_similarity


class MultimodalSearch:
    """Perform multimodal search using CLIP embeddings."""

    def __init__(
        self,
        documents: list[Movie],
        model_name: str = DEFAULT_CLIP_MODEL_NAME,
    ) -> None:
        self.model = SentenceTransformer(model_name)
        self.documents = documents

        self.texts = [
            f"{movie['title']}: {movie['description']}" for movie in documents
        ]

        self.text_embeddings = self.model.encode(
            self.texts,
            show_progress_bar=True,
        )

    def embed_image(self, image_path: str) -> EmbeddingArray:
        """Generate an embedding for an image."""
        with Image.open(image_path) as image:
            return self.model.encode([image.convert("RGB")])[0]

    def search_with_image(
        self,
        image_path: str,
        limit: int = DEFAULT_LIMIT,
    ) -> list[SearchResult]:
        """Search movie documents using an image embedding."""
        if limit < 0:
            raise ValueError("Limit cannot be negative.")

        if limit == 0:
            return []

        image_embedding = self.embed_image(image_path)
        results: list[SearchResult] = []

        for movie, text_embedding in zip(
            self.documents,
            self.text_embeddings,
            strict=True,
        ):
            score = cosine_similarity(image_embedding, text_embedding)

            results.append(
                {
                    **movie,
                    "score": score,
                }
            )

        results.sort(
            key=lambda result: result["score"],
            reverse=True,
        )

        return results[:limit]


def verify_image_embedding(image_path: str) -> None:
    """Generate an image embedding and display its dimensions."""
    search_instance = MultimodalSearch([])
    embedding = search_instance.embed_image(image_path)

    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search_command(
    image_path: str,
) -> list[SearchResult]:
    """Search the movie dataset using an image."""
    search_instance = MultimodalSearch(load_movies())

    return search_instance.search_with_image(image_path)
