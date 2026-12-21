from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import DEFAULT_CLIP_MODEL_NAME, EmbeddingArray


class MultimodalSearch:
    """Perform multimodal search using CLIP embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_MODEL_NAME,
    ) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_image(self, image_path: str) -> EmbeddingArray:
        """Generate an embedding for an image."""
        with Image.open(image_path) as image:
            embeddings = self.model.encode([image])
        return embeddings[0]


def verify_image_embedding(image_path: str) -> None:
    """Generate an image embedding and display its dimensions."""
    search_instance = MultimodalSearch()
    embedding = search_instance.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")
