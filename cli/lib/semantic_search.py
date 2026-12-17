from typing import Any

from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from .search_utils import DEFAULT_MODEL_NAME

EmbeddingArray = NDArray[Any]

class SemanticSearch:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name)

    def generate_embedding(self, text: str) -> EmbeddingArray:
        """Generate a numerical embedding for a single text input."""
        if not text.strip():
            raise ValueError("cannot generate embedding for empty text")
        return self.model.encode([text])[0]


def verify_model() -> None:
    """Veryify that the semantic search model loads correctly."""
    search_instance = SemanticSearch()
    print(f"Model loaded: {search_instance.model}")
    print(f"Max sequence length: {search_instance.model.max_seq_length}")


def embed_text(text: str) -> None:
    """Generate a text embedding and display its dimensions."""
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")