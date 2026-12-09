"""Local BGE embeddings (same model for every system under evaluation)."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from backend.config import settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def count_tokens(text: str) -> int:
    return len(_model().tokenizer.encode(text, add_special_tokens=False))


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    v = _model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    assert v.shape[1] == settings.embedding_dim, f"embedding dim {v.shape[1]} != {settings.embedding_dim}"
    return v.tolist()


def embed_query(text: str) -> list[float]:
    return _model().encode([QUERY_PREFIX + text], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
