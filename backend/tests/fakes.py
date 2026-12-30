"""A fake embedder, so tests download nothing. Texts get the vector you set, or one built
from their words."""

import zlib

from langchain_core.embeddings import Embeddings


def vector(*values: float) -> list[float]:
    """A 384-number vector that starts with these values."""
    return [*values, *[0.0] * (384 - len(values))]


class FakeEmbedder(Embeddings):
    def __init__(self, fixed: dict[str, list[float]] | None = None) -> None:
        self.fixed = fixed or {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if text in self.fixed:
            return self.fixed[text]
        values = [0.0] * 384
        for word in text.lower().split():
            values[zlib.crc32(word.encode()) % 384] += 1.0
        return values if any(values) else vector(1.0)
