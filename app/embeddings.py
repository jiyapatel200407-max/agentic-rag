"""Embedding function used by Chroma for both project documents and memories."""
import hashlib
import math
import re

from chromadb import EmbeddingFunction, Documents, Embeddings

from app import config


class HashEmbedding(EmbeddingFunction):
    """Bag-of-words hashing embedding. No downloads; only for tests and CI.
    (Real runs use Chroma's default all-MiniLM-L6-v2 model.)"""

    DIM = 512

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            vec = [0.0] * self.DIM
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % self.DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    @staticmethod
    def name() -> str:
        return "hash-bow"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedding()


def get_embedding_function():
    if config.EMBEDDINGS == "hash":
        return HashEmbedding()
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()
