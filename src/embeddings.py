from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from src.config import DENSE_MODEL, SPARSE_MODEL

_dense = TextEmbedding(DENSE_MODEL)
_sparse = SparseTextEmbedding(SPARSE_MODEL)


def embed_documents(texts: list[str]) -> list[dict]:
    dense_vecs = list(_dense.embed(texts))
    sparse_vecs = list(_sparse.embed(texts))
    return [_to_vector(d, s) for d, s in zip(dense_vecs, sparse_vecs)]


def embed_query(text: str) -> dict:
    dense_vec = next(iter(_dense.query_embed(text)))
    sparse_vec = next(iter(_sparse.query_embed(text)))
    return _to_vector(dense_vec, sparse_vec)


def _to_vector(dense, sparse) -> dict:
    return {
        "dense": dense.tolist(),
        "sparse": models.SparseVector(
            indices=sparse.indices.tolist(), values=sparse.values.tolist()
        ),
    }


def embed_dense(text: str) -> list[float]:
    return next(iter(_dense.query_embed(text))).tolist()
