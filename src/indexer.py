import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from src.chunker import Chunk, chunk_paper
from src.config import COLLECTION, DENSE_SIZE, PAPERS_DIR, QDRANT_URL
from src.embeddings import embed_documents

client = QdrantClient(url=QDRANT_URL)


def create_collection() -> None:
    if client.collection_exists(COLLECTION):
        return

    client.create_collection(
        COLLECTION,
        vectors_config={
            "dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )


def index_paper(pdf_path: Path) -> int:
    chunks = chunk_paper(pdf_path)
    if not chunks:
        return 0

    vectors = embed_documents([c.text for c in chunks])
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.paper}-{i}")),
            vector=vec,
            payload=_payload(c),
        )
        for i, (c, vec) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(COLLECTION, points)
    return len(points)


def _payload(chunk: Chunk) -> dict:
    return {
        "paper": chunk.paper,
        "text": chunk.text,
        "page": chunk.blocks[0].page,
        "blocks": [{"page": b.page, "bbox": list(b.bbox)} for b in chunk.blocks],
    }


if __name__ == "__main__":
    create_collection()
    for pdf in sorted(PAPERS_DIR.glob("*.pdf")):
        print(f"{pdf.name}: {index_paper(pdf)} chunks")
    print(client.count(COLLECTION).count, "points in collection")