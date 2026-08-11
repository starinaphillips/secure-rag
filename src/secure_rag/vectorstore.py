from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams


@dataclass
class SearchResult:
    text: str
    source: str
    chunk_id: int
    score: float


class VectorStore:
    def __init__(self, path: str, collection_name: str):
        self.client = QdrantClient(path=path)
        self.collection_name = collection_name

    def create_collection(self, dimension: int) -> None:
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )

    def upsert(self, ids: list[int], vectors: list[list[float]], payloads: list[dict]) -> None:
        points = [
            PointStruct(id=idx, vector=vector, payload=payload)
            for idx, vector, payload in zip(ids, vectors, payloads)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]:
        hits = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
        ).points
        return [
            SearchResult(
                text=hit.payload["text"],
                source=hit.payload["source"],
                chunk_id=hit.payload["chunk_id"],
                score=hit.score,
            )
            for hit in hits
        ]

    def close(self) -> None:
        self.client.close()
