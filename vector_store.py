# vector_store.py
from typing import List, Dict, Any
import os

class VectorStore:
    def upsert(self, ids: List[str], vectors: List[List[float]], metadatas: List[Dict[str, Any]]) -> None:
        raise NotImplementedError()

    def query(self, vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError()

# Pinecone
class PineconeStore(VectorStore):
    def _init_(self, index_name: str = "rag-index", dim: int = 1536):
        import pinecone, os
        api_key = os.getenv("PINECONE_API_KEY")
        env = os.getenv("PINECONE_ENV")
        if not api_key:
            raise EnvironmentError("PINECONE_API_KEY not set")
        pinecone.init(api_key=api_key, environment=env)
        self.index_name = index_name
        if index_name not in pinecone.list_indexes():
            pinecone.create_index(index_name, dimension=dim)
        self.idx = pinecone.Index(index_name)

    def upsert(self, ids, vectors, metadatas):
        to_upsert = [(i, v, m) for i, v, m in zip(ids, vectors, metadatas)]
        self.idx.upsert(to_upsert)

    def query(self, vector, top_k=5):
        res = self.idx.query(vector=vector, top_k=top_k, include_metadata=True)
        matches = res.get("matches", []) if isinstance(res, dict) else res.matches
        out = []
        for m in matches:
            out.append({"id": m["id"], "score": m["score"], "metadata": m.get("metadata")})
        return out

# Qdrant
class QdrantStore(VectorStore):
    def _init_(self, collection_name: str = "rag_collection", dim: int = 1536):
        from qdrant_client import QdrantClient
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY", None)
        if not url:
            raise EnvironmentError("QDRANT_URL not set")
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = collection_name
        try:
            self.client.get_collection(self.collection)
        except Exception:
            self.client.recreate_collection(self.collection, vectors_config={"size": dim, "distance": "Cosine"})

    def upsert(self, ids, vectors, metadatas):
        points = [{"id": str(i), "vector": v, "payload": m} for i, v, m in zip(ids, vectors, metadatas)]
        self.client.upsert(collection_name=self.collection, points=points)

    def query(self, vector, top_k=5):
        hits = self.client.search(collection_name=self.collection, query_vector=vector, limit=top_k)
        out = [{"id": hit.id, "score": hit.score, "metadata": hit.payload} for hit in hits]
        return out

def get_vector_store() -> VectorStore:
    if os.getenv("PINECONE_API_KEY"):
        return PineconeStore()
    if os.getenv("QDRANT_URL"):
        return QdrantStore()
    raise EnvironmentError("No vector DB configured: set PINECONE_API_KEY or QDRANT_URL.")