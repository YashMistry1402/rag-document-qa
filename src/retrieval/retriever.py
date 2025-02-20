"""Retrieve relevant chunks from ChromaDB."""
import os
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = "documents"
EMBED_MODEL = "all-MiniLM-L6-v2"

client = chromadb.PersistentClient(path=CHROMA_PATH)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
col = client.get_or_create_collection(COLLECTION, embedding_function=ef)

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    results = col.query(query_texts=[query], n_results=top_k,
                        include=["documents","metadatas","distances"])
    hits = []
    for doc, meta, dist in zip(results["documents"][0],
                                results["metadatas"][0],
                                results["distances"][0]):
        hits.append({"text": doc, "source": meta.get("source",""), "score": 1 - dist})
    return hits
