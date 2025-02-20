"""Ingest documents into ChromaDB vector store."""
import os, argparse, glob
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from chunker import chunk_text

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = "documents"
EMBED_MODEL = "all-MiniLM-L6-v2"

def load_file(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    return Path(path).read_text(encoding="utf-8", errors="ignore")

def ingest_dir(directory: str, chunk_size: int = 512, overlap: int = 64):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    col = client.get_or_create_collection(COLLECTION, embedding_function=ef)

    files = glob.glob(f"{directory}/**/*.*", recursive=True)
    files = [f for f in files if Path(f).suffix.lower() in {".pdf",".txt",".md"}]
    print(f"Found {len(files)} files")

    for fpath in files:
        print(f"  Ingesting: {fpath}")
        text = load_file(fpath)
        chunks = chunk_text(text, fpath, chunk_size, overlap)
        ids = [f"{Path(fpath).stem}_{c.chunk_id}" for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{**c.metadata, "source": c.source} for c in chunks]
        col.upsert(ids=ids, documents=docs, metadatas=metas)
        print(f"    → {len(chunks)} chunks ingested")

    print(f"Done. Total: {col.count()} chunks in store.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    ingest_dir(args.dir, args.chunk_size, args.overlap)
