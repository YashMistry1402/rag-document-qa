# RAG Document Q&A

Production-grade Retrieval-Augmented Generation pipeline. Upload documents, ask questions in natural language, get cited answers.

## Architecture
```
Documents → Chunker → Embeddings → ChromaDB
                                      ↓
Query → Embeddings → Retrieval → Reranker → LLM → Answer + Citations
```

## Features
- PDF, TXT, MD ingestion
- Configurable chunking (size + overlap)
- ChromaDB vector store (local, no cloud needed)
- Cohere reranker for precision
- FastAPI REST endpoint
- Source citations on every answer

## Quick Start
```bash
pip install -r requirements.txt
python src/ingestion/ingest.py --dir ./data/sample_docs
python src/api/app.py
curl -X POST http://localhost:8000/ask -d '{"question": "What is the refund policy?"}'
```
