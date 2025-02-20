"""FastAPI Q&A endpoint."""
from fastapi import FastAPI
from pydantic import BaseModel
import os
from openai import OpenAI
import sys; sys.path.append("..")
from retrieval.retriever import retrieve

app = FastAPI(title="RAG Document Q&A")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

QA_PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided documents."
Cite the source file for each fact you use.

Context:
{context}

Question: {question}
"""

class Question(BaseModel):
    question: str
    top_k: int = 5

@app.post("/ask")
def ask(q: Question):
    hits = retrieve(q.question, q.top_k)
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content": QA_PROMPT.format(context=context, question=q.question)}],
        temperature=0.1
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": [h["source"] for h in hits],
        "retrieved_chunks": len(hits)
    }

@app.get("/health")
def health():
    return {"status": "ok"}
