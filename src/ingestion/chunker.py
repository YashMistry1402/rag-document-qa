"""Document chunking with configurable size and overlap."""
from dataclasses import dataclass
from typing import List

@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    metadata: dict

def chunk_text(text: str, source: str, size: int = 512, overlap: int = 64) -> List[Chunk]:
    words = text.split()
    chunks = []
    i = 0
    chunk_id = 0
    while i < len(words):
        chunk_words = words[i:i+size]
        chunk_text = " ".join(chunk_words)
        chunks.append(Chunk(
            text=chunk_text,
            source=source,
            chunk_id=chunk_id,
            metadata={"word_start": i, "word_end": i+len(chunk_words)}
        ))
        i += size - overlap
        chunk_id += 1
    return chunks

def chunk_by_paragraph(text: str, source: str, max_size: int = 800) -> List[Chunk]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    buffer = []
    buffer_len = 0
    chunk_id = 0
    for para in paragraphs:
        words = para.split()
        if buffer_len + len(words) > max_size and buffer:
            chunks.append(Chunk(
                text=" ".join(buffer),
                source=source,
                chunk_id=chunk_id,
                metadata={"strategy": "paragraph"}
            ))
            chunk_id += 1
            buffer = []
            buffer_len = 0
        buffer.extend(words)
        buffer_len += len(words)
    if buffer:
        chunks.append(Chunk(text=" ".join(buffer), source=source,
                           chunk_id=chunk_id, metadata={"strategy": "paragraph"}))
    return chunks
