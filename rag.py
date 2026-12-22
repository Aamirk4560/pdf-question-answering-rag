"""Retrieval-augmented question answering over one PDF, using FAISS directly."""

from dataclasses import dataclass
from functools import lru_cache

import faiss
import numpy as np
from pypdf import PdfReader

from llm import ask

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SYSTEM_PROMPT = (
    "Answer the question using only the document excerpts provided. Mention the page numbers "
    "you used. If the excerpts do not contain the answer, say so."
)


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int


@lru_cache(maxsize=1)
def load_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    vectors = load_encoder().encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping pieces that end at a word boundary."""
    text = " ".join(text.split())
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + overlap + 1, end)
            end = space if space > 0 else end
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return pieces


def read_pdf(file) -> list[Chunk]:
    return [
        Chunk(piece, number)
        for number, page in enumerate(PdfReader(file).pages, start=1)
        for piece in split_text(page.extract_text() or "")
    ]


class DocumentIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No text found. The PDF may contain only scanned images.")
        self.chunks = chunks
        vectors = embed([chunk.text for chunk in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, count: int = 5) -> list[Chunk]:
        _, matches = self.index.search(embed([question]), min(count, len(self.chunks)))
        return [self.chunks[i] for i in matches[0]]

    def answer(self, question: str) -> tuple[str, list[Chunk]]:
        sources = self.search(question)
        excerpts = "\n\n".join(f"[Page {chunk.page}] {chunk.text}" for chunk in sources)
        prompt = f"Document excerpts:\n{excerpts}\n\nQuestion: {question}"
        return ask(prompt, system=SYSTEM_PROMPT), sources
