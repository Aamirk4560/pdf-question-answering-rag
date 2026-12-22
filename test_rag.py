import io

import numpy as np
import pytest
from pypdf import PdfWriter

import rag
from rag import Chunk, DocumentIndex, read_pdf, split_text

WORDS = ["engine", "brakes", "battery"]


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    def embed(texts):
        return np.array([[float(word in text) for word in WORDS] for text in texts], np.float32)

    monkeypatch.setattr(rag, "embed", embed)


def test_split_text_overlaps_and_keeps_every_word():
    words = [f"word{i}" for i in range(500)]
    pieces = split_text(" ".join(words), size=200, overlap=50)
    assert all(len(piece) <= 200 for piece in pieces)
    assert set(words) <= set(" ".join(pieces).split())


def test_split_text_without_spaces_finishes():
    assert "".join(split_text("x" * 1000, size=100, overlap=0)) == "x" * 1000


def test_answer_uses_the_best_matching_chunk(monkeypatch):
    prompts = []
    monkeypatch.setattr(rag, "ask", lambda prompt, system: prompts.append(prompt) or "Answer")
    index = DocumentIndex([Chunk("engine oil", 1), Chunk("brakes fluid", 2), Chunk("battery", 3)])
    answer, sources = index.answer("how do the brakes work?")
    assert answer == "Answer"
    assert sources[0].page == 2
    assert "[Page 2] brakes fluid" in prompts[0]


def test_pdf_without_text_is_rejected():
    writer, buffer = PdfWriter(), io.BytesIO()
    writer.add_blank_page(200, 200)
    writer.write(buffer)
    with pytest.raises(ValueError, match="scanned"):
        DocumentIndex(read_pdf(buffer))
