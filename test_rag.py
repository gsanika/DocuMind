import io
import shutil

import numpy as np
import pytest

import evaluate
import rag


def tokenizer(text):
    return {"input_ids": text.split()}


class Embedder:
    words = ["apple", "banana", "cherry"]

    def encode(self, texts, normalize_embeddings=True):
        v = np.array([[t.lower().count(w) + 1e-3 for w in self.words] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


CHUNKS = rag.chunk_pages("a.pdf", [(1, "apple " * 5), (2, "banana " * 5)]) + \
    rag.chunk_pages("b.pdf", [(1, "cherry " * 5)])


def test_chunking_overlaps_without_redundant_tail():
    words = " ".join(str(i) for i in range(200))
    chunks = rag.chunk_pages("a.pdf", [(1, words)])
    assert len(chunks) == 2
    assert chunks[1]["text"].split()[0] == "90"
    assert chunks[1]["text"].split()[-1] == "199"


def test_retrieval_crosses_documents():
    index = rag.build_index(CHUNKS, Embedder())
    top = rag.retrieve("cherry?", index, CHUNKS, Embedder(), k=1)[0]
    assert (top["doc"], top["page"]) == ("b.pdf", 1)


def test_summary_covers_every_document():
    found = rag.retrieve("summarize", None, CHUNKS, None, k=2)
    assert {c["doc"] for c in found} == {"a.pdf", "b.pdf"}


def test_prompt_fits_and_cites_only_what_is_used():
    big = [{"doc": "a.pdf", "page": p, "text": "word " * 100} for p in (1, 2, 3)]
    prompt, used = rag.build_prompt("what?", big, tokenizer, max_tokens=250)
    assert len(tokenizer(prompt)["input_ids"]) <= 250
    assert prompt.endswith("Answer:")
    assert rag.cite(used) == "a.pdf, p. 1, 2"


def test_oversized_first_passage_is_shortened():
    big = [{"doc": "a.pdf", "page": 1, "text": "word " * 500}]
    prompt, used = rag.build_prompt("what?", big, tokenizer, max_tokens=100)
    assert used and len(tokenizer(prompt)["input_ids"]) <= 100


def test_score():
    index = rag.build_index(CHUNKS, Embedder())
    cases = [{"question": "banana", "doc": "a.pdf", "page": 2}]
    assert evaluate.score(cases, index, CHUNKS, Embedder()) == (1.0, 1.0)


def test_per_document_questions():
    assert rag.wants_per_document("what is inside each document", CHUNKS)
    assert rag.wants_per_document("summarize", CHUNKS)
    assert not rag.wants_per_document("what is a cherry?", CHUNKS)
    assert not rag.wants_per_document("summarize", CHUNKS[:1])
    assert list(rag.opening_chunks(CHUNKS)) == ["a.pdf", "b.pdf"]


def make_pdf(draw):
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer)
    draw(c)
    c.save()
    return buffer.getvalue()


def test_tables_keep_rows_together():
    from reportlab.platypus import Table

    def draw(c):
        c.drawString(72, 750, "Quarterly price list for the workshop")
        table = Table([["Item", "Price"], ["Bolt", "12"]], style=[("GRID", (0, 0), (-1, -1), 1, "black")])
        table.wrapOn(c, 400, 200)
        table.drawOn(c, 72, 650)

    assert "Bolt | 12" in rag.read_pdf(make_pdf(draw))[0][1]


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract not installed")
def test_scanned_page_is_read_with_ocr():
    from PIL import Image, ImageDraw, ImageFont
    from reportlab.lib.utils import ImageReader

    image = Image.new("RGB", (1200, 300), "white")
    ImageDraw.Draw(image).text((60, 100), "SCANNED INVOICE TOTAL", "black", ImageFont.load_default(72))
    pages = rag.read_pdf(make_pdf(lambda c: c.drawImage(ImageReader(image), 30, 600, 540, 135)))
    assert "INVOICE" in pages[0][1].upper()


def test_keyword_search_and_fusion():
    assert rag.bm25_rank("cherry", CHUNKS) == [2]
    assert rag.fuse([0, 1, 2], [2, 0])[0] == 0


def test_hybrid_and_rerank():
    class Reranker:
        def predict(self, pairs):
            return [1.0 if "banana" in text else 0.0 for _, text in pairs]

    index = rag.build_index(CHUNKS, Embedder())
    found = rag.retrieve("cherry", index, CHUNKS, Embedder(), 1, hybrid=True, reranker=Reranker())
    assert found[0]["page"] == 2


def test_answer_scores():
    result = evaluate.answer_scores(["The 300 watts.", "it is blue"], ["300 watts", "red"])
    assert result == {"exact": 50.0, "f1": 50.0, "contains": 50.0}
