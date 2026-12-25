import numpy as np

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
