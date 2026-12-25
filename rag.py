"""Retrieval and prompt building for DocuMind (no Streamlit, so it can be tested)."""
import io
import re

import faiss
import numpy as np
from pypdf import PdfReader

CHUNK_WORDS = 110
OVERLAP_WORDS = 20
MAX_INPUT_TOKENS = 512


def read_pdf(file_bytes):
    """Return [(page_number, text)] for pages that have extractable text."""
    pages = []
    for number, page in enumerate(PdfReader(io.BytesIO(file_bytes)).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((number, text))
    return pages


def chunk_pages(doc, pages):
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for number, text in pages:
        words = text.split()
        # Stop before a tail that the previous chunk already covers.
        for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
            chunks.append({
                "doc": doc,
                "page": number,
                "text": " ".join(words[start:start + CHUNK_WORDS]),
            })
    return chunks


def build_index(chunks, embedder):
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def is_summary(question):
    q = question.lower()
    return "summar" in q or "overview" in q


def wants_per_document(question, chunks):
    """True when several files are loaded and each one needs its own answer."""
    if len({c["doc"] for c in chunks}) < 2:
        return False
    each = r"\b(each|every)\s+(document|doc|file|pdf)\b|\ball\s+(the\s+)?(documents|docs|files|pdfs)\b"
    return is_summary(question) or re.search(each, question.lower()) is not None


def opening_chunks(chunks, k=2):
    """Return {doc: its first k chunks}, in upload order."""
    docs = {}
    for chunk in chunks:
        first = docs.setdefault(chunk["doc"], [])
        if len(first) < k:
            first.append(chunk)
    return docs


def retrieve(question, index, chunks, embedder, k=4):
    if is_summary(question):
        # Opening chunks, taking one document at a time so every file is represented.
        seen, ranked = {}, []
        for position, chunk in enumerate(chunks):
            rank = seen.get(chunk["doc"], 0)
            seen[chunk["doc"]] = rank + 1
            ranked.append((rank, position, chunk))
        return [c for _, _, c in sorted(ranked, key=lambda r: r[:2])[:k]]

    vector = embedder.encode([question], normalize_embeddings=True)
    _, ids = index.search(np.asarray(vector, dtype="float32"), min(k, index.ntotal))
    return [chunks[i] for i in ids[0] if i != -1]


def _prompt(question, passages):
    context = "\n".join(passages)
    if is_summary(question):
        length = "one sentence" if "one sentence" in question else "2 to 3 clear sentences"
        return (f"Summarize the text below in {length}.\n\n"
                f"{context}\n\nSummary:")
    return ("Answer the question clearly using only the context below. "
            "If the answer is not present, say: I don't know based on the uploaded document.\n\n"
            f"Question: {question}\n\nContext:\n{context}\n\nAnswer:")


def build_prompt(question, retrieved, tokenizer, max_tokens=MAX_INPUT_TOKENS):
    """Fit passages into the model's input limit.

    Returns (prompt, used_chunks). Cite only used_chunks: the model never sees the rest.
    """
    passages, used = [], []
    for chunk in retrieved:
        words = chunk["text"].split()
        # The best passage is shortened if needed; later ones must fit whole.
        while words:
            candidate = _prompt(question, passages + [" ".join(words)])
            if len(tokenizer(candidate)["input_ids"]) <= max_tokens:
                passages.append(" ".join(words))
                used.append({**chunk, "text": " ".join(words)})
                break
            if used:
                break
            words = words[:int(len(words) * 0.9)]
    return _prompt(question, passages), used


def cite(used):
    pages = {}
    for chunk in used:
        pages.setdefault(chunk["doc"], set()).add(chunk["page"])
    return "; ".join(
        f"{doc}, p. {', '.join(str(p) for p in sorted(numbers))}"
        for doc, numbers in pages.items()
    )
