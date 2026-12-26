"""Reading, chunking, search and prompt building for DocuMind (no Streamlit)."""
import io
import math
import re
from collections import Counter

import faiss
import numpy as np
import pdfplumber

CHUNK_WORDS = 110
OVERLAP_WORDS = 20
MAX_INPUT_TOKENS = 512
MIN_PAGE_CHARS = 20   # less text than this and the page is treated as a scan
MAX_OCR_PAGES = 30    # per file, OCR is slow


def _ocr(page):
    """Read text from a page image. Returns "" if OCR isn't available or fails."""
    try:
        import pytesseract
        return pytesseract.image_to_string(page.to_image(resolution=200).original)
    except Exception:  # OCR is optional; one bad page must not stop the upload
        return ""


def _tables(page):
    """Tables as 'cell | cell' rows, so values stay next to their row labels."""
    found = []
    for table in page.extract_tables():
        rows = [" | ".join(" ".join((cell or "").split()) for cell in row) for row in table]
        if len(rows) > 1:
            found.append("Table: " + "; ".join(rows))
    return " ".join(found)


def read_pdf(file_bytes):
    """Return [(page_number, text)] for pages with readable text, including scans."""
    pages, ocr_used = [], 0
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < MIN_PAGE_CHARS and ocr_used < MAX_OCR_PAGES:
                ocr_used += 1
                text = _ocr(page) or text
            else:
                text = f"{text} {_tables(page)}"
            text = " ".join(text.split())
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


def _words(text):
    return re.findall(r"\w+", text.lower())


def bm25_rank(question, chunks, k1=1.5, b=0.75):
    """Chunk positions ordered by keyword match; chunks sharing no word are left out."""
    docs = [Counter(_words(c["text"])) for c in chunks]
    average = sum(sum(d.values()) for d in docs) / len(docs)
    scores = [0.0] * len(docs)
    for word in set(_words(question)):
        matches = sum(word in d for d in docs)
        if not matches:
            continue
        idf = math.log(1 + (len(docs) - matches + 0.5) / (matches + 0.5))
        for i, d in enumerate(docs):
            length = k1 * (1 - b + b * sum(d.values()) / average)
            scores[i] += idf * d[word] * (k1 + 1) / (d[word] + length)
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])


def fuse(*rankings):
    """Reciprocal rank fusion: items ranked well by several searches come first."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0) + 1 / (60 + rank)
    return sorted(scores, key=lambda item: -scores[item])


def retrieve(question, index, chunks, embedder, k=4, hybrid=False, reranker=None):
    if is_summary(question):
        # Opening chunks, taking one document at a time so every file is represented.
        seen, ranked = {}, []
        for position, chunk in enumerate(chunks):
            rank = seen.get(chunk["doc"], 0)
            seen[chunk["doc"]] = rank + 1
            ranked.append((rank, position, chunk))
        return [c for _, _, c in sorted(ranked, key=lambda r: r[:2])[:k]]

    vector = embedder.encode([question], normalize_embeddings=True)
    pool = min(max(20, k) if hybrid or reranker else k, index.ntotal)
    _, ids = index.search(np.asarray(vector, dtype="float32"), pool)
    found = [int(i) for i in ids[0] if i != -1]
    if hybrid:
        found = fuse(found, bm25_rank(question, chunks)[:pool])[:pool]
    if reranker:
        scores = reranker.predict([(question, chunks[i]["text"]) for i in found])
        found = [i for _, i in sorted(zip(scores, found), key=lambda pair: -pair[0])]
    return [chunks[i] for i in found[:k]]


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
