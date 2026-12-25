"""Measure how often retrieval finds the right page.

Usage: python evaluate.py questions.jsonl docs_folder
Each line: {"question": "...", "doc": "file.pdf", "page": 3}
"""
import json
import sys
from pathlib import Path

import rag


def score(cases, index, chunks, embedder, k=4):
    """Return (hit rate at k, mean reciprocal rank)."""
    hits, reciprocal = 0, 0.0
    for case in cases:
        found = rag.retrieve(case["question"], index, chunks, embedder, k)
        for rank, chunk in enumerate(found, start=1):
            if (chunk["doc"], chunk["page"]) == (case["doc"], case["page"]):
                hits += 1
                reciprocal += 1 / rank
                break
    return hits / len(cases), reciprocal / len(cases)


def main(questions, folder):
    from sentence_transformers import SentenceTransformer

    cases = [json.loads(line) for line in Path(questions).read_text().splitlines() if line.strip()]
    chunks = []
    for path in sorted(Path(folder).glob("*.pdf")):
        chunks += rag.chunk_pages(path.name, rag.read_pdf(path.read_bytes()))
    if not cases or not chunks:
        sys.exit("Need at least one question and one PDF with text.")

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index = rag.build_index(chunks, embedder)
    for k in (1, 4):
        hit, mrr = score(cases, index, chunks, embedder, k)
        print(f"k={k}: hit rate {hit:.1%}, MRR {mrr:.3f} ({len(cases)} questions)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
