"""Measure DocuMind on a fixed question set.

python evaluate.py                 search accuracy (page hit rate)
python evaluate.py --answers       also score answers: base FLAN-T5, LoRA, Gemini
python evaluate.py --squad 200     also compare base and LoRA on SQuAD validation

Gemini is scored only when GEMINI_API_KEY is set.
"""
import argparse
import json
import os
import re
import string
import time
from collections import Counter
from pathlib import Path

import llm
import rag

SEARCHES = {
    "Meaning only": {},
    "Keyword + meaning": {"hybrid": True},
    "Keyword + meaning + re-rank": {"hybrid": True, "rerank": True},
}


def score(cases, index, chunks, embedder, k=4, **search):
    """Return (hit rate at k, mean reciprocal rank)."""
    hits, reciprocal = 0, 0.0
    for case in cases:
        found = rag.retrieve(case["question"], index, chunks, embedder, k, **search)
        for rank, chunk in enumerate(found, start=1):
            if (chunk["doc"], chunk["page"]) == (case["doc"], case["page"]):
                hits += 1
                reciprocal += 1 / rank
                break
    return hits / len(cases), reciprocal / len(cases)


def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def f1(prediction, answer):
    p, a = normalize(prediction).split(), normalize(answer).split()
    common = sum((Counter(p) & Counter(a)).values())
    return 2 * common / (len(p) + len(a)) if common else 0.0


def answer_scores(predictions, answers):
    """Percentages: exact match, word F1, and whether the expected answer appears."""
    n = len(answers)
    pairs = list(zip(predictions, answers))
    return {
        "exact": 100 * sum(normalize(p) == normalize(a) for p, a in pairs) / n,
        "f1": 100 * sum(f1(p, a) for p, a in pairs) / n,
        "contains": 100 * sum(f" {normalize(a)} " in f" {normalize(p)} " for p, a in pairs) / n,
    }


def load_local(lora):
    """A fresh model each time, so adding the adapter never changes the base model."""
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    name = "google/flan-t5-base"
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    if lora:
        model = PeftModel.from_pretrained(model, "gsanika/DocuMind-LoRA")
    return AutoTokenizer.from_pretrained(name), model.eval()


def generate(tokenizer, model, prompt):
    import torch

    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=64, num_beams=4)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def squad(size):
    from datasets import load_dataset

    data = load_dataset("rajpurkar/squad", split="validation").shuffle(seed=42).select(range(size))
    results = {}
    for label, lora in (("Base FLAN-T5", False), ("DocuMind LoRA", True)):
        tokenizer, model = load_local(lora)
        predictions = [
            generate(tokenizer, model,
                     f"\nAnswer the question using the context.\n\nContext: {row['context']}"
                     f"\n\nQuestion: {row['question']}\n\nAnswer:\n")
            for row in data
        ]
        results[label] = answer_scores(predictions, [row["answers"]["text"][0] for row in data])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--squad", type=int, default=0)
    args = parser.parse_args()

    from sentence_transformers import CrossEncoder, SentenceTransformer

    folder = Path(__file__).parent / "eval"
    corpus = json.loads((folder / "corpus.json").read_text())
    cases = [json.loads(line) for line in (folder / "questions.jsonl").read_text().splitlines()]
    chunks = []
    for doc, pages in corpus.items():
        chunks += rag.chunk_pages(doc, list(enumerate(pages, start=1)))

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    index = rag.build_index(chunks, embedder)

    results = {"questions": len(cases), "pages": len(chunks), "search": {}}
    for label, options in SEARCHES.items():
        search = {"hybrid": options.get("hybrid", False),
                  "reranker": reranker if options.get("rerank") else None}
        results["search"][label] = {
            f"hit@{k}": 100 * score(cases, index, chunks, embedder, k, **search)[0] for k in (1, 4)
        } | {"mrr": score(cases, index, chunks, embedder, 4, **search)[1]}
        report(results)

    if args.answers:
        answers = [case["answer"] for case in cases]
        retrieved = [rag.retrieve(c["question"], index, chunks, embedder, 4, hybrid=True,
                                  reranker=reranker) for c in cases]
        results["answers"] = {}
        for label, lora in (("Base FLAN-T5", False), ("DocuMind LoRA", True)):
            tokenizer, model = load_local(lora)
            predictions = [
                generate(tokenizer, model, rag.build_prompt(c["question"], r, tokenizer)[0])
                for c, r in zip(cases, retrieved)
            ]
            results["answers"][label] = answer_scores(predictions, answers)
            report(results)
        key = os.environ.get("GEMINI_API_KEY")
        if key:
            predictions = []
            try:
                for case, found in zip(cases, retrieved):
                    predictions.append(llm.generate(case["question"], found, key))
                    time.sleep(7)  # stay under free-tier rate limits
                results["answers"]["Gemini"] = answer_scores(predictions, answers)
            except llm.LLMError as error:
                print(f"Gemini skipped: {error}")

    if args.squad:
        results["squad"] = {"size": args.squad, "models": squad(args.squad)}
    report(results)


def report(results):
    text = json.dumps(results, separators=(",", ":"))
    print(text)
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::notice title=results::{text}")


if __name__ == "__main__":
    main()
