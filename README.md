# 📚 DocuMind

Ask questions about your PDFs and see the file and page behind each answer.

**Live app:** https://documind-ft6ulfeyrwweucgcdnlxnp.streamlit.app

![DocuMind start screen](docs/screenshot.png)

## Features
- Several PDFs at once, with file and page citations
- A one-line summary for each file
- Scanned pages (OCR, English) and simple tables
- Answers from Gemini, or from a local FLAN-T5 model with a LoRA adapter

## How it works
```mermaid
flowchart LR
    A[PDFs] --> B[Text, tables, OCR] --> C[110-word chunks] --> D[MiniLM embeddings + FAISS]
    Q[Question] --> D --> E[Closest passages] --> F{Answer model}
    F --> G[Gemini]
    F --> H[FLAN-T5 + LoRA]
    G --> R[Answer with sources]
    H --> R
```

## Results
Produced by the [Evaluate workflow](.github/workflows/evaluate.yml).

### Search: is the right page found?
31 questions over 4 short fictional documents (20 pages).

| Method | Top 1 | Top 4 | MRR |
|---|---|---|---|
| Meaning only (used by the app) | 96.8% | 100% | 0.978 |
| Keyword + meaning | 93.5% | 100% | 0.962 |
| Keyword + meaning + re-rank | 96.8% | 100% | 0.978 |

The extra steps gave no gain, so the app uses the simplest method. These questions are too easy to separate the methods well.

### Answers: local models
| Model | Set | Exact match | F1 | Contains answer |
|---|---|---|---|---|
| FLAN-T5-base | 31 app questions | 67.7% | 86.5 | 87.1% |
| + DocuMind LoRA | 31 app questions | 71.0% | 90.8 | 90.3% |
| FLAN-T5-base | 200 SQuAD validation | 69.0% | 81.7 | 82.5% |
| + DocuMind LoRA | 200 SQuAD validation | 71.5% | 84.6 | 81.0% |

The LoRA gain is small. With samples this size it may be chance. Gemini has not been scored.

## Training
FLAN-T5-base, LoRA (r=8, alpha 16) on 5,000 SQuAD examples for 2 epochs on a Colab T4.
See [the notebook](training/DocuMind_LoRA_training.ipynb). Adapter: [gsanika/DocuMind-LoRA](https://huggingface.co/gsanika/DocuMind-LoRA).

## Run it
```bash
pip install -r requirements.txt   # OCR also needs the tesseract-ocr system package
streamlit run app.py
```
For Gemini, add `GEMINI_API_KEY = "..."` to `.streamlit/secrets.toml` or your Streamlit secrets.

Evaluate with `pip install datasets` and `python evaluate.py --answers --squad 200`.

## Limitations
- With Gemini, passages are sent to Google, which may use them on the free tier. Don't upload private documents.
- Charts and pictures are not understood, only the text in scanned pages. A page with some typed text is not OCR'd.
- At most 30 scanned pages are read per file.
- Summaries use only the opening passages of each file.
- The evaluation documents are small and synthetic, so real PDFs will likely score lower.
