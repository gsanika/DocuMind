import io
import streamlit as st
import torch
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel


BASE_MODEL = "google/flan-t5-base"
ADAPTER = "gsanika/DocuMind-LoRA"


@st.cache_resource
def load_models():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return tokenizer, model, embedder


@st.cache_data(show_spinner=False)
def process_pdf(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            # Clean extra newlines/spaces common in PDF slides
            cleaned = " ".join(text.split())
            pages.append({"page": i + 1, "text": cleaned})

    chunks = []
    for page in pages:
        words = page["text"].split()
        # 110-word chunks with 20-word overlap (step=90) keeps slide headings with their bullets
        for start in range(0, len(words), 90):
            text = " ".join(words[start:start + 110])
            if text.strip():
                chunks.append({"text": f"[Page {page['page']}] {text}", "page": page["page"]})

    return pages, chunks


def build_index(chunks, embedder):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.asarray(embeddings, dtype="float32"))
    return index


def expand_query(question):
    q = question.lower()
    if any(w in q for w in ["aim", "moto", "motto", "objective", "goal", "purpose", "about", "what is this"]):
        return f"{question} objective aim problem statement overview purpose solution"
    if any(w in q for w in ["tech", "stack", "tools", "model", "architecture", "built"]):
        return f"{question} technology stack architecture tools framework implementation"
    return question


def retrieve(question, index, chunks, embedder):
    # For summaries, return the opening chunks (title, problem statement, overview)
    if "summar" in question.lower() or "overview" in question.lower():
        return chunks[:min(4, len(chunks))]

    search_query = expand_query(question)
    query_vec = embedder.encode([search_query], normalize_embeddings=True)
    scores, ids = index.search(query_vec.astype("float32"), min(4, index.ntotal))
    return [chunks[i] for i in ids[0] if i != -1]


def generate_answer(question, retrieved, tokenizer, model):
    context = "\n".join(item["text"] for item in retrieved)

    if "summar" in question.lower() or "overview" in question.lower():
        prompt = (
            "Summarize what this project is about in 2 to 3 clear sentences using the text below:\n\n"
            f"{context}\n\n"
            "Summary:"
        )
    else:
        prompt = (
            "Answer the question clearly using only the context below. "
            "If the answer is not present, say: I don't know based on the uploaded document.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )

    device = next(model.parameters()).device
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            min_new_tokens=12,
            max_new_tokens=200,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)


st.set_page_config(
    page_title="DocuMind",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind")
st.caption("Your intelligent document assistant")

tokenizer, model, embedder = load_models()

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    pages, chunks = process_pdf(file_bytes)

    if not chunks:
        st.error("No extractable text found.")
        st.stop()

    if st.session_state.get("last_file") != uploaded_file.name:
        st.session_state["index"] = build_index(chunks, embedder)
        st.session_state["last_file"] = uploaded_file.name
        st.session_state["messages"] = []

    st.success(f"Document processed: {len(pages)} pages, {len(chunks)} chunks")

    for msg in st.session_state.get("messages", []):
        st.chat_message(msg["role"]).write(msg["content"])
        if msg.get("sources"):
            st.caption(msg["sources"])
        if msg.get("context"):
            with st.expander("View retrieved context"):
                st.write(msg["context"])

    question = st.chat_input("Ask something about your document...")

    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        with st.spinner("Generating answer..."):
            retrieved = retrieve(question, st.session_state["index"], chunks, embedder)
            answer = generate_answer(question, retrieved, tokenizer, model)
            source_text = "Source pages: " + ", ".join(
                sorted({str(x["page"]) for x in retrieved}, key=int)
            )
            context_preview = "\n\n".join(x["text"] for x in retrieved)

        st.session_state["messages"].append({
            "role": "assistant",
            "content": answer,
            "sources": source_text,
            "context": context_preview
        })
        st.chat_message("assistant").write(answer)
        st.caption(source_text)
        with st.expander("View retrieved context"):
            st.write(context_preview)
