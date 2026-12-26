import hashlib
import streamlit as st
import torch

from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

import llm
import rag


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


@st.cache_resource
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@st.cache_data(show_spinner=False)
def process_pdf(name, file_bytes):
    pages = rag.read_pdf(file_bytes)
    return len(pages), rag.chunk_pages(name, pages)


def generate_answer(question, retrieved, tokenizer, model):
    prompt, used = rag.build_prompt(question, retrieved, tokenizer)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    return tokenizer.decode(output[0], skip_special_tokens=True), used


def secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


def reply(question, retrieved, tokenizer, model, api_key):
    """Return (answer, passages the answering model saw)."""
    if api_key:
        try:
            name = secret("GEMINI_MODEL", llm.DEFAULT_MODEL)
            return llm.generate(question, retrieved, api_key, name), retrieved
        except llm.LLMError as error:
            # Kept in the answer, so it's still visible after the page reruns.
            answer, used = generate_answer(question, retrieved, tokenizer, model)
            return f"{answer} *(local model: {error})*", used
    return generate_answer(question, retrieved, tokenizer, model)


def show_evidence(msg):
    with st.expander(f"📎 {msg['sources']}"):
        for c in msg["passages"]:
            st.markdown(f"**{c['doc']}, p. {c['page']}**")
            st.text(c["text"])


def index_files(files, embedder):
    """Build the search index again only when the uploaded contents change."""
    key = tuple(sorted(
        (f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in files
    ))
    if st.session_state.get("key") == key:
        return

    chunks, docs = [], []
    for f in files:
        count, doc_chunks = process_pdf(f.name, f.getvalue())
        docs.append((f.name, count, bool(doc_chunks)))
        chunks += doc_chunks
    st.session_state.update(
        key=key,
        chunks=chunks,
        docs=docs,
        index=rag.build_index(chunks, embedder) if chunks else None,
        messages=[],
    )


def answer_question(question, chunks, tokenizer, model, embedder, api_key):
    if rag.wants_per_document(question, chunks):
        lines, used = [], []
        for doc, first in rag.opening_chunks(chunks, 6 if api_key else 2).items():
            line, seen = reply("Summarize in one sentence", first, tokenizer, model, api_key)
            lines.append(f"- **{doc}**: {line}")
            used += seen
        return "\n".join(lines), used

    # The hosted model can read more passages than the local one.
    retrieved = rag.retrieve(
        question, st.session_state["index"], chunks, embedder, 8 if api_key else 4,
        hybrid=True, reranker=load_reranker(),
    )
    return reply(question, retrieved, tokenizer, model, api_key)


st.set_page_config(page_title="DocuMind", page_icon="📚", layout="centered")

st.title("📚 DocuMind")
st.caption("Ask questions about your PDFs and check every answer against its source pages.")

with st.spinner("Loading models. The first start takes a few minutes."):
    tokenizer, model, embedder = load_models()

with st.sidebar:
    st.header("Your documents")
    files = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
    api_key = secret("GEMINI_API_KEY")
    if api_key:
        choice = st.radio("Answer model", ["Gemini", "DocuMind LoRA (local)"])
        if choice == "Gemini":
            st.caption(
                "Passages from your files are sent to Google. On the free tier Google may "
                "use and review them, so don't upload private documents."
            )
        else:
            api_key = None

if not files:
    for key in ("key", "chunks", "docs", "index", "messages"):
        st.session_state.pop(key, None)
    st.info("Upload one or more PDFs in the sidebar to start.")
    for column, (title, body) in zip(st.columns(3), [
        ("📄 Several files", "Search across all your PDFs at once."),
        ("📌 Page citations", "See the file and page behind each answer."),
        ("📝 Summaries", "Get an overview of each document."),
    ]):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(body)
    st.stop()

with st.spinner("Reading your documents..."):
    index_files(files, embedder)
chunks = st.session_state["chunks"]

with st.sidebar:
    for name, pages, has_text in st.session_state["docs"]:
        note = f"{pages} page{'s' if pages != 1 else ''}" if has_text else "no readable text"
        st.caption(f"{'✅' if has_text else '⚠️'} {name} ({note})")
    if st.button("Clear chat", use_container_width=True, disabled=not st.session_state["messages"]):
        st.session_state["messages"] = []
        st.rerun()

if not chunks:
    st.error("No readable text found, even with OCR.")
    st.stop()

question = st.chat_input("Ask something about your documents...")

if not st.session_state["messages"] and not question:
    st.markdown("**Try one of these**")
    examples = ["Summarize my documents", "What is the main objective?", "Which tools are mentioned?"]
    for column, example in zip(st.columns(3), examples):
        if column.button(example, use_container_width=True):
            question = example

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_evidence(msg)

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Generating answer..."):
            answer, used = answer_question(question, chunks, tokenizer, model, embedder, api_key)
        msg = {"role": "assistant", "content": answer,
               "sources": rag.cite(used), "passages": used}
        st.markdown(answer)
        show_evidence(msg)
    st.session_state["messages"].append(msg)
    st.rerun()
