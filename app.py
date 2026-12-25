import hashlib
import streamlit as st
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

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


def show_evidence(msg):
    st.caption(f"Sources: {msg['sources']}")
    with st.expander("View passages used"):
        for c in msg["passages"]:
            st.markdown(f"**{c['doc']}, p. {c['page']}**")
            st.text(c["text"])


st.set_page_config(
    page_title="DocuMind",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind")
st.caption("Your intelligent document assistant")

tokenizer, model, embedder = load_models()

uploaded_files = st.file_uploader(
    "Upload PDF documents", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    # Key on contents, so an edited file with the same name is re-indexed.
    key = tuple(sorted(
        (f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in uploaded_files
    ))

    if st.session_state.get("key") != key:
        chunks, page_count = [], 0
        for f in uploaded_files:
            count, doc_chunks = process_pdf(f.name, f.getvalue())
            if not doc_chunks:
                st.warning(f"No extractable text in {f.name}.")
            page_count += count
            chunks += doc_chunks
        if not chunks:
            st.error("No extractable text found.")
            st.stop()
        st.session_state.update(
            key=key,
            chunks=chunks,
            page_count=page_count,
            index=rag.build_index(chunks, embedder),
            messages=[],
        )

    chunks = st.session_state["chunks"]
    st.success(
        f"{len(uploaded_files)} file(s), {st.session_state['page_count']} pages, "
        f"{len(chunks)} chunks"
    )

    for msg in st.session_state["messages"]:
        st.chat_message(msg["role"]).write(msg["content"])
        if msg.get("sources"):
            show_evidence(msg)

    question = st.chat_input("Ask something about your documents...")

    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        with st.spinner("Generating answer..."):
            if rag.wants_per_document(question, chunks):
                lines, used = [], []
                for doc, first in rag.opening_chunks(chunks).items():
                    line, seen = generate_answer(
                        "Summarize in one sentence", first, tokenizer, model
                    )
                    lines.append(f"- **{doc}**: {line}")
                    used += seen
                answer = "\n".join(lines)
            else:
                retrieved = rag.retrieve(question, st.session_state["index"], chunks, embedder)
                answer, used = generate_answer(question, retrieved, tokenizer, model)

        msg = {
            "role": "assistant",
            "content": answer,
            "sources": rag.cite(used),
            "passages": used,
        }
        st.session_state["messages"].append(msg)
        st.chat_message("assistant").write(answer)
        show_evidence(msg)
