import json
import os
from pathlib import Path
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

PDF_PATH = "South Indian & Continental Restaurant Menu.pdf"
VECTOR_STORE_FILE = "menu_vector_store.json"


def load_pdf_documents(pdf_path: Path) -> list[Document]:
    reader = PdfReader(str(pdf_path))
    docs = []
    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": pdf_path.name, "page": idx + 1},
                )
            )
    return docs


def build_or_load_store(
    pdf_path: str,
    embeddings: HuggingFaceEmbeddings,
    rebuild: bool = False,
) -> tuple[list[dict], int, str]:
    """Build local embeddings and save to JSON on disk, or load existing local vectors.
    Returns (records, indexed_count, status_message).
    """
    store_path = Path(VECTOR_STORE_FILE)

    if store_path.exists() and not rebuild:
        records = json.loads(store_path.read_text(encoding="utf-8"))
        msg = f"Loaded {len(records)} chunks from '{VECTOR_STORE_FILE}'."
        return records, 0, msg

    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found at '{pdf_file.resolve()}'.")

    pages = load_pdf_documents(pdf_file)
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_documents(pages)

    texts = [c.page_content for c in chunks]
    vectors = embeddings.embed_documents(texts)

    records = [
        {
            "text": chunk.page_content,
            "metadata": chunk.metadata,
            "embedding": vec,
        }
        for chunk, vec in zip(chunks, vectors)
    ]

    store_path.write_text(json.dumps(records), encoding="utf-8")
    indexed_count = len(records)
    msg = f"Build complete: {indexed_count} chunks indexed into '{VECTOR_STORE_FILE}'."
    print(msg)
    return records, indexed_count, msg


def retrieve_top_k(
    query: str,
    records: list[dict],
    embeddings: HuggingFaceEmbeddings,
    k: int = 4,
) -> list[dict]:
    """Compute cosine similarity against locally stored vectors."""
    q_vec = np.array(embeddings.embed_query(query), dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return []

    scored = []
    for rec in records:
        d_vec = np.array(rec["embedding"], dtype=np.float32)
        d_norm = np.linalg.norm(d_vec)
        score = float(np.dot(q_vec, d_vec) / (q_norm * d_norm)) if d_norm > 0 else -1.0
        scored.append((score, rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [rec for _, rec in scored[:k]]


def ask_menu(
    question: str,
    records: list[dict],
    embeddings: HuggingFaceEmbeddings,
    llm: ChatOpenAI,
    k: int = 4,
) -> tuple[str, list[dict]]:
    top_docs = retrieve_top_k(question, records, embeddings, k=k)
    context = "\n\n".join(
        f"[Page {doc['metadata'].get('page', '?')}] {doc['text']}" for doc in top_docs
    )

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant for a South Indian & Continental restaurant.
Answer the question using ONLY the provided menu context. Include exact prices in AED
when available. If the information is not in the context, say you don't see it on the menu.

Menu Context:
{context}

Question: {question}
Answer:"""
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, top_docs


@st.cache_resource
def init_rag_resources(rebuild: bool = False):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    records, indexed_count, status_msg = build_or_load_store(
        PDF_PATH, embeddings, rebuild=rebuild
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return embeddings, records, llm, indexed_count, status_msg


def main():
    st.set_page_config(
        page_title="Restaurant Menu RAG",
        page_icon="🍽️",
        layout="centered",
    )
    st.title("🍽️ South Indian & Continental Menu Assistant")
    st.caption("Local vector search + LangChain + OpenAI")

    if not os.getenv("OPENAI_API_KEY"):
        st.error("`OPENAI_API_KEY` is not set. Add it to your `.env` file and restart.")
        st.stop()

    with st.sidebar:
        st.header("Settings & Index Info")
        top_k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=8, value=4)
        if st.button("Rebuild Vector Store"):
            st.cache_resource.clear()
            st.session_state["force_rebuild"] = True
            st.rerun()

    rebuild = st.session_state.pop("force_rebuild", False)

    with st.spinner("Loading embeddings and local vector store..."):
        embeddings, records, llm, indexed_count, status_msg = init_rag_resources(
            rebuild=rebuild
        )

    if indexed_count > 0:
        st.success(f"Build finished: **{indexed_count}** chunks indexed.")
    with st.sidebar:
        st.info(status_msg)

    question = st.text_input(
        "Ask a question about the menu",
        placeholder="e.g., What dosas do you have? How much is Masala Chai?",
    )

    if st.button("Ask", type="primary") or (question and question.strip()):
        cleaned_q = question.strip()
        if not cleaned_q:
            st.warning("Please enter a question.")
            return

        with st.spinner("Searching menu and generating answer..."):
            answer, sources = ask_menu(cleaned_q, records, embeddings, llm, k=top_k)

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Menu Chunks"):
            for idx, doc in enumerate(sources, start=1):
                page_num = doc["metadata"].get("page", "?")
                st.markdown(f"**Chunk {idx} (Page {page_num}):**")
                st.text(doc["text"])


if __name__ == "__main__":
    main()