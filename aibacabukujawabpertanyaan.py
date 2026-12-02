import gc
import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ==============================================================================
# KONFIGURASI HALAMAN WEB (STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="AI Document Q&A (Transformer RAG)",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)")
st.markdown("""
** Irwan Abdullah, Modul Praktikum Kecerdasan Buatan**  
Sistem ini menggunakan arsitektur **Transformer Encoder** (*MiniLM*) untuk pencarian semantik 
dan **Transformer Encoder-Decoder** (*Flan-T5*) untuk generasi jawaban berdasarkan dokumen.
""")

# ==============================================================================
# FUNGSI PEMUATAN MODEL TRANSFORMER (OPTIMASI HEMAT RAM)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model Transformer Encoder...")
def load_embedding_model():
    """
    Menggunakan all-MiniLM-L6-v2 (~80 MB) agar sangat ringan di RAM Streamlit Cloud.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"}
    )

@st.cache_resource(show_spinner="Memuat model Transformer Generator (Flan-T5)...")
def load_llm_model():
    """
    Menggunakan google/flan-t5-small (~300 MB) dengan low_cpu_mem_usage=True
    agar aman di batas RAM 1 GB Streamlit Community Cloud.
    """
    model_id = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        low_cpu_mem_usage=True
    )

    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.2,
        do_sample=True
    )
    return HuggingFacePipeline(pipeline=pipe)

# ==============================================================================
# FUNGSI PEMROSESAN DOKUMEN (PDF, WORD, TXT)
# ==============================================================================
def process_uploaded_files(uploaded_files):
    """
    Membaca file PDF, DOCX, atau TXT, mengekstrak teks, dan memecahnya menjadi chunks.
    """
    all_documents = []

    for uploaded_file in uploaded_files:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            if file_extension == ".pdf":
                loader = PyPDFLoader(tmp_file_path)
            elif file_extension == ".docx":
                loader = Docx2txtLoader(tmp_file_path)
            elif file_extension == ".txt":
                loader = TextLoader(tmp_file_path, encoding="utf-8")
            else:
                st.warning(f"Format file {uploaded_file.name} tidak didukung.")
                continue

            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
            all_documents.extend(docs)

        except Exception as e:
            st.error(f"Gagal membaca file {uploaded_file.name}: {e}")
        finally:
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=80,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(all_documents)
    return chunks

# ==============================================================================
# ANTARMUKA PENGGUNA (SIDEBAR & MAIN AREA)
# ==============================================================================
with st.sidebar:
    st.header("1. Unggah Data Referensi")
    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    process_btn = st.button("Proses & Latih Pengetahuan AI", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### Parameter Teknis")
    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)",
        min_value=1, max_value=4, value=2,
        help="Jumlah paragraf paling relevan yang diambil dari Vector DB (nilai 2-3 paling hemat memori)."
    )

    if st.button("Reset Riwayat Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# Inisialisasi Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Proses saat tombol ditekan
if process_btn:
    if not uploaded_files:
        st.sidebar.error("Silakan unggah minimal satu dokumen terlebih dahulu.")
    else:
        with st.spinner("Membaca dokumen, membuat chunks, dan menghitung vektor embedding..."):
            chunks = process_uploaded_files(uploaded_files)
            if not chunks:
                st.sidebar.error("Tidak ada teks yang berhasil diekstrak dari dokumen.")
            else:
                embeddings = load_embedding_model()
                st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
                gc.collect()
                st.sidebar.success(
                    f"Berhasil memproses {len(chunks)} potongan teks dari {len(uploaded_files)} dokumen!"
                )

# Area Utama: Tanya Jawab
st.header("2. Ajukan Pertanyaan ke Dokumen")

if st.session_state.vector_store is None:
    st.info("Silakan unggah dokumen (PDF/Word/TXT) dan klik **'Proses & Latih Pengetahuan AI'** pada panel sebelah kiri untuk memulai.")
else:
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if "sources" in chat:
                with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                    for idx, src in enumerate(chat["sources"]):
                        st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}`):")
                        st.caption(src.page_content)

    user_question = st.chat_input("Tanyakan sesuatu berdasarkan isi dokumen Anda...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Mencari konteks relevan & menyusun jawaban..."):
                llm = load_llm_model()

                prompt_template = """Answer the question based strictly on the context below. If the answer is not in the context, say "Informasi tidak ditemukan di dokumen."

Context:
{context}

Question: {question}
Answer:"""
                PROMPT = PromptTemplate(
                    template=prompt_template, input_variables=["context", "question"]
                )

                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=st.session_state.vector_store.as_retriever(search_kwargs={"k": top_k}),
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": PROMPT}
                )

                response = qa_chain.invoke({"query": user_question})
                answer = response["result"]
                source_docs = response["source_documents"]

                st.markdown(answer)

                with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                    for idx, src in enumerate(source_docs):
                        st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src.metadata.get('source', 'Unknown')}`):")
                        st.caption(src.page_content)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_docs
                })
                gc.collect()
