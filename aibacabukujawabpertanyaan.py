import gc
import os
import re
import tempfile
import numpy as np
import pandas as pd
import faiss
import streamlit as st
from pypdf import PdfReader
import docx2txt
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# ==============================================================================
# KONFIGURASI HALAMAN WEB (STREAMLIT)
# ==============================================================================
st.set_page_config(
    page_title="AI Document Q&A & Evaluasi RAG",
    page_icon="🎓",
    layout="wide"
)

# ==============================================================================
# CUSTOM CSS UNTUK DESAIN MODERN, KONTRAS TAJAM & CLEAN LIGHT UI
# ==============================================================================
st.markdown("""
<style>
    .stApp {
        background-color: #F8FAFC;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .hero-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
        margin-bottom: 1.5rem;
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.18);
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.3px;
        margin-bottom: 0.75rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #E0E7FF;
        margin: 0;
        line-height: 1.5;
    }
    .status-ready-badge {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
        padding: 0.6rem 0.9rem;
        border-radius: 10px;
        font-size: 0.88rem;
        font-weight: 600;
        text-align: center;
        margin-top: 0.65rem;
        box-shadow: 0 1px 3px rgba(6, 95, 70, 0.08);
    }
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    [data-testid="stChatMessageAvatarAssistant"] {
        background-color: #DBEAFE !important;
        border: 1px solid #93C5FD !important;
        color: #1E3A8A !important;
    }
    [data-testid="stChatMessageAvatarUser"] {
        background-color: #F1F5F9 !important;
        border: 1px solid #CBD5E1 !important;
        color: #334155 !important;
    }
    [data-testid="stChatInput"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #2563EB !important;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.16) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
    }
</style>
""", unsafe_allow_html=True)

# Header Utama Modern
st.markdown("""
<div class="hero-card">
    <div class="hero-badge">Irwan Abdullah | 261012000078 | S2 Teknik Informatika UNPAM • Modul Praktikum Kecerdasan Buatan</div>
    <div class="hero-title">🤖 Sistem Tanya Jawab Dokumen Berbasis Transformer (RAG)</div>
    <div class="hero-subtitle">
        Arsitektur <strong>Transformer Encoder</strong> (<em>MiniLM</em>) & <strong>Transformer Encoder-Decoder</strong> (<em>Flan-T5</em>) 
        dilengkapi Modul Evaluasi Kesesuaian Jawaban berbasis <strong>Naive Bayes</strong> & <strong>SVM</strong>.
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# FUNGSI PEMUATAN MODEL TRANSFORMER
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model Transformer Encoder...")
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

@st.cache_resource(show_spinner="Memuat model Transformer Generator (Flan-T5)...")
def load_llm_model():
    model_id = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        low_cpu_mem_usage=True
    )
    return tokenizer, model

# ==============================================================================
# FUNGSI EKSTRAKSI TEKS, CHUNKING & GENERASI JAWABAN RAG
# ==============================================================================
def split_text_chunks(text, chunk_size=450, overlap=80):
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def process_uploaded_files(uploaded_files):
    all_chunks = []
    for uploaded_file in uploaded_files:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            raw_text = ""
            if file_extension == ".pdf":
                reader = PdfReader(tmp_file_path)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        raw_text += extracted + "\n"
            elif file_extension == ".docx":
                raw_text = docx2txt.process(tmp_file_path) or ""
            elif file_extension == ".txt":
                with open(tmp_file_path, "r", encoding="utf-8", errors="ignore") as f:
                    raw_text = f.read()
            else:
                st.warning(f"Format file {uploaded_file.name} tidak didukung.")
                continue

            text_chunks = split_text_chunks(raw_text)
            for chunk in text_chunks:
                all_chunks.append({
                    "content": chunk,
                    "source": uploaded_file.name
                })
        except Exception as e:
            st.error(f"Gagal membaca file {uploaded_file.name}: {e}")
        finally:
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)
    return all_chunks

def ask_rag_system(question, top_k):
    embed_model = load_embedding_model()
    query_vector = embed_model.encode([question], convert_to_numpy=True).astype("float32")

    k = min(top_k, len(st.session_state.doc_chunks))
    _, indices = st.session_state.faiss_index.search(query_vector, k)
    retrieved_docs = [st.session_state.doc_chunks[i] for i in indices[0]]
    context_text = "\n\n".join([doc["content"] for doc in retrieved_docs])

    tokenizer, llm_model = load_llm_model()
    prompt = (
        f"Answer the question based strictly on the context below. "
        f"If the answer is not in the context, say 'Informasi tidak ditemukan di dokumen.'\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\nAnswer:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = llm_model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.2,
        do_sample=True
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer, retrieved_docs

# Inisialisasi Session State
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "doc_chunks" not in st.session_state:
    st.session_state.doc_chunks = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_info" not in st.session_state:
    st.session_state.processed_info = ""

# ==============================================================================
# SIDEBAR: UNGGAH DOKUMEN & PARAMETER
# ==============================================================================
with st.sidebar:
    st.markdown("### 📂 1. Unggah Data Referensi")
    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    process_btn = st.button("Proses & Latih Pengetahuan AI", type="primary", use_container_width=True)

    if process_btn:
        if not uploaded_files:
            st.error("Silakan unggah minimal satu dokumen terlebih dahulu.")
        else:
            with st.spinner("Membaca dokumen & menghitung vektor embedding..."):
                chunks = process_uploaded_files(uploaded_files)
                if not chunks:
                    st.error("Tidak ada teks yang berhasil diekstrak dari dokumen.")
                else:
                    embed_model = load_embedding_model()
                    texts = [item["content"] for item in chunks]
                    embeddings = embed_model.encode(texts, convert_to_numpy=True).astype("float32")

                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatL2(dimension)
                    index.add(embeddings)

                    st.session_state.faiss_index = index
                    st.session_state.doc_chunks = chunks
                    st.session_state.processed_info = f"✅ Dokumen Aktif & Siap ({len(chunks)} bagian)"
                    gc.collect()

    if st.session_state.faiss_index is not None:
        st.markdown(
            f'<div class="status-ready-badge">{st.session_state.processed_info}</div>',
            unsafe_allow_html=True
        )

    st.divider()
    st.markdown("### ⚙️ Parameter Teknis")
    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)",
        min_value=1, max_value=4, value=2,
        help="Jumlah paragraf paling relevan yang diambil dari Vector DB (minimal 1)."
    )

    if st.button("Reset Riwayat Chat", type="secondary", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ==============================================================================
# TAB UTAMA: TANYA JAWAB & EVALUASI NAIVE BAYES vs SVM
# ==============================================================================
tab1, tab2 = st.tabs([
    "💬 2. Tanya Jawab Dokumen (RAG)",
    "🧪 3. Uji Akurasi 20 Pertanyaan & Confusion Matrix (Naive Bayes vs SVM)"
])

with tab1:
    if st.session_state.faiss_index is None:
        st.info("Silakan unggah dokumen (PDF/Word/TXT) dan klik **'Proses & Latih Pengetahuan AI'** pada panel sebelah kiri untuk memulai.")
    else:
        for chat in st.session_state.chat_history:
            with st.chat_message(chat["role"]):
                st.markdown(chat["content"])
                if "sources" in chat:
                    with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                        for idx, src in enumerate(chat["sources"]):
                            st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src['source']}`):")
                            st.caption(src["content"])

        user_question = st.chat_input("Tanyakan sesuatu berdasarkan isi dokumen Anda...")

        if user_question:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Mencari konteks relevan & menyusun jawaban..."):
                    answer, retrieved_docs = ask_rag_system(user_question, top_k)
                    st.markdown(answer)

                    with st.expander("Lihat Sumber Referensi (Konteks Transformer)"):
                        for idx, src in enumerate(retrieved_docs):
                            st.markdown(f"**Kutipan {idx+1}** (Sumber: `{src['source']}`):")
                            st.caption(src["content"])

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved_docs
                    })
                    gc.collect()

with tab2:
    st.markdown("### 📊 Evaluasi Kesesuaian Pertanyaan & Jawaban (Naive Bayes vs SVM)")
    st.markdown(
        "Uji **20 pertanyaan** terhadap dokumen yang telah diunggah. Sistem akan membangkitkan jawaban RAG, "
        "lalu mengevaluasi kesesuaiannya menggunakan klasifikasi **Multinomial Naive Bayes** dan **Support Vector Machine (SVM)** "
        "dengan validasi silang (*5-Fold Cross-Validation*) untuk menghasilkan **Akurasi** dan **Confusion Matrix**."
    )

    if st.session_state.faiss_index is None:
        st.warning("⚠️ Unggah dan proses dokumen referensi di panel kiri terlebih dahulu sebelum menjalankan uji 20 pertanyaan.")
    else:
        # Template 20 pertanyaan default (bisa langsung diedit di tabel atau upload CSV)
        default_data = pd.DataFrame({
            "No": list(range(1, 21)),
            "Pertanyaan": [
                f"Pertanyaan uji ke-{i} dari isi dokumen?" if i <= 15
                else f"Pertanyaan di luar topik dokumen ke-{i} (misal: resep masakan)?"
                for i in range(1, 21)
            ],
            "Label_Aktual (1=Sesuai, 0=Tidak)": [1]*15 + [0]*5
        })

        uploaded_csv = st.file_uploader(
            "Opsional: Unggah file CSV berisi kolom 'Pertanyaan' dan 'Label_Aktual' (atau edit langsung tabel di bawah)",
            type=["csv"]
        )

        if uploaded_csv is not None:
            try:
                df_input = pd.read_csv(uploaded_csv)
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")
                df_input = default_data
        else:
            df_input = default_data

        st.markdown("**Daftar 20 Pertanyaan Uji (Klik sel pada tabel untuk mengedit pertanyaan sesuai dokumen Anda):**")
        edited_df = st.data_editor(
            df_input,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True
        )

        run_eval_btn = st.button("🚀 Jalankan Uji 20 Pertanyaan & Hitung Confusion Matrix", type="primary")

        if run_eval_btn:
            questions = edited_df["Pertanyaan"].astype(str).tolist()
            y_true = edited_df.iloc[:, -1].astype(int).values

            if len(np.unique(y_true)) < 2:
                st.error("⚠️ Label Aktual harus memiliki minimal 2 kelas berbeda (angka 1 untuk Sesuai dan 0 untuk Tidak Sesuai) agar Naive Bayes dan SVM dapat menghitung Confusion Matrix.")
            else:
                rag_answers = []
                combined_texts = []

                progress_bar = st.progress(0, text="Memproses 20 pertanyaan dengan model RAG...")
                for idx, q in enumerate(questions):
                    ans, docs = ask_rag_system(q, top_k)
                    rag_answers.append(ans)
                    context_snippet = " ".join([d["content"] for d in docs])
                    # Gabungan fitur teks: Pertanyaan + Jawaban RAG + Konteks Dokumen
                    combined_texts.append(f"{q} {ans} {context_snippet}")
                    progress_bar.progress((idx + 1) / len(questions), text=f"Memproses pertanyaan {idx+1}/{len(questions)}...")

                # Ekstraksi Fitur TF-IDF
                vectorizer = TfidfVectorizer(max_features=500)
                X_tfidf = vectorizer.fit_transform(combined_texts)

                # Jumlah fold menyesuaikan jumlah kelas minoritas (maksimal 5-fold)
                min_class_count = np.min(np.bincount(y_true))
                n_splits = min(5, max(2, min_class_count))
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

                # 1. Algoritma Naive Bayes
                nb_model = MultinomialNB()
                y_pred_nb = cross_val_predict(nb_model, X_tfidf, y_true, cv=cv)
                acc_nb = accuracy_score(y_true, y_pred_nb) * 100
                cm_nb = confusion_matrix(y_true, y_pred_nb, labels=[1, 0])

                # 2. Algoritma Support Vector Machine (SVM)
                svm_model = SVC(kernel="linear", C=1.0, random_state=42)
                y_pred_svm = cross_val_predict(svm_model, X_tfidf, y_true, cv=cv)
                acc_svm = accuracy_score(y_true, y_pred_svm) * 100
                cm_svm = confusion_matrix(y_true, y_pred_svm, labels=[1, 0])

                st.success("✅ Pengujian 20 Pertanyaan Selesai!")

                # Ringkasan Metrik Perbandingan
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        label="Akurasi Naive Bayes (MultinomialNB)",
                        value=f"{acc_nb:.2f}%",
                        delta=f"Precision: {precision_score(y_true, y_pred_nb, zero_division=0)*100:.1f}% | Recall: {recall_score(y_true, y_pred_nb, zero_division=0)*100:.1f}%"
                    )
                    st.markdown("**Confusion Matrix — Naive Bayes**")
                    df_cm_nb = pd.DataFrame(
                        cm_nb,
                        index=["Aktual: Sesuai (1)", "Aktual: Tidak Sesuai (0)"],
                        columns=["Prediksi: Sesuai (1)", "Prediksi: Tidak Sesuai (0)"]
                    )
                    st.table(df_cm_nb)

                with col2:
                    st.metric(
                        label="Akurasi Support Vector Machine (SVM)",
                        value=f"{acc_svm:.2f}%",
                        delta=f"Precision: {precision_score(y_true, y_pred_svm, zero_division=0)*100:.1f}% | Recall: {recall_score(y_true, y_pred_svm, zero_division=0)*100:.1f}%"
                    )
                    st.markdown("**Confusion Matrix — SVM (Linear Kernel)**")
                    df_cm_svm = pd.DataFrame(
                        cm_svm,
                        index=["Aktual: Sesuai (1)", "Aktual: Tidak Sesuai (0)"],
                        columns=["Prediksi: Sesuai (1)", "Prediksi: Tidak Sesuai (0)"]
                    )
                    st.table(df_cm_svm)

                # Tabel Rincian Hasil per Pertanyaan
                st.markdown("### 📋 Rincian Hasil Prediksi per Pertanyaan")
                result_df = pd.DataFrame({
                    "No": range(1, len(questions) + 1),
                    "Pertanyaan": questions,
                    "Jawaban_RAG": rag_answers,
                    "Label_Aktual": y_true,
                    "Prediksi_Naive_Bayes": y_pred_nb,
                    "Prediksi_SVM": y_pred_svm
                })
                st.dataframe(result_df, use_container_width=True, hide_index=True)
                gc.collect()
