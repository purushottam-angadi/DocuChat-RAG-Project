import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuChat AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #0b0f1a;
    --surface:   #111827;
    --surface2:  #1a2235;
    --border:    #1f2d45;
    --accent:    #38bdf8;
    --accent2:   #818cf8;
    --gold:      #f59e0b;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --success:   #34d399;
    --danger:    #f87171;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; padding-bottom: 2rem !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem !important; }

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    position: relative;
}
.hero-eyebrow {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.6rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.6rem, 6vw, 4.2rem);
    font-weight: 800;
    line-height: 1.05;
    background: linear-gradient(135deg, #e2e8f0 0%, var(--accent) 55%, var(--accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem;
}
.hero-sub {
    font-size: 1.05rem;
    color: var(--muted);
    font-weight: 300;
    margin-bottom: 0.2rem;
}
.hero-divider {
    width: 60px;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 2px;
    margin: 1.2rem auto 0;
}

/* ── Cards / panels ── */
.panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.panel-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 1rem;
}

/* ── Chat bubbles ── */
.chat-wrap { display: flex; flex-direction: column; gap: 1rem; }

.msg-user {
    align-self: flex-end;
    background: linear-gradient(135deg, #0f4c81, #1e3a5f);
    border: 1px solid #1e4976;
    border-radius: 18px 18px 4px 18px;
    padding: 0.85rem 1.1rem;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.55;
}
.msg-ai {
    align-self: flex-start;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 18px 18px 18px 4px;
    padding: 0.85rem 1.1rem;
    max-width: 82%;
    font-size: 0.95rem;
    line-height: 1.6;
}
.msg-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.msg-label-user { color: var(--accent); }
.msg-label-ai   { color: var(--accent2); }

/* ── Source pills ── */
.sources-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.7rem; }
.source-pill {
    font-size: 0.68rem;
    font-weight: 500;
    padding: 0.2rem 0.6rem;
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 20px;
    color: var(--accent);
    white-space: nowrap;
}

/* ── Status badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.75rem;
    font-weight: 500;
    padding: 0.28rem 0.75rem;
    border-radius: 20px;
}
.badge-ok  { background: rgba(52,211,153,0.1); border: 1px solid rgba(52,211,153,0.3); color: var(--success); }
.badge-warn{ background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.3); color: var(--gold); }
.badge-err { background: rgba(248,113,113,0.1); border: 1px solid rgba(248,113,113,0.3); color: var(--danger); }

/* ── Streamlit widget overrides ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #0b0f1a !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.06em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.4rem !important;
    transition: opacity 0.2s, transform 0.15s !important;
}
.stButton > button:hover { opacity: 0.88 !important; transform: translateY(-1px) !important; }

.stFileUploader {
    background: var(--surface2) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 0.8rem !important;
}
.stFileUploader:hover { border-color: var(--accent) !important; }

[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.6rem !important;
    font-weight: 800 !important;
    color: var(--accent) !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.75rem !important; }

.stProgress > div > div > div { background: linear-gradient(90deg, var(--accent), var(--accent2)) !important; }

div[data-testid="stExpander"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

hr { border-color: var(--border) !important; }

/* Scrollable chat area */
.chat-scroll {
    max-height: 55vh;
    overflow-y: auto;
    padding-right: 4px;
    scrollbar-width: thin;
    scrollbar-color: var(--border) transparent;
}
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ─────────────────────────────────────────────────
for key, default in {
    "messages": [],
    "vectorstore": None,
    "db_ready": False,
    "doc_count": 0,
    "chunk_count": 0,
    "doc_name": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Cached model loaders ───────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource(show_spinner=False)
def load_llm():
    return ChatMistralAI(model="mistral-small-2603")


# ── Hero header ────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">✦ Retrieval-Augmented Generation</div>
    <div class="hero-title">DocuMind AI</div>
    <div class="hero-sub">Upload a PDF · Ask anything · Get precise answers</div>
    <div class="hero-divider"></div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="panel-title">📂 Document Ingestion</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        help="Supported: single PDF up to 200 MB",
    )

    st.markdown("---")

    if uploaded_file and st.button("⚡  Build Knowledge Base", use_container_width=True):
        with st.spinner("Processing your document…"):
            try:
                # Save to temp file
                suffix = ".pdf"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                # Load
                loader = PyPDFLoader(tmp_path)
                docs   = loader.load()

                # Split
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                )
                chunks = splitter.split_documents(docs)

                # Embed
                progress = st.progress(0, text="Embedding chunks…")
                embeddings = load_embeddings()
                progress.progress(50, text="Building vector store…")

                vs = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory="chroma_db",
                )
                progress.progress(100, text="Done!")

                # Update state
                st.session_state.vectorstore = vs
                st.session_state.db_ready    = True
                st.session_state.doc_count   = len(docs)
                st.session_state.chunk_count = len(chunks)
                st.session_state.doc_name    = uploaded_file.name
                st.session_state.messages    = []

                os.unlink(tmp_path)
                st.success("Knowledge base ready!")

            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")

    # Stats
    if st.session_state.db_ready:
        st.markdown('<div class="panel-title">📊 Stats</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Pages",  st.session_state.doc_count)
        c2.metric("Chunks", st.session_state.chunk_count)
        st.markdown(
            f'<div class="badge badge-ok">✓ {st.session_state.doc_name}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="badge badge-warn">⚠ No document loaded</div>',
            unsafe_allow_html=True,
        )

    # Clear chat
    st.markdown("---")
    if st.button("🗑  Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main chat area ─────────────────────────────────────────────────────────
col_chat, = st.columns([1])

with col_chat:
    st.markdown('<div class="panel-title">💬 Conversation</div>', unsafe_allow_html=True)

    # Render history
    if st.session_state.messages:
        bubble_html = '<div class="chat-scroll"><div class="chat-wrap">'
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                bubble_html += f"""
                <div class="msg-user">
                    <div class="msg-label msg-label-user">You</div>
                    {msg['content']}
                </div>"""
            else:
                sources_html = ""
                if msg.get("sources"):
                    pills = "".join(
                        f'<span class="source-pill">p.{s}</span>'
                        for s in msg["sources"]
                    )
                    sources_html = f'<div class="sources-row">{pills}</div>'
                bubble_html += f"""
                <div class="msg-ai">
                    <div class="msg-label msg-label-ai">DocuMind</div>
                    {msg['content']}
                    {sources_html}
                </div>"""
        bubble_html += "</div></div>"
        st.markdown(bubble_html, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#334155;">
            <div style="font-size:2.5rem; margin-bottom:0.8rem;">🧠</div>
            <div style="font-family:'Syne',sans-serif; font-size:1.1rem; font-weight:600; color:#475569;">
                Ready when you are
            </div>
            <div style="font-size:0.88rem; color:#334155; margin-top:0.4rem;">
                Upload a PDF and start asking questions
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Input row
    st.markdown("<br>", unsafe_allow_html=True)
    with st.container():
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            query = st.text_input(
                "Ask a question",
                placeholder="e.g. What is backpropagation?",
                label_visibility="collapsed",
                key="query_input",
            )
        with btn_col:
            send = st.button("Ask →", use_container_width=True)





# ── Query handler ──────────────────────────────────────────────────────────
if send and query.strip():
    if not st.session_state.db_ready or st.session_state.vectorstore is None:
        st.warning("⚠ Please upload and build the knowledge base first.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})

        with st.spinner("Thinking…"):
            try:
                vs = st.session_state.vectorstore
                retriever = vs.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 4, "fetch_k": 12, "lambda_mult": 0.5},
                )
                docs    = retriever.invoke(query)
                context = "\n\n".join([d.page_content for d in docs])

                prompt_template = ChatPromptTemplate.from_messages([
                    ("system",
                     "You are a helpful assistant that answers questions based on the provided context. "
                     "If you cannot find the answer in the context, say you don't know."),
                    ("human", "Context:\n{context}\n\nQuestion: {question}"),
                ])

                llm      = load_llm()
                final_p  = prompt_template.invoke({"context": context, "question": query})
                response = llm.invoke(final_p)
                answer   = response.content

                # Extract page numbers for pills
                pages = sorted({
                    d.metadata.get("page", "?") + 1
                    for d in docs
                    if d.metadata.get("page") is not None
                })

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": pages,
                })


            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠ Something went wrong: {e}",
                    "sources": [],
                })

        st.rerun()