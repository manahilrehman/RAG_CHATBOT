import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import os
import html
import pandas as pd
import streamlit as st
from rag import build_vector_store, ask_question_with_sources

st.set_page_config(
    page_title="TechMart AI • RAG Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0d4f5c 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.18);
        color: #f8fafc;
    }
    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 750;
        margin: 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-sub {
        margin: 0.35rem 0 0.85rem 0;
        font-size: 0.96rem;
        color: #cbd5e1;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.45);
        color: #6ee7b7;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .dot-pulse {
        width: 8px;
        height: 8px;
        background: #34d399;
        border-radius: 50%;
        display: inline-block;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .tech-badge {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        color: #e2e8f0;
        padding: 0.24rem 0.65rem;
        border-radius: 8px;
        font-size: 0.77rem;
        font-weight: 500;
    }
    .stat-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: left;
    }
    .stat-label {
        font-size: 0.76rem;
        opacity: 0.75;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.2rem;
    }
    .stat-value {
        font-size: 1.35rem;
        font-weight: 700;
    }
    .source-box {
        background: var(--secondary-background-color);
        border-left: 3px solid #0ea5e9;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.5rem;
        font-size: 0.86rem;
    }
    .source-tag {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 600;
        color: #0284c7;
        margin-bottom: 0.25rem;
    }
    .flow-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.7rem;
        margin: 0.75rem 0 1.25rem 0;
    }
    .flow-step {
        background: var(--secondary-background-color);
        border: 1px solid rgba(14, 165, 233, 0.28);
        border-radius: 12px;
        padding: 0.85rem;
    }
    .flow-step-num {
        font-size: 0.72rem;
        font-weight: 700;
        color: #0ea5e9;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .flow-step-title {
        font-size: 0.95rem;
        font-weight: 700;
        margin: 0.2rem 0;
    }
    .flow-step-desc {
        font-size: 0.8rem;
        opacity: 0.82;
        line-height: 1.35;
    }
    .policy-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .policy-title {
        font-weight: 700;
        font-size: 0.96rem;
        color: #0ea5e9;
        margin-bottom: 0.4rem;
    }
    .welcome-box {
        background: var(--secondary-background-color);
        border: 1px dashed rgba(14, 165, 233, 0.4);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_OPTIONS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (Best Quality)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (Ultra Fast)",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B (Balanced)",
}

STARTER_PROMPTS = [
    ("🎮 Gaming Laptop", "Which laptop is best for gaming? Give price and stock."),
    ("🔁 Return Policy", "What is the return policy for electronics like laptops and phones?"),
    ("🚚 Shipping Rules", "How much does shipping cost and when is free shipping available?"),
    ("🎧 Compare Headphones", "Compare Sony WH-1000XM5 and Apple AirPods Max."),
]


@st.cache_resource
def get_vector_store():
    return build_vector_store("data")


@st.cache_data
def load_catalog():
    return pd.read_excel(os.path.join("data", "products.xlsx"))


@st.cache_data
def load_policy_sections():
    with open(os.path.join("data", "policy.txt"), "r", encoding="utf-8") as f:
        raw = f.read().strip()
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    sections = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) > 1:
            sections.append((lines[0], lines[1:]))
    return sections


vector_store = get_vector_store()
catalog_df = load_catalog()
policy_sections = load_policy_sections()
indexed_chunks = getattr(getattr(vector_store, "index", None), "ntotal", 0)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "active_view" not in st.session_state:
    st.session_state.active_view = "💬 AI Assistant"


def render_assistant_meta(meta, show_sources):
    """Display response latency, model name, and retrieved RAG source chunks."""
    if not meta:
        return
    st.caption(
        f"⚡ {meta['latency']:.2f}s • Model: `{meta['model']}` • Retrieved {len(meta['sources'])} chunks"
    )
    if show_sources and meta.get("sources"):
        with st.expander("🔍 View Retrieved RAG Sources"):
            for idx, doc in enumerate(meta["sources"], start=1):
                source_name = os.path.basename(doc.metadata.get("source", "unknown"))
                row_info = (
                    f" • Row {doc.metadata['row']}"
                    if "row" in doc.metadata
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="source-box">
                        <div class="source-tag">Source #{idx} • {html.escape(source_name)}{html.escape(row_info)}</div>
                        <div>{html.escape(doc.page_content)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


with st.sidebar:
    st.markdown("### ⚡ TechMart AI Console")
    st.caption("Retrieval-Augmented Generation powered by Groq LPU & FAISS")

    selected_model = st.selectbox(
        "LLM Model",
        options=list(MODEL_OPTIONS.keys()),
        format_func=lambda m: MODEL_OPTIONS[m],
        index=0,
    )
    top_k = st.slider("Retrieved Context Chunks (Top-K)", min_value=2, max_value=8, value=5)
    show_sources = st.toggle("Show Retrieved RAG Sources", value=True)

    st.divider()
    st.markdown("#### 📊 Knowledge Base")
    c1, c2 = st.columns(2)
    c1.metric("Products", len(catalog_df))
    c2.metric("Chunks", indexed_chunks)
    c3, c4 = st.columns(2)
    c3.metric("In Stock", int((catalog_df["stock"] > 0).sum()))
    c4.metric("Policies", max(len(policy_sections) - 1, 0))

    st.divider()
    st.markdown("#### 💡 Quick Demo Prompts")
    for label, prompt_text in STARTER_PROMPTS:
        if st.button(label, key=f"sidebar_{label}", width="stretch"):
            st.session_state.pending_prompt = prompt_text
            st.session_state.active_view = "💬 AI Assistant"
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-top">
            <h1 class="hero-title">⚡ TechMart AI Knowledge Assistant</h1>
            <span class="status-pill"><span class="dot-pulse"></span> RAG Engine Online</span>
        </div>
        <p class="hero-sub">
            Ask anything about TechMart's product catalog, pricing, live stock, shipping, returns, or warranty policies — grounded directly in company documents.
        </p>
        <div class="badge-row">
            <span class="tech-badge">🧠 {html.escape(selected_model)}</span>
            <span class="tech-badge">🔎 FAISS Vector Store ({indexed_chunks} chunks)</span>
            <span class="tech-badge">📐 TF-IDF Local Embeddings</span>
            <span class="tech-badge">📂 policy.txt + products.xlsx</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_view = st.segmented_control(
    "Navigation",
    options=["💬 AI Assistant", "📦 Product Catalog", "📜 Policies & Architecture"],
    key="active_view",
    label_visibility="collapsed",
)

if active_view == "💬 AI Assistant":
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            """
            <div class="welcome-box">
                <strong>👋 Welcome to TechMart AI!</strong><br>
                Try one of the sample queries below or type your own question about products, pricing, stock, or store policies.
            </div>
            """,
            unsafe_allow_html=True,
        )
        cols = st.columns(len(STARTER_PROMPTS))
        for col, (label, prompt_text) in zip(cols, STARTER_PROMPTS):
            with col:
                if st.button(label, key=f"welcome_{label}", width="stretch"):
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()

    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_meta(msg.get("meta"), show_sources)

    typed_input = st.chat_input("Ask a question about TechMart policies, products, prices, or stock...")
    prompt_to_run = typed_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt_to_run:
        st.session_state.messages.append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching knowledge base & generating answer..."):
                result = ask_question_with_sources(
                    vector_store,
                    prompt_to_run,
                    k=top_k,
                    model_name=selected_model,
                )
            st.markdown(result["answer"])
            render_assistant_meta(result, show_sources)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "meta": result,
            }
        )

elif active_view == "📦 Product Catalog":
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="stat-card"><div class="stat-label">Total Products</div><div class="stat-value">{len(catalog_df)}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="stat-card"><div class="stat-label">Categories</div><div class="stat-value">{catalog_df["Category"].nunique()}</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="stat-card"><div class="stat-label">In Stock Items</div><div class="stat-value">{int((catalog_df["stock"] > 0).sum())}</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="stat-card"><div class="stat-label">Avg Price</div><div class="stat-value">${catalog_df["price"].mean():.2f}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns([2, 1, 1])
    search_term = f1.text_input("Search products, brands, or specs", placeholder="e.g. Apple, RTX 4070, Noise Cancelling...")
    categories = ["All"] + sorted(catalog_df["Category"].dropna().unique().tolist())
    selected_category = f2.selectbox("Category", categories)
    in_stock_only = f3.toggle("In Stock Only", value=False)

    filtered = catalog_df.copy()
    if selected_category != "All":
        filtered = filtered[filtered["Category"] == selected_category]
    if in_stock_only:
        filtered = filtered[filtered["stock"] > 0]
    if search_term.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(search_term.strip(), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config={
            "price": st.column_config.NumberColumn("Price ($)", format="$%.2f"),
            "stock": st.column_config.NumberColumn("Stock", format="%d units"),
        },
    )

else:
    st.markdown("#### ⚙️ RAG Pipeline Architecture")
    st.markdown(
        """
        <div class="flow-grid">
            <div class="flow-step">
                <div class="flow-step-num">Step 01</div>
                <div class="flow-step-title">Data Ingestion</div>
                <div class="flow-step-desc">Loads <code>policy.txt</code> and structured rows from <code>products.xlsx</code>.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Step 02</div>
                <div class="flow-step-title">Text Chunking</div>
                <div class="flow-step-desc">Splits policy & catalog docs with RecursiveCharacterTextSplitter.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Step 03</div>
                <div class="flow-step-title">FAISS Indexing</div>
                <div class="flow-step-desc">Encodes chunks via local TF-IDF vectors into a fast FAISS index.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Step 04</div>
                <div class="flow-step-title">Grounded Answer</div>
                <div class="flow-step-desc">Retrieves Top-K chunks and generates cited responses via Groq LPU.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 📜 Company Policy Knowledge Base")
    left_col, right_col = st.columns(2)
    for idx, (title, bullets) in enumerate(policy_sections):
        target_col = left_col if idx % 2 == 0 else right_col
        bullet_html = "<br>".join(f"• {html.escape(b)}" for b in bullets)
        target_col.markdown(
            f"""
            <div class="policy-card">
                <div class="policy-title">{html.escape(title)}</div>
                <div>{bullet_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
