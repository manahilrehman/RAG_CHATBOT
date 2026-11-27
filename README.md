# ⚡ TechMart AI — Company Knowledge RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangChain**, **FAISS**, **TF-IDF local embeddings**, and **Groq LPU** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) to answer questions grounded in company policies and product catalog data.

## ✨ Features

- **Grounded RAG Pipeline:** Answers strictly from `data/policy.txt` and `data/products.xlsx` with source attribution.
- **Zero-Cost Local Vector Search:** Uses `scikit-learn` TF-IDF vectors indexed in **FAISS** — no external embedding API credits required.
- **Interactive AI Console:** Switch Groq models, adjust `Top-K` retrieved chunks, inspect exact retrieved source chunks & row numbers, and view response latency.
- **Product Catalog Explorer:** Filter and search products by category, keyword, and stock availability.
- **Policies & Architecture View:** Visualizes the RAG pipeline alongside structured company policy cards.

## 📁 Project Structure

```text
rag_chatbot/
├── app.py              # Streamlit UI (Chat Assistant, Catalog Explorer, Policies & Architecture)
├── rag.py              # Document loaders, TF-IDF embeddings, FAISS indexing & Groq RAG chain
├── data/
│   ├── policy.txt      # TechMart store policies (Return, Refund, Shipping, Warranty, Exchange, Support)
│   └── products.xlsx   # 20-item electronics product catalog
├── .env.example        # Environment variable template
├── requirements.txt    # Python dependencies
└── .gitignore
```

## 🚀 Setup & Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/manahilrehman/RAG_CHATBOT.git
   cd RAG_CHATBOT
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```
