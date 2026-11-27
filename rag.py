import os
import time
import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(override=True)


class TfidfEmbeddings(Embeddings):
    """Local TF-IDF embeddings requiring no external API or model download."""

    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.vectorizer.fit(texts)

    def embed_documents(self, texts):
        return self.vectorizer.transform(texts).toarray().astype("float32").tolist()

    def embed_query(self, text):
        return self.vectorizer.transform([text]).toarray()[0].astype("float32").tolist()


def load_excel_documents(file_path):
    """Load each row of an Excel file as a structured LangChain Document."""
    sheets = pd.read_excel(file_path, sheet_name=None)
    docs = []
    for sheet_name, df in sheets.items():
        df = df.dropna(how="all")
        for idx, row in df.iterrows():
            fields = [
                f"{col}: {val}"
                for col, val in row.items()
                if pd.notna(val)
            ]
            if fields:
                docs.append(
                    Document(
                        page_content=" | ".join(fields),
                        metadata={
                            "source": file_path,
                            "sheet": sheet_name,
                            "row": int(idx) + 2,
                        },
                    )
                )
    return docs


def build_vector_store(data_dir="data"):
    txt_loader = TextLoader(os.path.join(data_dir, "policy.txt"), encoding="utf-8")
    xlsx_docs = load_excel_documents(os.path.join(data_dir, "products.xlsx"))

    docs = txt_loader.load() + xlsx_docs

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = TfidfEmbeddings([chunk.page_content for chunk in chunks])
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def ask_question_with_sources(
    vector_store,
    question,
    k=5,
    model_name="openai/gpt-oss-120b",
):
    """Retrieve top-k chunks from FAISS and answer using Groq LLM with metadata."""
    load_dotenv(override=True)
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in .env")

    start_time = time.perf_counter()
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    prompt = ChatPromptTemplate.from_template(
        """You are TechMart AI, a helpful and concise company knowledge assistant.
Answer using ONLY the context below. Format lists or comparisons cleanly with bullet points when helpful.
If the answer is not in the context, say "I don't know based on the available company knowledge."

Context:
{context}

Question: {question}"""
    )

    llm = ChatOpenAI(
        model=model_name,
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
    )
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    elapsed = time.perf_counter() - start_time

    return {
        "answer": response.content,
        "sources": relevant_docs,
        "latency": elapsed,
        "model": model_name,
    }


def ask_question(vector_store, question, k=5, model_name="openai/gpt-oss-120b"):
    return ask_question_with_sources(
        vector_store, question, k=k, model_name=model_name
    )["answer"]