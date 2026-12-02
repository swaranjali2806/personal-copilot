"""
Chunk loaded documents and build/persist the Chroma vector store.
Run this file directly to (re)build the index from everything in data/.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from ingestion.loaders import load_all

CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # small, fast, local, free

_embeddings_cache = None
_vectorstore_cache = None


def get_embeddings():
    """Returns a cached singleton of HuggingFaceEmbeddings to avoid reloading model weights."""
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings_cache


def invalidate_vectorstore_cache():
    """Clears cached vectorstore reference after rebuild or updates."""
    global _vectorstore_cache
    _vectorstore_cache = None


def chunk_documents(docs, chunk_size=700, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    return chunks


def build_vectorstore(chunks, persist_directory=CHROMA_DIR):
    global _vectorstore_cache
    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    _vectorstore_cache = vectordb
    # Also invalidate retrieval cache
    try:
        from retrieval.hybrid_retriever import clear_retriever_cache
        clear_retriever_cache()
    except Exception:
        pass
    return vectordb


def load_existing_vectorstore(persist_directory=CHROMA_DIR, force_reload=False):
    global _vectorstore_cache
    if _vectorstore_cache is None or force_reload:
        embeddings = get_embeddings()
        _vectorstore_cache = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    return _vectorstore_cache


if __name__ == "__main__":
    # Optional: pass YouTube video IDs here, e.g. ["dQw4w9WgXcQ"]
    youtube_ids = []

    docs = load_all(data_dir="data", youtube_video_ids=youtube_ids)

    if not docs:
        print("\n⚠️  No documents found! Drop files into:")
        print("   data/pdfs/*.pdf")
        print("   data/markdown/*.md")
        print("   data/bookmarks/bookmarks.csv  (columns: title,url,note)")
        sys.exit(1)

    chunks = chunk_documents(docs)
    build_vectorstore(chunks)
    print("\n✅ Index built successfully. Run app.py to chat with your data.")
