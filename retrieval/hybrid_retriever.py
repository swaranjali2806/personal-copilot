"""
Hybrid retriever: combines dense vector search (Chroma) with
sparse keyword search (BM25) using LangChain's EnsembleRetriever.

This alone is what separates a toy RAG demo from something that
actually shows retrieval engineering.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pyrefly: ignore [missing-import]
from langchain_community.retrievers import BM25Retriever
try:
    # pyrefly: ignore [missing-import]
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    # pyrefly: ignore [missing-import]
    from langchain_classic.retrievers import EnsembleRetriever

# pyrefly: ignore [missing-import]
from ingestion.build_index import load_existing_vectorstore

# Caches for ultra-fast repeated queries
_cached_ensembles = {}
_cached_docs_by_filter = {}


def clear_retriever_cache():
    """Clears retriever and document caches when documents are re-indexed."""
    global _cached_ensembles, _cached_docs_by_filter
    _cached_ensembles.clear()
    _cached_docs_by_filter.clear()


def get_hybrid_retriever(k=5, vector_weight=0.5, bm25_weight=0.5, source_type: str = None):
    normalized_source = (source_type or "").strip().lower()
    if normalized_source == "all":
        normalized_source = ""
    cache_key = (k, vector_weight, bm25_weight, normalized_source)

    if cache_key in _cached_ensembles:
        return _cached_ensembles[cache_key]

    vectordb = load_existing_vectorstore()

    # Vector (semantic) retriever
    search_kwargs = {"k": k}
    if normalized_source:
        search_kwargs["filter"] = {"source_type": normalized_source}
    vector_retriever = vectordb.as_retriever(search_kwargs=search_kwargs)

    # BM25 (keyword) retriever needs raw docs
    if normalized_source not in _cached_docs_by_filter:
        raw = vectordb.get(include=["documents", "metadatas"])
        from langchain_core.documents import Document
        all_docs = []
        for doc, meta in zip(raw["documents"], raw["metadatas"]):
            if normalized_source:
                if meta.get("source_type", "").lower() != normalized_source:
                    continue
            all_docs.append(Document(page_content=doc, metadata=meta))

        if not all_docs:
            # If filtered docs are empty, fall back to all docs
            if normalized_source:
                all_docs = [
                    Document(page_content=doc, metadata=meta)
                    for doc, meta in zip(raw["documents"], raw["metadatas"])
                ]
            if not all_docs:
                raise ValueError("Vector store is empty. Run ingestion/build_index.py first.")
        _cached_docs_by_filter[normalized_source] = all_docs
    else:
        all_docs = _cached_docs_by_filter[normalized_source]

    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = k

    ensemble = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[vector_weight, bm25_weight],
    )
    _cached_ensembles[cache_key] = ensemble
    return ensemble


def get_filtered_retriever(source_type: str = None, k=5):
    """
    Optional stretch feature: filter retrieval to only one source type,
    e.g. get_filtered_retriever(source_type="pdf")
    """
    vectordb = load_existing_vectorstore()
    search_kwargs = {"k": k}
    if source_type:
        search_kwargs["filter"] = {"source_type": source_type}
    return vectordb.as_retriever(search_kwargs=search_kwargs)
