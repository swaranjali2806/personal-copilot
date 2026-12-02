# 🧠 Personal Knowledge Co-Pilot

A multi-source RAG assistant over your own PDFs, Markdown notes, bookmarks, and YouTube transcripts — with hybrid retrieval (vector + BM25), inline source citations, and conversational memory.

## Architecture

```
data/ (your raw files)
   ├── pdfs/*.pdf
   ├── markdown/*.md
   ├── bookmarks/bookmarks.csv   (columns: title,url,note)
   └── (YouTube video IDs passed directly, no folder needed)
        │
        ▼
ingestion/loaders.py        → parses every source into Documents w/ metadata
        │
        ▼
ingestion/build_index.py    → chunks (RecursiveCharacterTextSplitter)
                               → embeds (BAAI/bge-small-en-v1.5, local & free)
                               → stores in ChromaDB (chroma_db/)
        │
        ▼
retrieval/hybrid_retriever.py → EnsembleRetriever(vector + BM25), 50/50 weighted
        │
        ▼
chains/rag_chain.py         → Groq LLM (llama-3.1-8b-instant) generates
                               cited answers using chat history
        │
        ▼
app.py                      → Gradio chat UI with a live "Sources used" panel
```

## Setup (run these once)

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Groq API key (free at https://console.groq.com/keys)
cp .env.example .env
# then edit .env and paste your key in place of "your_groq_key_here"
```

## Add your data

Drop files into these folders before building the index:

- `data/pdfs/` — any PDFs (lecture notes, saved papers, reports)
- `data/markdown/` — exported Notion/Obsidian notes (.md files)
- `data/bookmarks/bookmarks.csv` — CSV with columns `title,url,note`
- YouTube: open `ingestion/build_index.py` and add video IDs to the `youtube_ids` list (the part of the URL after `?v=`)

**Don't have real data yet?** Even 2-3 PDFs and a couple of markdown notes is enough for a working demo. Quality of the demo scales with how "yours" the data is.

## Build the index

```bash
python ingestion/build_index.py
```

You should see output like:
```
[loaders] Loaded 12 pages from PDFs in data/pdfs
[loaders] Loaded 4 markdown docs from data/markdown
[build_index] Split 16 docs into 43 chunks
[build_index] Vector store persisted at chroma_db
✅ Index built successfully. Run app.py to chat with your data.
```

## Run the app

```bash
python app.py
```

Open the local URL Gradio prints (usually `http://127.0.0.1:7860`) and start asking questions. Every answer will show a "Sources" panel citing exactly which file/page/video the answer came from.

## Re-indexing

If you add new files, just re-run `python ingestion/build_index.py` — it rebuilds the whole index. (For a 2-day project, a full rebuild is simpler and more reliable than incremental updates.)

## Swapping Groq → Gemini

In `chains/rag_chain.py`, replace:
```python
from langchain_groq import ChatGroq
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)
```
with:
```python
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)
```
(and add `langchain-google-genai` to requirements.txt, plus `GOOGLE_API_KEY` to `.env`)

## What makes this "not just a toy RAG demo"

- **Heterogeneous data**: 4 different source types with preserved metadata, not one clean PDF
- **Hybrid retrieval**: BM25 (keyword) + vector (semantic) via `EnsembleRetriever` — catches both exact-term matches and paraphrased questions
- **Grounded citations**: every answer cites `[source_name, source_type]`, and the UI shows the actual retrieved snippet
- **Conversational memory**: follow-up questions work without repeating context

## Stretch goals (if you finish early)

- Cross-encoder reranking on top of the hybrid retriever (biggest quality jump for least code — `sentence-transformers.CrossEncoder`)
- `MultiQueryRetriever` to auto-rephrase vague questions
- Dropdown filter in the UI to search only one `source_type` (helper already stubbed in `retrieval/hybrid_retriever.py` as `get_filtered_retriever`)
