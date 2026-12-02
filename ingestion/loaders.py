"""
Loaders for each data source type in the Personal Knowledge Co-Pilot.
Every loader returns a list of langchain_core.documents.Document objects
with consistent metadata: source_type, source_name, date_added.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import glob
import datetime
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader


def _now():
    return datetime.datetime.now().isoformat()


def load_pdfs(folder_path: str) -> list[Document]:
    """Load every PDF in a folder. Each page becomes its own Document."""
    docs = []
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    for path in pdf_files:
        try:
            loader = PyPDFLoader(path)
            pages = loader.load()
            fname = os.path.basename(path)
            for i, page in enumerate(pages):
                page.metadata.update({
                    "source_type": "pdf",
                    "source_name": fname,
                    "page": i + 1,
                    "date_added": _now(),
                })
                docs.append(page)
        except Exception:
            pass
    return docs


def load_markdown(folder_path: str) -> list[Document]:
    """Load every .md file in a folder (Notion/Obsidian export style)."""
    docs = []
    md_files = glob.glob(os.path.join(folder_path, "**/*.md"), recursive=True)
    for path in md_files:
        try:
            loader = UnstructuredMarkdownLoader(path)
            loaded = loader.load()
            fname = os.path.basename(path)
            for d in loaded:
                d.metadata.update({
                    "source_type": "markdown_note",
                    "source_name": fname,
                    "date_added": _now(),
                })
            docs.extend(loaded)
        except Exception:
            pass
    return docs


def load_bookmarks_csv(csv_path: str) -> list[Document]:
    """
    Load bookmarks from a CSV export with columns: title, url, note (optional).
    Most browsers can export bookmarks to CSV via extensions, or you can
    hand-build one: title,url,note
    """
    docs = []
    if not os.path.exists(csv_path):
        return docs

    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                title = row.get("title", "").strip()
                url = row.get("url", "").strip()
                note = row.get("note", "").strip()
                content = f"Bookmark: {title}\nURL: {url}\nNote: {note}"
                docs.append(Document(
                    page_content=content,
                    metadata={
                        "source_type": "bookmark",
                        "source_name": title or url,
                        "url": url,
                        "date_added": _now(),
                    }
                ))
    except Exception:
        pass
    return docs


def load_youtube_transcript(video_id: str, title: str = None) -> list[Document]:
    """
    Load a transcript for a single YouTube video by its video ID
    (the part after ?v= in the URL).
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            transcript = YouTubeTranscriptApi.get_transcript(video_id)
        elif hasattr(YouTubeTranscriptApi, "fetch"):
            api = YouTubeTranscriptApi()
            transcript = api.fetch(video_id)
        else:
            api = YouTubeTranscriptApi()
            transcript = api.fetch(video_id)
    except Exception:
        return []

    chunks_text = []
    for chunk in transcript:
        if isinstance(chunk, dict) and "text" in chunk:
            chunks_text.append(chunk["text"])
        elif hasattr(chunk, "text"):
            chunks_text.append(chunk.text)
        else:
            chunks_text.append(str(chunk))

    full_text = " ".join(chunks_text)
    doc = Document(
        page_content=full_text,
        metadata={
            "source_type": "youtube",
            "source_name": title or video_id,
            "video_id": video_id,
            "date_added": _now(),
        }
    )
    return [doc]


def load_all(data_dir: str = "data", youtube_video_ids: list[str] = None) -> list[Document]:
    """Convenience function: load every source type from the data/ folder."""
    all_docs = []
    all_docs += load_pdfs(os.path.join(data_dir, "pdfs"))
    all_docs += load_markdown(os.path.join(data_dir, "markdown"))
    all_docs += load_bookmarks_csv(os.path.join(data_dir, "bookmarks", "bookmarks.csv"))

    if youtube_video_ids:
        for vid in youtube_video_ids:
            all_docs += load_youtube_transcript(vid)

    return all_docs
