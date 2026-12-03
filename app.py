"""
Personal Knowledge Co-Pilot — ChatGPT-Style Minimal Interface
Features:
- Centered ChatGPT-inspired layout with aligned header, tabs, composer, and sidebar
- Small crisp AI and user message icons
- Opens to a fresh chat with a dynamic time-aware greeting and clickable starter prompts
- Token-by-token streaming with grounded citations from PDFs, Markdown notes, and bookmarks
"""

import os
import glob
import html
import tempfile
from datetime import datetime

# pyrefly: ignore [missing-import]
import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage

# pyrefly: ignore [missing-import]
from chains.rag_chain import stream_rag
from storage import conversation_store as cs
from ingestion.build_index import load_all, chunk_documents, build_vectorstore


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
AI_AVATAR = os.path.join(ASSETS_DIR, "ai_avatar.svg")
USER_AVATAR = os.path.join(ASSETS_DIR, "user_avatar.svg")

STARTER_EXAMPLES = [
    {"text": "Summarize my saved bookmarks", "display_text": "Summarize my saved bookmarks"},
    {"text": "What is in my weekly AI study plan?", "display_text": "What is in my weekly AI study plan?"},
    {"text": "Explain RAG from my notes", "display_text": "Explain RAG from my notes"},
    {"text": "List the main topics in my PDFs", "display_text": "List the main topics in my PDFs"},
]


CUSTOM_CSS = """
:root {
    --bg-main: #0b0d12;
    --bg-sidebar: #0e1117;
    --bg-surface: #141822;
    --bg-elevated: #1b202d;
    --bg-hover: #212736;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-hover: rgba(255, 255, 255, 0.18);
    --accent: #3b82f6;
    --accent-indigo: #6366f1;
    --text-primary: #f1f5f9;
    --text-secondary: #cbd5e1;
    --text-muted: #64748b;
}

* {
    box-sizing: border-box;
}

body, .gradio-container {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
}

.gradio-container {
    padding: 0 !important;
}

/* Sidebar */
aside.sidebar {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 2px 12px 2px;
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}

.brand-icon {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.82rem;
    color: #ffffff;
    flex-shrink: 0;
}

.sidebar-section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 14px 0 6px 2px;
}

.new-chat-btn button {
    width: 100% !important;
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
    border-radius: 10px !important;
    border: 1px solid var(--border-hover) !important;
    padding: 9px 14px !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

.new-chat-btn button:hover {
    background: var(--bg-elevated) !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
}

.subtle-btn button,
.subtle-btn a {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 9px !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    box-shadow: none !important;
    padding: 6px 12px !important;
    text-decoration: none !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: all 0.15s ease !important;
}

.subtle-btn button:hover:not(:disabled),
.subtle-btn a:hover:not([aria-disabled="true"]) {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-hover) !important;
}

.subtle-btn button:disabled,
.subtle-btn a[aria-disabled="true"] {
    opacity: 0.42 !important;
    cursor: not-allowed !important;
}

/* Conversation radio list */
.conv-list {
    max-height: 210px;
    overflow-y: auto;
    padding-right: 2px;
}

.conv-list fieldset, .conv-list .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 3px !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}

.conv-list label {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 7px 10px !important;
    color: var(--text-secondary) !important;
    font-size: 0.83rem !important;
    line-height: 1.3 !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
    width: 100% !important;
    cursor: pointer !important;
}

.conv-list label span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.conv-list label:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    color: var(--text-primary) !important;
}

.conv-list label.selected {
    background: var(--bg-elevated) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

/* Knowledge Base Card */
.kb-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 12px 14px;
    margin: 12px 0 4px 0;
}

.kb-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
}

.kb-card-title {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
}

.kb-indexed-pill {
    font-size: 0.68rem;
    font-weight: 500;
    color: #60a5fa;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.22);
    border-radius: 999px;
    padding: 1px 8px;
}

.kb-row {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 0.82rem;
    color: var(--text-secondary);
    padding: 3px 0;
}

.kb-row-icon {
    width: 18px;
    text-align: center;
    flex-shrink: 0;
}

/* Main Workspace & Top Header */
.main-workspace {
    padding: 10px 24px 16px 24px !important;
    gap: 0 !important;
}

.top-bar {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    padding: 4px 0 12px 0 !important;
    margin-bottom: 8px !important;
    border-bottom: 1px solid var(--border-subtle) !important;
}

.top-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text-primary);
}

.top-badge {
    font-size: 0.68rem;
    font-weight: 500;
    color: var(--text-muted);
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 2px 9px;
}

.export-col {
    display: flex !important;
    flex-direction: row !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 8px !important;
}

.export-col > div {
    width: auto !important;
    flex: 0 0 auto !important;
}

/* Centered Tabs + Chat Column */
.main-tabs {
    border: none !important;
    background: transparent !important;
}

.main-tabs > .tab-nav {
    width: 100% !important;
    margin: 0 0 12px 0 !important;
    border-bottom: 1px solid var(--border-subtle) !important;
    gap: 6px !important;
    padding: 0 0 6px 0 !important;
}

.main-tabs > .tab-nav button {
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 6px 14px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: var(--text-muted) !important;
    background: transparent !important;
    transition: all 0.15s ease !important;
}

.main-tabs > .tab-nav button:hover {
    color: var(--text-primary) !important;
    background: rgba(255, 255, 255, 0.04) !important;
}

.main-tabs > .tab-nav button.selected {
    color: var(--text-primary) !important;
    background: var(--bg-elevated) !important;
    border-color: var(--border-subtle) !important;
}

.main-tabs > .tabitem {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

.chat-shell, .sources-shell {
    width: 100% !important;
    margin: 0 !important;
    gap: 10px !important;
}

/* Welcome Greeting Placeholder */
.welcome-placeholder {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 28px 16px 12px 16px;
    gap: 8px;
}

.welcome-emblem {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    color: #ffffff;
    margin-bottom: 6px;
    box-shadow: 0 8px 24px rgba(59, 130, 246, 0.25);
}

.welcome-title {
    font-size: 1.85rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: var(--text-primary);
    line-height: 1.2;
}

.welcome-subtitle {
    font-size: 0.92rem;
    color: var(--text-muted);
    max-width: 420px;
    line-height: 1.5;
}

/* Chatbot & Message Avatars */
.minimal-chatbot {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.minimal-chatbot .wrapper {
    background: transparent !important;
    padding: 4px 2px !important;
}

.minimal-chatbot .avatar-container {
    width: 28px !important;
    height: 28px !important;
    min-width: 28px !important;
    border-radius: 50% !important;
    overflow: hidden !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    background: var(--bg-surface) !important;
    margin-top: 2px !important;
    flex-shrink: 0 !important;
}

.minimal-chatbot .avatar-container img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover !important;
    display: block !important;
}

.minimal-chatbot .message.bot {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 12px 16px !important;
    color: var(--text-primary) !important;
    line-height: 1.6 !important;
    font-size: 0.93rem !important;
}

.minimal-chatbot .message.user {
    background: #1d263b !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 16px !important;
    padding: 10px 16px !important;
    color: var(--text-primary) !important;
    line-height: 1.55 !important;
    font-size: 0.93rem !important;
}

.minimal-chatbot .examples {
    gap: 8px !important;
    padding: 8px 0 4px 0 !important;
}

.minimal-chatbot .examples .example {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    padding: 10px 14px !important;
    transition: all 0.15s ease !important;
}

.minimal-chatbot .examples .example:hover {
    background: var(--bg-elevated) !important;
    border-color: var(--border-hover) !important;
    color: var(--text-primary) !important;
}

/* Compact Actions Row */
.chat-actions-row {
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 8px !important;
    margin-top: 2px !important;
}

.chat-actions-row > div {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
}

/* Unified ChatGPT-style Composer */
.composer-row {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-hover) !important;
    border-radius: 16px !important;
    padding: 6px 8px 6px 14px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}

.composer-row:focus-within {
    border-color: rgba(99, 102, 241, 0.65) !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.14) !important;
}

.composer-row > .block,
.composer-row > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.chat-input textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: var(--text-primary) !important;
    font-size: 0.94rem !important;
    line-height: 1.5 !important;
    padding: 7px 2px !important;
    resize: none !important;
}

.chat-input textarea::placeholder {
    color: var(--text-muted) !important;
}

.send-btn {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 40px !important;
}

.send-btn button {
    width: 38px !important;
    height: 38px !important;
    min-width: 38px !important;
    padding: 0 !important;
    border-radius: 11px !important;
    background: #f1f5f9 !important;
    color: #0b0d12 !important;
    border: none !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: none !important;
    transition: transform 0.12s ease, background-color 0.15s ease !important;
}

.send-btn button:hover {
    background: #ffffff !important;
    transform: translateY(-1px) !important;
}

.composer-footer {
    text-align: center;
    font-size: 0.72rem;
    color: var(--text-muted);
    padding-top: 2px;
}

/* Source Cards Grid */
.sources-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
    gap: 12px;
    margin-top: 6px;
}

.source-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px;
    transition: border-color 0.15s ease, transform 0.15s ease;
}

.source-card:hover {
    border-color: var(--border-hover);
    transform: translateY(-1px);
}

.source-card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}

.source-title {
    font-weight: 600;
    font-size: 0.85rem;
    color: var(--text-primary);
    flex: 1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.source-badge {
    font-size: 0.65rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 6px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

.badge-pdf { background: rgba(239, 68, 68, 0.15); color: #f87171; }
.badge-markdown-note { background: rgba(59, 130, 246, 0.15); color: #60a5fa; }
.badge-bookmark { background: rgba(16, 185, 129, 0.15); color: #34d399; }
.badge-youtube { background: rgba(245, 158, 11, 0.15); color: #fbbf24; }

.source-snippet {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.5;
    max-height: 60px;
    overflow: hidden;
    text-overflow: ellipsis;
}

.source-meta {
    font-size: 0.74rem;
    color: var(--text-muted);
    margin-top: 8px;
}
"""


def get_greeting_text() -> str:
    """Returns a time-of-day greeting string."""
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    return "Good evening"


def get_greeting_html() -> str:
    """Returns a centered welcome placeholder for an empty chat."""
    greeting = get_greeting_text()
    return (
        '<div class="welcome-placeholder">'
        '<div class="welcome-emblem">✦</div>'
        f'<div class="welcome-title">{greeting}</div>'
        '<div class="welcome-subtitle">'
        "How can I help you explore your personal knowledge base today?"
        "</div>"
        "</div>"
    )


def get_kb_stats_html() -> str:
    """Computes stats about indexed knowledge base files."""
    pdf_count = len(glob.glob("data/pdfs/*.pdf"))
    md_count = len(glob.glob("data/markdown/**/*.md", recursive=True))
    bm_count = 0
    if os.path.exists("data/bookmarks/bookmarks.csv"):
        try:
            with open("data/bookmarks/bookmarks.csv", "r", encoding="utf-8") as f:
                bm_count = max(0, len(f.readlines()) - 1)
        except Exception:
            pass

    return f"""
    <div class="kb-card">
        <div class="kb-card-header">
            <span class="kb-card-title">Knowledge Base</span>
            <span class="kb-indexed-pill">indexed</span>
        </div>
        <div class="kb-row"><span class="kb-row-icon">📄</span><span>{pdf_count} PDF{'s' if pdf_count != 1 else ''}</span></div>
        <div class="kb-row"><span class="kb-row-icon">📝</span><span>{md_count} Note{'s' if md_count != 1 else ''}</span></div>
        <div class="kb-row"><span class="kb-row-icon">🔖</span><span>{bm_count} Bookmark{'s' if bm_count != 1 else ''}</span></div>
    </div>
    """


def format_source_cards_html(source_docs) -> str:
    """Renders minimal HTML cards for retrieved sources."""
    if not source_docs:
        return (
            "<div style='color: #64748b; font-size: 0.88rem; padding: 36px 20px; text-align: center; "
            "border: 1px dashed rgba(255,255,255,0.08); border-radius: 12px; margin-top: 8px;'>"
            "No sources retrieved yet. Ask a question to inspect cited documents."
            "</div>"
        )

    cards = ["<div class='sources-grid'>"]
    seen = set()
    for d in source_docs:
        if hasattr(d, "metadata"):
            meta = d.metadata
            content = getattr(d, "page_content", "")
        elif isinstance(d, dict):
            meta = d.get("metadata", d)
            content = d.get("page_content", d.get("content", ""))
        else:
            continue

        raw_name = str(meta.get("source_name", "Unknown Source"))
        name = html.escape(raw_name)
        stype = str(meta.get("source_type", "document")).lower()
        key = (raw_name, stype)
        if key in seen:
            continue
        seen.add(key)

        icon = "📄" if "pdf" in stype else ("🔖" if "bookmark" in stype else ("🎥" if "youtube" in stype else "📝"))
        badge_class = f"badge-{stype.replace('_', '-')}"
        snippet = html.escape(str(content)[:200].strip())

        extra_meta = ""
        if "page" in meta:
            extra_meta = f"Page {html.escape(str(meta['page']))}"
        elif "url" in meta:
            url = html.escape(str(meta["url"]), quote=True)
            extra_meta = (
                f"<a href='{url}' target='_blank' rel='noopener noreferrer' "
                "style='color:#60a5fa; text-decoration:none;'>Open link ↗</a>"
            )

        cards.append(f"""
        <div class="source-card">
            <div class="source-card-header">
                <span style="font-size: 1rem;">{icon}</span>
                <span class="source-title" title="{name}">{name}</span>
                <span class="source-badge {badge_class}">{html.escape(stype.replace('_', ' '))}</span>
            </div>
            <div class="source-snippet">"{snippet}..."</div>
            <div class="source-meta">{extra_meta}</div>
        </div>
        """)
    cards.append("</div>")
    return "\n".join(cards)


def reindex_knowledge_base():
    """Triggers indexing directly from UI."""
    try:
        docs = load_all(data_dir="data", youtube_video_ids=[])
        if not docs:
            return "No documents found in data/.", get_kb_stats_html()
        chunks = chunk_documents(docs)
        build_vectorstore(chunks)
        msg = f"Indexed {len(docs)} documents ({len(chunks)} chunks)."
        return msg, get_kb_stats_html()
    except Exception as e:
        return f"Indexing failed: {str(e)}", get_kb_stats_html()


def get_conversation_choices():
    """Fetches formatted choices for the conversation history radio list."""
    convs = cs.list_conversations()
    return [(c["title"], c["id"]) for c in convs]


def export_conversation_to_markdown(conv_id: str):
    """Exports conversation to a downloadable Markdown file."""
    if not conv_id:
        return None
    conv = cs.get_conversation(conv_id)
    title = conv.get("title", "Conversation")
    messages = conv.get("messages", [])
    if not messages:
        return None

    lines = [f"# {title}", f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n", "---"]
    for m in messages:
        role = "### You" if m["role"] == "user" else "### Co-Pilot"
        lines.append(f"\n{role}\n\n{m['content']}\n")

    safe_prefix = "".join(ch for ch in title[:20].strip() if ch.isalnum() or ch in (" ", "-", "_")).strip() or "chat"
    temp_file = os.path.join(tempfile.gettempdir(), f"{safe_prefix}_export.md")
    with open(temp_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return temp_file


def _export_btn_update(conv_id: str):
    filepath = export_conversation_to_markdown(conv_id)
    if not filepath:
        return gr.update(value=None, interactive=False)
    return gr.update(value=filepath, interactive=True)


def _map_source_filter(filter_val: str):
    if filter_val == "PDFs Only":
        return "pdf"
    if filter_val == "Notes Only":
        return "markdown_note"
    if filter_val == "Bookmarks Only":
        return "bookmark"
    return None


with gr.Blocks(title="Personal Knowledge Co-Pilot", fill_height=True) as demo:
    current_conv_id = gr.State(value=None)
    last_user_query = gr.State(value="")

    # --- LEFT SIDEBAR ---
    with gr.Sidebar(open=True, width=290):
        gr.HTML("""
        <div class="sidebar-brand">
            <span class="brand-icon">✦</span>
            <span>Personal Co-Pilot</span>
        </div>
        """)

        new_chat_btn = gr.Button("+ New chat", elem_classes=["new-chat-btn"])

        gr.HTML('<div class="sidebar-section-label">Recent</div>')
        conv_radio = gr.Radio(
            choices=get_conversation_choices(),
            value=None,
            label="",
            container=False,
            interactive=True,
            elem_classes=["conv-list"],
        )

        with gr.Row(equal_height=True):
            delete_chat_btn = gr.Button("Delete", size="sm", elem_classes=["subtle-btn"])
            clear_all_btn = gr.Button("Clear all", size="sm", elem_classes=["subtle-btn"])

        kb_stats_display = gr.HTML(value=get_kb_stats_html())

        gr.HTML('<div class="sidebar-section-label">Search Scope</div>')
        source_filter = gr.Dropdown(
            choices=["All Sources", "PDFs Only", "Notes Only", "Bookmarks Only"],
            value="All Sources",
            show_label=False,
            container=False,
            interactive=True,
        )

        reindex_btn = gr.Button("↻ Re-index knowledge base", size="sm", elem_classes=["subtle-btn"])
        reindex_status = gr.Markdown("", visible=False)

    # --- MAIN WORKSPACE ---
    with gr.Column(elem_classes=["main-workspace"]):
        with gr.Row(elem_classes=["top-bar"], equal_height=True):
            with gr.Column(scale=2, min_width=100):
                gr.HTML('<span class="top-badge">Hybrid RAG</span>')
            with gr.Column(scale=6, min_width=220):
                gr.HTML("""
                <div class="top-title" style="justify-content: center; width: 100%;">
                    <span class="brand-icon" style="width:24px;height:24px;font-size:0.75rem;">✦</span>
                    <span>Knowledge Co-Pilot</span>
                </div>
                """)
            with gr.Column(scale=2, min_width=100, elem_classes=["export-col"]):
                export_btn = gr.DownloadButton(
                    "↓ Export .md",
                    value=None,
                    size="sm",
                    interactive=False,
                    elem_classes=["subtle-btn"],
                )

        with gr.Tabs(elem_classes=["main-tabs"]):
            with gr.Tab("Conversation"):
                with gr.Column(elem_classes=["chat-shell"]):
                    chatbot = gr.Chatbot(
                        value=[],
                        placeholder=get_greeting_html(),
                        examples=STARTER_EXAMPLES,
                        height="calc(100vh - 260px)",
                        min_height=400,
                        max_height=None,
                        buttons=["copy"],
                        layout="bubble",
                        avatar_images=(USER_AVATAR, AI_AVATAR),
                        elem_classes=["minimal-chatbot"],
                    )

                    with gr.Row(elem_classes=["chat-actions-row"]):
                        regenerate_btn = gr.Button("↻ Regenerate", size="sm", elem_classes=["subtle-btn"])
                        clear_chat_btn = gr.Button("Clear chat", size="sm", elem_classes=["subtle-btn"])

                    with gr.Row(elem_classes=["composer-row"], equal_height=True):
                        msg = gr.Textbox(
                            label="",
                            placeholder="Ask anything about your knowledge base...",
                            show_label=False,
                            container=False,
                            scale=1,
                            lines=1,
                            max_lines=5,
                            elem_classes=["chat-input"],
                        )
                        send_btn = gr.Button("↑", scale=0, min_width=40, elem_classes=["send-btn"])

                    gr.HTML(
                        '<div class="composer-footer">'
                        "Grounded strictly in your saved PDFs, notes, and bookmarks."
                        "</div>"
                    )

            with gr.Tab("Sources"):
                with gr.Column(elem_classes=["sources-shell"]):
                    sources_panel = gr.HTML(value=format_source_cards_html([]))

    # --- EVENT HANDLERS ---

    def on_page_load():
        """Always opens on a fresh chat with a dynamic time-of-day greeting."""
        choices = get_conversation_choices()
        return (
            None,
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            gr.update(choices=choices, value=None),
            "",
            gr.update(value=None, interactive=False),
        )

    demo.load(
        on_page_load,
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query, export_btn],
    )

    def respond_stream(message, history, conv_id, filter_choice):
        if not message or not message.strip():
            yield "", history, format_source_cards_html([]), gr.update(), "", conv_id, gr.update()
            return

        user_text = message.strip()
        history = list(history or [])
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": "..."})

        yield (
            "",
            history,
            "<div style='color: #64748b; font-size: 0.88rem; padding: 16px;'>Retrieving sources...</div>",
            gr.update(),
            user_text,
            conv_id,
            gr.update(),
        )

        lc_history = []
        for turn in history[:-2]:
            if turn["role"] == "user":
                lc_history.append(HumanMessage(content=turn["content"]))
            elif turn["role"] == "assistant":
                lc_history.append(AIMessage(content=turn["content"]))

        source_type_param = _map_source_filter(filter_choice)
        accumulated_answer = ""
        current_sources = []

        try:
            for event in stream_rag(
                question=user_text,
                chat_history=lc_history,
                source_type=source_type_param,
            ):
                etype = event.get("type")
                if etype == "sources":
                    current_sources = event.get("source_docs", [])
                    yield "", history, format_source_cards_html(current_sources), gr.update(), user_text, conv_id, gr.update()
                elif etype == "token":
                    accumulated_answer = event.get("full_text", "")
                    history[-1]["content"] = accumulated_answer
                    yield "", history, format_source_cards_html(current_sources), gr.update(), user_text, conv_id, gr.update()
                elif etype == "done":
                    accumulated_answer = event.get("full_text", "")
                    current_sources = event.get("source_docs", [])
                    history[-1]["content"] = accumulated_answer
        except Exception as e:
            accumulated_answer = f"An error occurred while generating a response: {str(e)}"
            history[-1]["content"] = accumulated_answer

        saved_conv = cs.save_turn(conv_id, user_text, accumulated_answer, current_sources)
        active_conv_id = saved_conv["id"]
        choices = get_conversation_choices()
        yield (
            "",
            history,
            format_source_cards_html(current_sources),
            gr.update(choices=choices, value=active_conv_id),
            user_text,
            active_conv_id,
            _export_btn_update(active_conv_id),
        )

    for trigger in (msg.submit, send_btn.click):
        trigger(
            respond_stream,
            inputs=[msg, chatbot, current_conv_id, source_filter],
            outputs=[msg, chatbot, sources_panel, conv_radio, last_user_query, current_conv_id, export_btn],
        )

    def on_example_select(evt: gr.SelectData, history, conv_id, filter_choice):
        prompt_text = evt.value.get("text", "") if isinstance(evt.value, dict) else str(evt.value or "")
        for res in respond_stream(prompt_text, history, conv_id, filter_choice):
            yield res

    chatbot.example_select(
        on_example_select,
        inputs=[chatbot, current_conv_id, source_filter],
        outputs=[msg, chatbot, sources_panel, conv_radio, last_user_query, current_conv_id, export_btn],
    )

    def on_regenerate(last_query, history, conv_id, filter_choice):
        if not last_query:
            yield "", history, format_source_cards_html([]), gr.update(), "", conv_id, gr.update()
            return
        if len(history) >= 2:
            history = history[:-2]
        for res in respond_stream(last_query, history, conv_id, filter_choice):
            yield res

    regenerate_btn.click(
        on_regenerate,
        inputs=[last_user_query, chatbot, current_conv_id, source_filter],
        outputs=[msg, chatbot, sources_panel, conv_radio, last_user_query, current_conv_id, export_btn],
    )

    def on_clear_conversation(conv_id):
        if conv_id:
            cs.clear_conversation(conv_id)
        return (
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            "",
            gr.update(value=None, interactive=False),
        )

    clear_chat_btn.click(
        on_clear_conversation,
        inputs=[current_conv_id],
        outputs=[chatbot, sources_panel, last_user_query, export_btn],
    )

    def switch_conversation(selected_id):
        if not selected_id:
            return (
                None,
                gr.update(value=[], placeholder=get_greeting_html()),
                format_source_cards_html([]),
                "",
                gr.update(value=None, interactive=False),
            )
        conv = cs.get_conversation(selected_id)
        sources_html = format_source_cards_html(conv.get("sources", []))
        last_q = ""
        msgs = conv.get("messages", [])
        for m in reversed(msgs):
            if m["role"] == "user":
                last_q = m["content"]
                break
        return (
            selected_id,
            gr.update(value=msgs, placeholder=get_greeting_html()),
            sources_html,
            last_q,
            _export_btn_update(selected_id),
        )

    conv_radio.change(
        switch_conversation,
        inputs=[conv_radio],
        outputs=[current_conv_id, chatbot, sources_panel, last_user_query, export_btn],
    )

    def on_new_chat():
        choices = get_conversation_choices()
        return (
            None,
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            gr.update(choices=choices, value=None),
            "",
            gr.update(value=None, interactive=False),
        )

    new_chat_btn.click(
        on_new_chat,
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query, export_btn],
    )

    def on_delete_chat(conv_id):
        if conv_id:
            cs.delete_conversation(conv_id)
        choices = get_conversation_choices()
        return (
            None,
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            gr.update(choices=choices, value=None),
            "",
            gr.update(value=None, interactive=False),
        )

    delete_chat_btn.click(
        on_delete_chat,
        inputs=[current_conv_id],
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query, export_btn],
    )

    def on_clear_all():
        cs.clear_all_conversations()
        return (
            None,
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            gr.update(choices=[], value=None),
            "",
            gr.update(value=None, interactive=False),
        )

    clear_all_btn.click(
        on_clear_all,
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query, export_btn],
    )

    def on_reindex():
        msg_text, stats_html = reindex_knowledge_base()
        return gr.update(value=msg_text, visible=True), stats_html

    reindex_btn.click(
        on_reindex,
        outputs=[reindex_status, kb_stats_display],
    )


if __name__ == "__main__":
    share_link = os.getenv("GRADIO_SHARE", "false").lower() in ("true", "1", "yes")
    demo.launch(
    css=CUSTOM_CSS,
    theme=gr.themes.Base(),
    share=share_link,
    server_name="0.0.0.0",
    server_port=7860,
    allowed_paths=[ASSETS_DIR, tempfile.gettempdir()],
)