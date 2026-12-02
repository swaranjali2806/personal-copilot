"""
Personal Knowledge Co-Pilot — Minimal Chat Interface
Features:
- Minimal dark interface opening directly to a fresh chat with a time-aware greeting
- Left sidebar with recent conversations, + New chat, knowledge base summary, and search scope
- Token-by-token streaming with grounded citations from PDFs, Markdown notes, and bookmarks
- Dual view: Conversation and Sources inspector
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


CUSTOM_CSS = """
:root {
    --bg-main: #0b0d12;
    --bg-sidebar: #0f1218;
    --bg-surface: #151922;
    --bg-elevated: #1b202c;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-hover: rgba(255, 255, 255, 0.16);
    --accent: #3b82f6;
    --accent-soft: rgba(59, 130, 246, 0.14);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
}

body, .gradio-container {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
}

/* Sidebar */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 2px 14px 2px;
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}

.brand-icon {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
    flex-shrink: 0;
}

.sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 14px 0 6px 2px;
}

.new-chat-btn button {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    border-radius: 10px !important;
    border: 1px solid var(--border-hover) !important;
    padding: 9px 14px !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
    box-shadow: none !important;
}

.new-chat-btn button:hover {
    background: var(--bg-elevated) !important;
    border-color: rgba(255, 255, 255, 0.24) !important;
}

.subtle-btn button {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 9px !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}

.subtle-btn button:hover {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-hover) !important;
}

/* Conversation radio list */
.conv-list fieldset, .conv-list .wrap {
    gap: 4px !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
}

.conv-list label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 7px 10px !important;
    color: var(--text-secondary) !important;
    font-size: 0.84rem !important;
    transition: background-color 0.15s ease, color 0.15s ease !important;
    width: 100% !important;
}

.conv-list label:hover {
    background: rgba(255, 255, 255, 0.04) !important;
    color: var(--text-primary) !important;
}

.conv-list label.selected {
    background: var(--bg-elevated) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

/* Knowledge Base card */
.kb-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 14px;
    margin-bottom: 10px;
}

.kb-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
}

.kb-card-title {
    font-size: 0.7rem;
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
    border-radius: 6px;
    padding: 2px 7px;
}

.kb-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.82rem;
    color: var(--text-secondary);
    padding: 3px 0;
}

/* Top Bar */
.top-bar {
    border-bottom: 1px solid var(--border-subtle);
    padding: 6px 4px 10px 4px;
    margin-bottom: 8px;
    align-items: center !important;
}

.top-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
}

.export-col {
    display: flex;
    justify-content: flex-end;
    align-items: center;
}

/* Welcome Greeting Placeholder */
.welcome-placeholder {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 32px 16px;
    gap: 8px;
}

.welcome-title {
    font-size: 1.85rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}

.welcome-subtitle {
    font-size: 0.92rem;
    color: var(--text-muted);
    max-width: 420px;
    line-height: 1.5;
}

/* Chatbot styling */
.minimal-chatbot {
    background: transparent !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
}

/* Source Cards Grid */
.sources-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 12px;
    margin-top: 8px;
}

.source-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px;
    transition: border-color 0.15s ease;
}

.source-card:hover {
    border-color: var(--border-hover);
}

.source-card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}

.source-title {
    font-weight: 600;
    font-size: 0.86rem;
    color: var(--text-primary);
    flex: 1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.source-badge {
    font-size: 0.66rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 6px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

.badge-pdf { background: rgba(239, 68, 68, 0.14); color: #f87171; }
.badge-markdown-note { background: rgba(59, 130, 246, 0.14); color: #60a5fa; }
.badge-bookmark { background: rgba(16, 185, 129, 0.14); color: #34d399; }
.badge-youtube { background: rgba(245, 158, 11, 0.14); color: #fbbf24; }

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

/* Chat Input Bar */
.chat-input textarea {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-size: 0.92rem !important;
    padding: 12px 14px !important;
}

.chat-input textarea:focus {
    border-color: var(--border-hover) !important;
    box-shadow: none !important;
}

.send-btn button {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-hover) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    height: 100% !important;
}

.send-btn button:hover {
    background: #242b3b !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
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
    """Returns a minimal centered welcome placeholder for an empty chat."""
    greeting = get_greeting_text()
    return (
        '<div class="welcome-placeholder">'
        f'<div class="welcome-title">{greeting}</div>'
        '<div class="welcome-subtitle">'
        "Ask anything about your notes, PDFs, or bookmarks."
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
        <div class="kb-row"><span>📄</span><span>{pdf_count} PDF{'s' if pdf_count != 1 else ''}</span></div>
        <div class="kb-row"><span>📝</span><span>{md_count} Note{'s' if md_count != 1 else ''}</span></div>
        <div class="kb-row"><span>🔖</span><span>{bm_count} Bookmark{'s' if bm_count != 1 else ''}</span></div>
    </div>
    """


def format_source_cards_html(source_docs) -> str:
    """Renders minimal HTML cards for retrieved sources."""
    if not source_docs:
        return (
            "<div style='color: #64748b; font-size: 0.88rem; padding: 32px; text-align: center; "
            "border: 1px dashed rgba(255,255,255,0.08); border-radius: 10px; margin-top: 8px;'>"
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
            extra_meta = f"<a href='{url}' target='_blank' rel='noopener noreferrer' style='color:#60a5fa; text-decoration:none;'>Open link ↗</a>"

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

    lines = [f"# {title}", f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n", "---"]
    for m in messages:
        role = "### You" if m["role"] == "user" else "### Co-Pilot"
        lines.append(f"\n{role}\n\n{m['content']}\n")

    safe_prefix = "".join(ch for ch in title[:20].strip() if ch.isalnum() or ch in (" ", "-", "_")).strip() or "chat"
    temp_file = os.path.join(tempfile.gettempdir(), f"{safe_prefix}_export.md")
    with open(temp_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return temp_file


def _map_source_filter(filter_val: str):
    if filter_val == "PDFs Only":
        return "pdf"
    if filter_val == "Notes Only":
        return "markdown_note"
    if filter_val == "Bookmarks Only":
        return "bookmark"
    return None


with gr.Blocks(title="Personal Knowledge Co-Pilot") as demo:
    current_conv_id = gr.State(value=None)
    last_user_query = gr.State(value="")

    # --- LEFT SIDEBAR ---
    with gr.Sidebar(open=True):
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

        with gr.Row():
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
    with gr.Column():
        with gr.Row(elem_classes=["top-bar"]):
            with gr.Column(scale=6, min_width=200):
                gr.HTML("""
                <div class="top-title">
                    <span class="brand-icon" style="width:24px;height:24px;font-size:0.78rem;">✦</span>
                    <span>Knowledge Co-Pilot</span>
                </div>
                """)
            with gr.Column(scale=2, min_width=100, elem_classes=["export-col"]):
                export_file = gr.File(label="Download", visible=False)
                export_btn = gr.Button("Export", size="sm", elem_classes=["subtle-btn"])

        with gr.Tabs():
            with gr.Tab("Conversation"):
                chatbot = gr.Chatbot(
                    value=[],
                    placeholder=get_greeting_html(),
                    height=540,
                    buttons=["copy"],
                    layout="bubble",
                    elem_classes=["minimal-chatbot"],
                )

                with gr.Row():
                    regenerate_btn = gr.Button("↻ Regenerate", size="sm", scale=1, elem_classes=["subtle-btn"])
                    clear_chat_btn = gr.Button("Clear chat", size="sm", scale=1, elem_classes=["subtle-btn"])

                with gr.Row():
                    msg = gr.Textbox(
                        label="",
                        placeholder="Message your Knowledge Co-Pilot... (Press Enter to send)",
                        show_label=False,
                        container=False,
                        scale=9,
                        lines=1,
                        max_lines=4,
                        elem_classes=["chat-input"],
                    )
                    send_btn = gr.Button("Send", scale=1, elem_classes=["send-btn"])

            with gr.Tab("Sources"):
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
        )

    demo.load(
        on_page_load,
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query],
    )

    def respond_stream(message, history, conv_id, filter_choice):
        if not message or not message.strip():
            yield "", history, format_source_cards_html([]), gr.update(), "", conv_id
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
                    yield "", history, format_source_cards_html(current_sources), gr.update(), user_text, conv_id
                elif etype == "token":
                    accumulated_answer = event.get("full_text", "")
                    history[-1]["content"] = accumulated_answer
                    yield "", history, format_source_cards_html(current_sources), gr.update(), user_text, conv_id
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
        )

    for trigger in (msg.submit, send_btn.click):
        trigger(
            respond_stream,
            inputs=[msg, chatbot, current_conv_id, source_filter],
            outputs=[msg, chatbot, sources_panel, conv_radio, last_user_query, current_conv_id],
        )

    def on_regenerate(last_query, history, conv_id, filter_choice):
        if not last_query:
            yield "", history, format_source_cards_html([]), gr.update(), "", conv_id
            return
        if len(history) >= 2:
            history = history[:-2]
        for res in respond_stream(last_query, history, conv_id, filter_choice):
            yield res

    regenerate_btn.click(
        on_regenerate,
        inputs=[last_user_query, chatbot, current_conv_id, source_filter],
        outputs=[msg, chatbot, sources_panel, conv_radio, last_user_query, current_conv_id],
    )

    def on_clear_conversation(conv_id):
        if conv_id:
            cs.clear_conversation(conv_id)
        return gr.update(value=[], placeholder=get_greeting_html()), format_source_cards_html([]), ""

    clear_chat_btn.click(
        on_clear_conversation,
        inputs=[current_conv_id],
        outputs=[chatbot, sources_panel, last_user_query],
    )

    def switch_conversation(selected_id):
        if not selected_id:
            return None, gr.update(value=[], placeholder=get_greeting_html()), format_source_cards_html([]), ""
        conv = cs.get_conversation(selected_id)
        sources_html = format_source_cards_html(conv.get("sources", []))
        last_q = ""
        msgs = conv.get("messages", [])
        for m in reversed(msgs):
            if m["role"] == "user":
                last_q = m["content"]
                break
        return selected_id, gr.update(value=msgs, placeholder=get_greeting_html()), sources_html, last_q

    conv_radio.change(
        switch_conversation,
        inputs=[conv_radio],
        outputs=[current_conv_id, chatbot, sources_panel, last_user_query],
    )

    def on_new_chat():
        choices = get_conversation_choices()
        return (
            None,
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            gr.update(choices=choices, value=None),
            "",
        )

    new_chat_btn.click(
        on_new_chat,
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query],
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
        )

    delete_chat_btn.click(
        on_delete_chat,
        inputs=[current_conv_id],
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query],
    )

    def on_clear_all():
        cs.clear_all_conversations()
        return (
            None,
            gr.update(value=[], placeholder=get_greeting_html()),
            format_source_cards_html([]),
            gr.update(choices=[], value=None),
            "",
        )

    clear_all_btn.click(
        on_clear_all,
        outputs=[current_conv_id, chatbot, sources_panel, conv_radio, last_user_query],
    )

    def on_reindex():
        msg_text, stats_html = reindex_knowledge_base()
        return gr.update(value=msg_text, visible=True), stats_html

    reindex_btn.click(
        on_reindex,
        outputs=[reindex_status, kb_stats_display],
    )

    def on_export(conv_id):
        filepath = export_conversation_to_markdown(conv_id)
        if not filepath:
            return gr.update(visible=False)
        return gr.update(value=filepath, visible=True)

    export_btn.click(
        on_export,
        inputs=[current_conv_id],
        outputs=[export_file],
    )


if __name__ == "__main__":
    share_link = os.getenv("GRADIO_SHARE", "false").lower() in ("true", "1", "yes")
    demo.launch(css=CUSTOM_CSS, theme=gr.themes.Base(), share=share_link)
