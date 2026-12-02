"""
Conversation Store: Manages persistent conversation sessions in JSON.
Allows multiple chats to be saved, restored, and switched like ChatGPT.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import uuid
from datetime import datetime

STORAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CONVERSATIONS_FILE = os.path.join(STORAGE_DIR, "conversations.json")


def _get_timestamp() -> str:
    return datetime.now().isoformat()


def _load_store() -> dict:
    if not os.path.exists(CONVERSATIONS_FILE):
        return {"active_id": None, "conversations": {}}
    try:
        with open(CONVERSATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                return {"active_id": None, "conversations": {}}
            if "conversations" not in data or not isinstance(data["conversations"], dict):
                data["conversations"] = {}
            return data
    except Exception:
        return {"active_id": None, "conversations": {}}


def _save_store(data: dict):
    try:
        os.makedirs(os.path.dirname(CONVERSATIONS_FILE), exist_ok=True)
        with open(CONVERSATIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def list_conversations() -> list[dict]:
    """Returns list of conversations sorted by updated_at (most recent first)."""
    store = _load_store()
    convs = list(store.get("conversations", {}).values())
    convs.sort(key=lambda c: c.get("updated_at", ""), reverse=True)
    return convs


def create_conversation(title: str = "New Chat") -> str:
    """Creates a new conversation session and returns its ID."""
    store = _load_store()
    conv_id = str(uuid.uuid4())[:8]
    now = _get_timestamp()
    store["conversations"][conv_id] = {
        "id": conv_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
        "sources": [],
    }
    store["active_id"] = conv_id
    _save_store(store)
    return conv_id


def get_conversation(conv_id: str) -> dict:
    """Retrieves conversation by ID. If not found, initializes and returns it."""
    store = _load_store()
    if conv_id and conv_id in store["conversations"]:
        return store["conversations"][conv_id]
    
    # Initialize missing conversation safely
    now = _get_timestamp()
    target_id = conv_id if conv_id else str(uuid.uuid4())[:8]
    conv = {
        "id": target_id,
        "title": "New Chat",
        "created_at": now,
        "updated_at": now,
        "messages": [],
        "sources": [],
    }
    store["conversations"][target_id] = conv
    store["active_id"] = target_id
    _save_store(store)
    return conv


def _serialize_sources(sources) -> list:
    if not sources:
        return []
    serialized = []
    for s in sources:
        if hasattr(s, "metadata") and hasattr(s, "page_content"):
            serialized.append({
                "page_content": s.page_content,
                "metadata": dict(s.metadata),
            })
        elif isinstance(s, dict):
            serialized.append(s)
        else:
            serialized.append({"page_content": str(s), "metadata": {}})
    return serialized


def save_turn(conv_id: str, user_msg: str, assistant_msg: str, sources: list = None) -> dict:
    """Saves a turn to the conversation. Auto-generates title on first turn."""
    store = _load_store()
    now = _get_timestamp()

    if not conv_id:
        conv_id = str(uuid.uuid4())[:8]

    if conv_id not in store["conversations"]:
        store["conversations"][conv_id] = {
            "id": conv_id,
            "title": "New Chat",
            "created_at": now,
            "updated_at": now,
            "messages": [],
            "sources": [],
        }

    conv = store["conversations"][conv_id]

    # Generate a clean title from the first question if currently default
    if conv.get("title") in ["New Chat", "Untitled Chat", ""] or len(conv.get("messages", [])) == 0:
        clean_title = user_msg.strip().replace("\n", " ")
        if len(clean_title) > 36:
            clean_title = clean_title[:33] + "..."
        conv["title"] = clean_title or "New Chat"

    conv.setdefault("messages", []).append({"role": "user", "content": user_msg})
    conv["messages"].append({"role": "assistant", "content": assistant_msg})
    conv["sources"] = _serialize_sources(sources)
    conv["updated_at"] = now

    store["active_id"] = conv_id
    _save_store(store)
    return conv


def delete_conversation(conv_id: str):
    """Deletes a conversation by ID."""
    store = _load_store()
    if conv_id in store["conversations"]:
        del store["conversations"][conv_id]
        if store.get("active_id") == conv_id:
            convs = list(store["conversations"].keys())
            store["active_id"] = convs[0] if convs else None
        _save_store(store)


def clear_conversation(conv_id: str):
    """Clears messages and sources for a single conversation."""
    if not conv_id:
        return
    store = _load_store()
    if conv_id in store["conversations"]:
        store["conversations"][conv_id]["messages"] = []
        store["conversations"][conv_id]["sources"] = []
        store["conversations"][conv_id]["updated_at"] = _get_timestamp()
        _save_store(store)


def clear_all_conversations():
    """Clears all conversations."""
    _save_store({"active_id": None, "conversations": {}})


def get_active_conversation_id() -> str:
    """Gets the currently active conversation ID."""
    store = _load_store()
    active = store.get("active_id")
    if active and active in store.get("conversations", {}):
        return active
    convs = list_conversations()
    if convs:
        return convs[0]["id"]
    return create_conversation()
