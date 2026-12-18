"""Saved chat conversations, so a person can reopen one and carry on.

The chat used to live in the page alone: a reload lost it, and a simulation
worth coming back to had to be asked for again. Each conversation is now kept
as the client shows it (messages with their simulations, JavaScript pages and
diagrams), and the next message in a reopened one edits its latest simulation
as it would have before.

**Whose.** A conversation belongs to the key that wrote it: an issued key's id,
or `author` for the author's key and for local development without keys. Each
person lists and opens only their own.

**Where.** One JSON file per conversation, under `conversations/<owner>/`
beside the traces, on the mounted share in the deployment, written through a
temporary file like the evaluation items. One file each rather than one for
all: a JavaScript page is up to 200 KB, and saving a turn should not rewrite
everyone's history.

What is stored is what the client sent. The traces and the request log remain
the record of what was generated; this is the reader's view of it.

**The server writes each turn.** A message sent in a conversation is added
to it as soon as it arrives, with an `answering` placeholder in the reply's
place, and the reply replaces the placeholder when it is ready, whether or not
the page that asked is still open. Saved by the browser after the reply came
back, a turn was lost whenever the tab was closed while it was answered: the
model's work was done and traced, and the conversation never heard of it.

**Deleting hides, it does not erase.** A deleted conversation is marked
`deleted` and disappears from its owner's list and reach, but its file stays,
as do its generation traces, its lines in the request log and any grade given
to its simulations: each of those names the conversation by id, and the
research record keeps every follow-up joined to what it followed.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simchat.settings import get_settings

_lock = threading.RLock()

#: A conversation's size on disk, bytes. A long thread of JavaScript pages
#: reaches a few megabytes; past this it is refused rather than truncated.
MAX_BYTES = 12_000_000
MAX_MESSAGES = 400
TITLE_CHARS = 80

_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")

#: A placeholder older than this belongs to a turn the server never finished,
#: because it restarted mid-answer; it is closed as interrupted. A chat turn
#: is cut off at 300 s, and the fallback to JavaScript can add as much again.
STALE_PENDING_S = 900


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def valid_id(value: str) -> bool:
    """Ids are made by the client; only these characters reach a file name."""
    return bool(_ID.match(value))


def owner_of(key_id: str | None) -> str:
    """Whose conversations a request reads and writes: an issued key's id, or
    `author` for the author's key and for local development."""
    return key_id or "author"


def _owner_dir(owner: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", owner) or "author"
    return get_settings().trace_path / "conversations" / safe


def _path(owner: str, conversation_id: str) -> Path:
    return _owner_dir(owner) / f"{conversation_id}.json"


def default_title(messages: list[dict[str, Any]]) -> str:
    """The first thing the person asked, on one line and shortened."""
    first = next((str(m.get("text") or "") for m in messages if m.get("role") == "user"), "")
    line = " ".join(first.split())
    if len(line) <= TITLE_CHARS:
        return line or "New conversation"
    return line[: TITLE_CHARS - 1].rstrip() + "…"


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _close_stale(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Close a placeholder the server will never fill (see `STALE_PENDING_S`)."""
    pending = data.get("pending")
    if not pending:
        return data
    message = next((m for m in data.get("messages") or [] if m.get("id") == pending), None)
    started = (message or {}).get("startedAt") or data.get("updated_at") or ""
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(started)).total_seconds()
    except ValueError:
        age = STALE_PENDING_S + 1
    if age <= STALE_PENDING_S:
        return data
    _replace(data, pending, {
        "role": "assistant",
        "kind": "error",
        "text": "This answer was interrupted before it finished. Ask again to retry.",
    })
    _write(path, data)
    return data


def _replace(data: dict[str, Any], pending: str, reply: dict[str, Any]) -> None:
    data["messages"] = [
        {**reply, "id": pending} if m.get("id") == pending else m
        for m in data.get("messages") or []
    ]
    data["pending"] = None
    data["updated_at"] = _now()


def summaries(owner: str) -> list[dict[str, Any]]:
    """Every conversation of `owner`, latest first, without its messages."""
    folder = _owner_dir(owner)
    if not folder.is_dir():
        return []
    out = []
    with _lock:
        for path in folder.glob("*.json"):
            data = _read(path)
            if not data or data.get("deleted"):
                continue
            data = _close_stale(path, data)
            out.append({
                "id": data.get("id"),
                "title": data.get("title") or "New conversation",
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "count": len(data.get("messages") or []),
                "pending": bool(data.get("pending")),
            })
    return sorted(out, key=lambda c: c.get("updated_at") or "", reverse=True)


def get(owner: str, conversation_id: str) -> dict[str, Any] | None:
    """A conversation its owner can see: None once deleted."""
    if not valid_id(conversation_id):
        return None
    with _lock:
        path = _path(owner, conversation_id)
        data = _read(path)
        if data is None or data.get("deleted"):
            return None
        return _close_stale(path, data)


class TooLarge(ValueError):
    """The conversation is past `MAX_BYTES` or `MAX_MESSAGES`."""


class Deleted(ValueError):
    """The conversation was deleted; it is kept, but no longer written to."""


def save(owner: str, conversation_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Create or replace a conversation's messages. Its title follows the
    first message until the person renames it."""
    if len(messages) > MAX_MESSAGES:
        raise TooLarge(f"a conversation holds at most {MAX_MESSAGES} messages")
    with _lock:
        path = _path(owner, conversation_id)
        existing = _read(path) or {}
        if existing.get("deleted"):
            raise Deleted("this conversation was deleted")
        now = _now()
        data = {
            "id": conversation_id,
            "owner": owner,
            "title": existing.get("title") if existing.get("title_edited") else default_title(messages),
            "title_edited": bool(existing.get("title_edited")),
            "created_at": existing.get("created_at") or now,
            "updated_at": now,
            "messages": messages,
        }
        if len(json.dumps(data, ensure_ascii=False).encode("utf-8")) > MAX_BYTES:
            raise TooLarge(f"a conversation is at most {MAX_BYTES // 1_000_000} MB")
        _write(path, data)
        return data


def begin_turn(owner: str, conversation_id: str, text: str) -> str:
    """Add the person's message and a placeholder for the reply, creating the
    conversation on its first message. Returns the placeholder's id, which
    `finish_turn` fills."""
    with _lock:
        path = _path(owner, conversation_id)
        data = _read(path) or {}
        if data.get("deleted"):
            raise Deleted("this conversation was deleted")
        now = _now()
        pending = f"a-{uuid.uuid4().hex[:12]}"
        messages = list(data.get("messages") or []) + [
            {"id": f"u-{uuid.uuid4().hex[:12]}", "role": "user", "kind": "text", "text": text},
            {"id": pending, "role": "assistant", "kind": "pending", "text": "", "startedAt": now},
        ]
        if len(messages) > MAX_MESSAGES:
            raise TooLarge(f"a conversation holds at most {MAX_MESSAGES} messages")
        data.update({
            "id": conversation_id,
            "owner": owner,
            "title": data.get("title") if data.get("title_edited") else default_title(messages),
            "title_edited": bool(data.get("title_edited")),
            "created_at": data.get("created_at") or now,
            "updated_at": now,
            "messages": messages,
            "pending": pending,
        })
        _write(path, data)
        return pending


def finish_turn(owner: str, conversation_id: str, pending: str, reply: dict[str, Any]) -> None:
    """Put the reply where its placeholder is. Nothing happens if the
    conversation was deleted meanwhile: the reply is in the traces anyway."""
    with _lock:
        path = _path(owner, conversation_id)
        data = _read(path)
        if data is None or data.get("deleted"):
            return
        if not any(m.get("id") == pending for m in data.get("messages") or []):
            return
        _replace(data, pending, reply)
        if len(json.dumps(data, ensure_ascii=False).encode("utf-8")) > MAX_BYTES:
            _replace(data, pending, {
                "role": "assistant",
                "kind": "error",
                "text": "This answer is too large to keep in the conversation; it is in the traces.",
            })
        _write(path, data)


def rename(owner: str, conversation_id: str, title: str) -> dict[str, Any] | None:
    """Give a conversation a title of its own; an empty one goes back to the
    first message."""
    if not valid_id(conversation_id):
        return None
    with _lock:
        path = _path(owner, conversation_id)
        data = _read(path)
        if data is None or data.get("deleted"):
            return None
        cleaned = " ".join(title.split())[:TITLE_CHARS]
        data["title"] = cleaned or default_title(data.get("messages") or [])
        data["title_edited"] = bool(cleaned)
        _write(path, data)
        return data


def remove(owner: str, conversation_id: str) -> bool:
    """Hide a conversation from its owner. It is marked `deleted`, not
    erased, and its traces and request log lines are untouched."""
    if not valid_id(conversation_id):
        return False
    with _lock:
        path = _path(owner, conversation_id)
        data = _read(path)
        if data is None or data.get("deleted"):
            return False
        data["deleted"] = True
        data["deleted_at"] = _now()
        _write(path, data)
        return True
