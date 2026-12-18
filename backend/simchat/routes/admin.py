"""Key management for the author: create, list, limit, revoke and delete keys.

Every route requires the author key (`require_author` on the router), so a new
route is protected by default. A key is returned in plain text when it is
created, and again on request (`GET /keys/{id}/key`) when it is stored
encrypted under the current author key; a key that cannot be shown is replaced
with `POST /keys/{id}/regenerate`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from simchat import keys, request_log
from simchat.auth import require_author

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_author)])


class KeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    limit: int | None = Field(default=None, ge=1)
    """Maximum number of chat requests; `None` for unlimited."""
    note: str = Field(default="", max_length=300)


class KeyUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    limit: int | None = Field(default=None, ge=1)
    unlimited: bool = False
    """Set to clear the limit (a `null` limit alone means "unchanged")."""
    revoked: bool | None = None
    note: str | None = Field(default=None, max_length=300)
    reset_usage: bool = False


def _usage() -> dict[str, dict[str, Any]]:
    """Requests and tokens per key, from the request log."""
    usage: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "last_request_at": None}
    )
    for line in request_log.read_all():
        key_id = line.get("key_id")
        if not key_id or line.get("event", "request") != "request":
            continue
        row = usage[key_id]
        totals = line.get("totals") or {}
        row["requests"] += 1
        row["prompt_tokens"] += totals.get("prompt_tokens", 0) or 0
        row["completion_tokens"] += totals.get("completion_tokens", 0) or 0
        row["last_request_at"] = max(filter(None, [row["last_request_at"], line.get("started_at")]), default=None)
    return usage


def _view(entry: keys.AccessKey, usage: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {**entry.public(), "log": usage.get(entry.id) or {
        "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "last_request_at": None}}


@router.get("/keys", summary="List issued keys")
async def list_keys() -> dict[str, Any]:
    usage = _usage()
    return {"keys": [_view(k, usage) for k in keys.all_keys()]}


@router.post("/keys", summary="Issue a key")
async def create_key(body: KeyCreate) -> dict[str, Any]:
    entry, plain = keys.create(body.name, limit=body.limit, note=body.note)
    return {"key": plain, "entry": _view(entry, {})}


@router.get("/keys/{key_id}/key", summary="Show an issued key again")
async def show_key(key_id: str) -> dict[str, str]:
    plain = keys.reveal(key_id)
    if plain is None:
        raise HTTPException(
            status_code=404,
            detail="This key cannot be shown again. Issue a new key for this person instead.",
        )
    return {"key": plain}


@router.post("/keys/{key_id}/regenerate", summary="Replace a key's secret")
async def regenerate_key(key_id: str) -> dict[str, Any]:
    result = keys.regenerate(key_id)
    if result is None:
        raise HTTPException(status_code=404, detail="No such key.")
    entry, plain = result
    return {"key": plain, "entry": _view(entry, _usage())}


@router.patch("/keys/{key_id}", summary="Change a key")
async def update_key(key_id: str, body: KeyUpdate) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    if body.name is not None:
        changes["name"] = body.name.strip()
    if body.unlimited:
        changes["limit"] = None
    elif body.limit is not None:
        changes["limit"] = body.limit
    if body.revoked is not None:
        changes["revoked"] = body.revoked
    if body.note is not None:
        changes["note"] = body.note.strip()
    if body.reset_usage:
        changes["used"] = 0
    entry = keys.update(key_id, **changes)
    if entry is None:
        raise HTTPException(status_code=404, detail="No such key.")
    return {"entry": _view(entry, _usage())}


@router.delete("/keys/{key_id}", summary="Delete a key")
async def delete_key(key_id: str) -> dict[str, bool]:
    if not keys.delete(key_id):
        raise HTTPException(status_code=404, detail="No such key.")
    return {"deleted": True}
