"""Saved conversations: the chat's history in its left panel.

Any valid key may keep conversations, and sees only its own (see
`simchat.conversations`). Deleting one hides it; it is kept on the server.
Saving costs no model call, so it does not count against a limited key.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from simchat import conversations, keys
from simchat.auth import Role, current_key, require_access

router = APIRouter(prefix="/conversations", tags=["conversations"])


def owner(
    role: Role = Depends(require_access),
    access: keys.AccessKey | None = Depends(current_key),
) -> str:
    """An issued key's id, or `author` for the author and local development."""
    return conversations.owner_of(access.id if access is not None else None)


class Save(BaseModel):
    messages: list[dict[str, Any]] = Field(..., max_length=conversations.MAX_MESSAGES)


class Rename(BaseModel):
    title: str = Field(..., max_length=200)


def _checked(conversation_id: str) -> str:
    if not conversations.valid_id(conversation_id):
        raise HTTPException(status_code=422, detail="Not a conversation id.")
    return conversation_id


@router.get("", summary="My conversations, latest first")
async def list_conversations(who: str = Depends(owner)) -> dict[str, Any]:
    return {"conversations": conversations.summaries(who)}


@router.get("/{conversation_id}", summary="One conversation with its messages")
async def get_conversation(conversation_id: str, who: str = Depends(owner)) -> dict[str, Any]:
    data = conversations.get(who, _checked(conversation_id))
    if data is None:
        raise HTTPException(status_code=404, detail="No such conversation.")
    return data


@router.put("/{conversation_id}", summary="Save a conversation")
async def save_conversation(conversation_id: str, body: Save, who: str = Depends(owner)) -> dict[str, Any]:
    try:
        data = conversations.save(who, _checked(conversation_id), body.messages)
    except conversations.TooLarge as exc:
        raise HTTPException(status_code=413, detail=f"Too long to save: {exc}.") from exc
    except conversations.Deleted as exc:
        raise HTTPException(status_code=409, detail="This conversation was deleted.") from exc
    return {key: data[key] for key in ("id", "title", "created_at", "updated_at")}


@router.patch("/{conversation_id}", summary="Rename a conversation")
async def rename_conversation(conversation_id: str, body: Rename, who: str = Depends(owner)) -> dict[str, Any]:
    data = conversations.rename(who, _checked(conversation_id), body.title)
    if data is None:
        raise HTTPException(status_code=404, detail="No such conversation.")
    return {key: data[key] for key in ("id", "title", "created_at", "updated_at")}


@router.delete("/{conversation_id}", summary="Delete a conversation")
async def delete_conversation(conversation_id: str, who: str = Depends(owner)) -> dict[str, bool]:
    if not conversations.remove(who, _checked(conversation_id)):
        raise HTTPException(status_code=404, detail="No such conversation.")
    return {"deleted": True}
