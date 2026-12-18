"""Expert evaluation: submit a list of questions, grade the answers as they arrive.

Open to the author and to issued keys without a request limit; a limited key
is refused, since a batch would spend its whole allowance at once and is not
what such a key was issued for. Each person sees only their own questions.
Grading goes through the ordinary `POST /api/feedback`, joined by `trace_id`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from simchat import evaluation, feedback, keys
from simchat.auth import Role, current_key, current_rater, require_access

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


class Caller(BaseModel):
    rater: str
    key_id: str | None = None


def require_unlimited(
    role: Role = Depends(require_access),
    rater: str | None = Depends(current_rater),
    access: keys.AccessKey | None = Depends(current_key),
) -> Caller:
    """The author, or a key with no request limit."""
    if access is not None and access.limit is not None:
        raise HTTPException(
            status_code=403,
            detail="The expert evaluation needs a key without a request limit. Ask the author.",
        )
    return Caller(rater=rater or str(role), key_id=access.id if access is not None else None)


class Submission(BaseModel):
    questions: list[str] = Field(..., min_length=1, max_length=50)
    strategies: list[Literal["json", "js"]] = Field(default_factory=lambda: ["json", "js"], min_length=1)
    model: Literal["ethel56", "astra"] = "astra"
    force_simulation: bool = True
    """Generate a simulation for every question, skipping intent detection."""


class QuestionEdit(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)


def _view(item: evaluation.EvalItem, *, full: bool = False) -> dict[str, Any]:
    data = evaluation.asdict(item) if full else item.summary()
    data["queue_position"] = evaluation.queue_position(item)
    return data


@router.get("/items", summary="My questions and their answers")
async def list_items(caller: Caller = Depends(require_unlimited)) -> dict[str, Any]:
    # Also resumes the worker after a restart left items waiting.
    evaluation.ensure_worker()
    return {"items": [_view(i) for i in evaluation.items_of(caller.rater)]}


@router.get("/items/{item_id}", summary="One question with its simulation")
async def get_item(item_id: str, caller: Caller = Depends(require_unlimited)) -> dict[str, Any]:
    item = evaluation.get(item_id)
    if item is None or item.rater != caller.rater:
        raise HTTPException(status_code=404, detail="No such question.")
    return _view(item, full=True)


@router.post("/items", summary="Submit questions")
async def submit(body: Submission, caller: Caller = Depends(require_unlimited)) -> dict[str, Any]:
    questions = [q.strip() for q in body.questions if q.strip()]
    if not questions:
        raise HTTPException(status_code=422, detail="No question to submit.")
    if any(len(q) > 4000 for q in questions):
        raise HTTPException(status_code=422, detail="A question is longer than 4000 characters.")
    created = evaluation.submit(
        caller.rater, questions, list(dict.fromkeys(body.strategies)), body.model,
        key_id=caller.key_id, force_simulation=body.force_simulation,
    )
    evaluation.ensure_worker()
    return {"items": [_view(i) for i in created]}


@router.patch("/items/{item_id}", summary="Edit a waiting question")
async def edit(item_id: str, body: QuestionEdit, caller: Caller = Depends(require_unlimited)) -> dict[str, Any]:
    item = evaluation.edit_question(item_id, caller.rater, body.question)
    if item is None:
        raise HTTPException(status_code=409, detail="Only a question still waiting can be edited.")
    return {"item": _view(item)}


@router.delete("/items/{item_id}", summary="Remove a question from my list")
async def remove(item_id: str, caller: Caller = Depends(require_unlimited)) -> dict[str, bool]:
    if not evaluation.remove(item_id, caller.rater):
        raise HTTPException(status_code=409, detail="A question being generated must be stopped first.")
    return {"removed": True}


@router.delete("/items", summary="Clear my list")
async def clear(caller: Caller = Depends(require_unlimited)) -> dict[str, int]:
    """Remove all my questions, stopping the one being generated. Grades
    already given stay in the logs."""
    return {"removed": evaluation.clear(caller.rater)}


@router.post("/items/{item_id}/stop", summary="Stop a waiting or running question")
async def stop_one(item_id: str, caller: Caller = Depends(require_unlimited)) -> dict[str, int]:
    return {"stopped": evaluation.stop(caller.rater, item_id)}


@router.post("/stop", summary="Stop all my waiting and running questions")
async def stop_all(caller: Caller = Depends(require_unlimited)) -> dict[str, int]:
    return {"stopped": evaluation.stop(caller.rater)}


@router.post("/items/{item_id}/retry", summary="Queue a failed or stopped question again")
async def retry(item_id: str, caller: Caller = Depends(require_unlimited)) -> dict[str, Any]:
    item = evaluation.retry(item_id, caller.rater)
    if item is None:
        raise HTTPException(status_code=409, detail="Only a failed or stopped question can be retried.")
    evaluation.ensure_worker()
    return {"item": _view(item)}


@router.get("/grades", summary="My grades of my evaluation answers")
async def grades(caller: Caller = Depends(require_unlimited)) -> dict[str, Any]:
    traces = {i.trace_id for i in evaluation.items_of(caller.rater) if i.trace_id}
    return {"grades": {
        row["trace_id"]: {k: row.get(k) for k in ("matches_request", "physics_correct", "comment", "created_at")}
        for row in feedback.read_all()
        if row.get("rater") == caller.rater and row.get("trace_id") in traces
    }}


# ── an expert's evaluation, shared read-only ──────────────────────────
#
# The first expert evaluated in the chat, not on this page. Their answers and
# grades are exported from the Azure logs by `eval/export_expert_set.py` into
# `simchat/data/expert_set.json`, anonymised, and shown here to every key
# holder, limited keys included: reading them costs no model call. Nothing
# here writes a grade; theirs stay exactly as they left them.

EXPERT_SET = Path(__file__).resolve().parent.parent / "data" / "expert_set.json"

#: Fields of an answer that carry the simulation itself, sent one at a time.
_SHARED_PAYLOAD = ("spec", "html", "diagram")


@lru_cache(maxsize=1)
def _expert_set() -> dict[str, Any]:
    if not EXPERT_SET.is_file():
        return {"label": None, "questions": []}
    return json.loads(EXPERT_SET.read_text(encoding="utf-8"))


@router.get("/shared", summary="An expert's evaluation, without the simulations")
async def shared(_: Role = Depends(require_access)) -> dict[str, Any]:
    data = _expert_set()
    return {
        "label": data.get("label"),
        "from": data.get("from"),
        "to": data.get("to"),
        "questions": [
            {**q, "answers": [{k: v for k, v in a.items() if k not in _SHARED_PAYLOAD} | {
                "has_simulation": any(a.get(k) for k in _SHARED_PAYLOAD)} for a in q["answers"]]}
            for q in data.get("questions", [])
        ],
    }


@router.get("/shared/{answer_id}", summary="One answer of the shared evaluation, with its simulation")
async def shared_answer(answer_id: str, _: Role = Depends(require_access)) -> dict[str, Any]:
    for q in _expert_set().get("questions", []):
        for a in q["answers"]:
            if a["id"] == answer_id:
                return {**a, "question": q["question"], "n": q["n"]}
    raise HTTPException(status_code=404, detail="No such answer.")
