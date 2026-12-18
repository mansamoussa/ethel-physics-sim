"""The benchmark simulations, for review by hand on the `/review` page.

The set is the main run (final prompts) on both models and both strategies,
exported from the stored evaluation results by `eval/export_review_set.py` into
`simchat/data/review_set.json`, together with the benchmark's own checks for
each simulation. Nothing here generates or scores anything.

The author grades each simulation with the same two questions as the experts,
through the ordinary `POST /api/feedback`: the stored `trace_id` is the join
key. Any key holder may open the page and see the author's grades; only the
author's session lets them be changed, and that is enforced where grades are
read, since a grade from any other rater is simply not returned here.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from simchat import feedback
from simchat.auth import require_access

router = APIRouter(prefix="/review", tags=["review"], dependencies=[Depends(require_access)])

REVIEW_SET = Path(__file__).resolve().parent.parent / "data" / "review_set.json"

#: Fields of an item that carry the simulation itself, sent only one at a time.
_PAYLOAD = ("spec", "html")


@lru_cache(maxsize=1)
def _items() -> dict[str, dict[str, Any]]:
    if not REVIEW_SET.is_file():
        return {}
    raw = json.loads(REVIEW_SET.read_text(encoding="utf-8"))
    return {item["trace_id"]: item for item in raw.get("items", []) if item.get("trace_id")}


@router.get("/items", summary="List the benchmark simulations")
async def list_items() -> dict[str, Any]:
    """Every simulation with its checks, without the scenes themselves."""
    return {
        "items": [
            {k: v for k, v in item.items() if k not in _PAYLOAD}
            for item in _items().values()
        ]
    }


@router.get("/items/{trace_id}", summary="One benchmark simulation")
async def get_item(trace_id: str) -> dict[str, Any]:
    item = _items().get(trace_id)
    if item is None:
        raise HTTPException(status_code=404, detail="No such simulation in the review set.")
    return item


@router.get("/grades", summary="The author's grades of the benchmark simulations")
async def author_grades() -> dict[str, Any]:
    """One grade per simulation (the store keeps only the latest), from the
    author only, for the simulations in the review set."""
    ids = _items()
    grades = {
        row["trace_id"]: {
            k: row.get(k) for k in ("matches_request", "physics_correct", "comment", "created_at")
        }
        for row in feedback.read_all()
        if row.get("rater") == "author" and row.get("trace_id") in ids
    }
    return {"grades": grades}
