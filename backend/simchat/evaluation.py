"""Expert evaluation batches: questions submitted together, answered in the background.

An expert pastes the requests they want to grade (for RQ4, one textbook example
per law), chooses the strategies, and leaves. Each question becomes one item
per strategy, queued here and answered by a single background worker, one after
another, through `simchat.answering.answer`, which is exactly the chat
pipeline. The expert can grade the finished items while the rest are still
being generated, and come back later for the others.

**One worker, in order.** The app runs as a single replica, and generations
for the evaluation should not overlap: running two at once slows both down and
distorts the latency the request log records. Items are answered oldest first,
whoever submitted them.

**Where it lives.** `evaluation-items.json` beside the traces, on the mounted
share in the deployment, written through a temporary file under a lock, like
the key store. An item that was being answered when the app stopped is queued
again when it starts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simchat.settings import get_settings

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_worker: asyncio.Task | None = None
_current: str | None = None
"""The item the worker is answering right now, if any."""

QUEUED, RUNNING, DONE, FAILED, STOPPED = "queued", "running", "done", "failed", "stopped"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EvalItem:
    id: str
    rater: str
    """Who submitted it: the issued key's name, or `author`."""
    question: str
    strategy: str
    profile: str
    batch_id: str
    key_id: str | None = None
    force_simulation: bool = True
    """Always build something, a simulation or a 2D diagram, never a chat
    answer (default on the evaluation page; see
    `sim_intent_chat.SimIntentState.force_simulation`)."""
    status: str = QUEUED
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: int | None = None
    answer_kind: str | None = None
    """`simulation`, `diagram`, `text` or `error`, as in the chat."""
    text: str | None = None
    spec: dict[str, Any] | None = None
    html: str | None = None
    diagram: dict[str, Any] | None = None
    trace_id: str | None = None
    intent: dict[str, Any] | None = None
    out_of_scope: bool = False
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        """Everything but the scene, for the list the page polls."""
        data = asdict(self)
        data.pop("spec")
        data.pop("html")
        data.pop("diagram")
        return data


def store_path() -> Path:
    return get_settings().trace_path / "evaluation-items.json"


_KNOWN = {f.name for f in fields(EvalItem)}


def _load() -> list[EvalItem]:
    path = store_path()
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [EvalItem(**{k: v for k, v in row.items() if k in _KNOWN}) for row in raw.get("items", [])]


def _save(items: list[EvalItem]) -> None:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps({"items": [asdict(i) for i in items]}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def all_items() -> list[EvalItem]:
    with _lock:
        return _load()


def items_of(rater: str) -> list[EvalItem]:
    return [i for i in all_items() if i.rater == rater]


def get(item_id: str) -> EvalItem | None:
    return next((i for i in all_items() if i.id == item_id), None)


def submit(
    rater: str,
    questions: list[str],
    strategies: list[str],
    profile: str,
    key_id: str | None = None,
    force_simulation: bool = True,
) -> list[EvalItem]:
    """Queue one item per question and strategy, in the order given."""
    batch_id = uuid.uuid4().hex
    new = [
        EvalItem(id=uuid.uuid4().hex, rater=rater, question=q.strip(), strategy=s,
                 profile=profile, batch_id=batch_id, key_id=key_id,
                 force_simulation=force_simulation)
        for q in questions if q.strip()
        for s in strategies
    ]
    with _lock:
        items = _load()
        items.extend(new)
        _save(items)
    return new


def _update(item_id: str, **changes: Any) -> EvalItem | None:
    with _lock:
        items = _load()
        for item in items:
            if item.id == item_id:
                for name, value in changes.items():
                    setattr(item, name, value)
                _save(items)
                return item
    return None


def edit_question(item_id: str, rater: str, question: str) -> EvalItem | None:
    """Change a question that has not been answered yet. `None` if the item is
    not the rater's or is no longer waiting."""
    item = get(item_id)
    if item is None or item.rater != rater or item.status != QUEUED:
        return None
    return _update(item_id, question=question.strip())


def remove(item_id: str, rater: str) -> bool:
    """Remove one of the rater's items from the page, unless it is being
    answered (stop it first). A grade already given is not lost: it is stored
    with the generation's trace, which the item only points to."""
    with _lock:
        items = _load()
        target = next((i for i in items if i.id == item_id), None)
        if target is None or target.rater != rater or target.status == RUNNING:
            return False
        _save([i for i in items if i.id != item_id])
        return True


def clear(rater: str) -> int:
    """Remove all of the rater's items, stopping the one being answered."""
    stop(rater)
    with _lock:
        items = _load()
        kept = [i for i in items if i.rater != rater]
        _save(kept)
        return len(items) - len(kept)


def retry(item_id: str, rater: str) -> EvalItem | None:
    """Queue a failed or stopped item again."""
    item = get(item_id)
    if item is None or item.rater != rater or item.status not in (FAILED, STOPPED):
        return None
    return _update(item_id, status=QUEUED, error=None, started_at=None, finished_at=None)


def stop(rater: str, item_id: str | None = None) -> int:
    """Stop the rater's waiting items and the one being answered, or only
    `item_id`. Other raters' items are not touched. Returns how many stopped.

    A running item is stopped by cancelling the worker in the middle of its
    model call; the worker is restarted for whatever else is waiting."""
    with _lock:
        items = _load()
        stopped = 0
        for item in items:
            if item.rater != rater or (item_id is not None and item.id != item_id):
                continue
            if item.status == QUEUED:
                item.status = STOPPED
                stopped += 1
        _save(items)
    running = get(_current) if _current else None
    if (running is not None and running.rater == rater and running.status == RUNNING
            and (item_id is None or running.id == item_id)
            and _worker is not None and not _worker.done()):
        _worker.cancel()
        _worker.add_done_callback(lambda _task: ensure_worker())
        stopped += 1
    return stopped


def queue_position(item: EvalItem) -> int | None:
    """How many items will be answered before this one (0: next)."""
    if item.status != QUEUED:
        return None
    queued = sorted((i for i in all_items() if i.status == QUEUED), key=lambda i: i.created_at)
    return next((n for n, i in enumerate(queued) if i.id == item.id), None)


def requeue_interrupted() -> int:
    """Queue again the items that were being answered when the app stopped."""
    with _lock:
        items = _load()
        stuck = [i for i in items if i.status == RUNNING]
        for item in stuck:
            item.status = QUEUED
            item.started_at = None
        if stuck:
            _save(items)
        return len(stuck)


def _next_queued() -> EvalItem | None:
    queued = [i for i in all_items() if i.status == QUEUED]
    return min(queued, key=lambda i: i.created_at) if queued else None


async def process(item: EvalItem) -> None:
    """Answer one item and store the result."""
    from simchat.answering import answer

    global _current
    _current = item.id
    _update(item.id, status=RUNNING, started_at=_now())
    try:
        result = await answer(
            [{"role": "user", "content": item.question}],
            rater=item.rater,
            key_id=item.key_id,
            strategy=item.strategy,
            model=item.profile,
            force_simulation=item.force_simulation,
            source="evaluation",
        )
    except asyncio.CancelledError:
        # Stopped from the page; an item removed meanwhile is simply gone.
        _update(item.id, status=STOPPED, finished_at=_now())
        raise
    except Exception as exc:  # recorded on the item; the worker moves on
        logger.warning("evaluation item %s failed: %s", item.id, exc)
        _update(item.id, status=FAILED, finished_at=_now(), error=f"{type(exc).__name__}: {exc}")
        return
    finally:
        _current = None

    state = result.state
    _update(
        item.id,
        status=DONE,
        finished_at=_now(),
        duration_ms=result.duration_ms,
        answer_kind=state.get("answer_kind", "text"),
        text=state.get("assistant_answer", ""),
        spec=state.get("simulation_spec"),
        html=state.get("simulation_html"),
        diagram=state.get("diagram_spec"),
        trace_id=state.get("trace_id"),
        intent={
            "intent": state.get("intent", "chat"),
            "confidence": state.get("intent_confidence", 0.0),
            "matched": bool(state.get("intent_matched")),
            "forced": bool(state.get("force_simulation")),
        },
        out_of_scope=bool(state.get("out_of_scope")),
    )


async def _work() -> None:
    while (item := _next_queued()) is not None:
        await process(item)


def ensure_worker() -> None:
    """Start the background worker if items are waiting and none is running."""
    global _worker
    if _worker is not None and not _worker.done():
        return
    if _worker is None:
        # First call in this process: whatever was being answered when the
        # previous one stopped is queued again rather than left "running".
        requeue_interrupted()
    if _next_queued() is None:
        return
    _worker = asyncio.get_running_loop().create_task(_work())
