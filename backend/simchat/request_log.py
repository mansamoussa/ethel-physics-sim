"""One line per chat request and per grade: who asked, which model answered,
what it cost, and what the rater thought of it.

The generation trace records the attempts of one simulation. It does not see
the intent classification that routed the request there, the fidelity judge's
tokens, the fallback answer written when generation failed, or plain chat
answers at all — and it says nothing about how long the student actually
waited. This log does: every request gets one line with its end-to-end
duration and every model call it made (`agents.llm` ledger), each with its
purpose, deployment, latency and tokens in and out.

Each grade a rater submits is logged here too, as an `event: "feedback"` line
beside the request it judges, so the log alone shows the whole exchange; the
same grade is also kept in `feedback.jsonl`.

Written beside the traces (`requests-YYYY-MM-DD.jsonl`), on the same mount, and
joined to them and to the feedback by `trace_id`. Like the trace writer it
never raises: losing a log line must not cost anyone their answer.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simchat.agents.llm import CallRecord
from simchat.settings import get_settings

_logger = logging.getLogger(__name__)
_lock = threading.Lock()
_write_failed = False


def new_request_id() -> str:
    return uuid.uuid4().hex


def entry(
    *,
    request_id: str,
    started_at: str,
    duration_ms: int,
    rater: str | None,
    profile: str,
    key_id: str | None = None,
    requested_strategy: str | None,
    calls: list[CallRecord],
    state: dict[str, Any] | None = None,
    error: str | None = None,
    message: str | None = None,
    source: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Assemble one log line from the flow's final state and the call ledger.

    `message` is what the person typed. It is recorded for every request, not
    only for those that produce a simulation: a simulation request the intent
    classifier missed is answered as text and leaves no generation trace, so
    without it the log would show that something was asked but not what.
    """
    state = state or {}
    return {
        "event": "request",
        "request_id": request_id,
        # The chat or the expert evaluation page. `intent.forced` hinted at it,
        # but only while "always generate" was ticked on the evaluation page.
        "source": source,
        # The saved chat conversation, joining a follow-up to what it followed.
        "conversation_id": conversation_id,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "rater": rater,
        "key_id": key_id,
        "profile": profile,
        "message": message,
        "strategy": state.get("strategy") or requested_strategy,
        "intent": {
            "label": state.get("intent"),
            "confidence": state.get("intent_confidence"),
            "matched": bool(state.get("intent_matched")),
            # Set when the classifier was skipped (expert evaluation page).
            "forced": bool(state.get("force_simulation")),
        },
        "answer_kind": state.get("answer_kind") or ("error" if error else None),
        "out_of_scope": bool(state.get("out_of_scope")),
        "trace_id": state.get("trace_id"),
        # The `json` attempt that built nothing, when the `js` generator answered.
        "fell_back": bool(state.get("fell_back")),
        "declined_trace_id": state.get("declined_trace_id"),
        "error": error,
        "calls": [c.as_dict() for c in calls],
        "totals": {
            "calls": len(calls),
            "prompt_tokens": sum(c.prompt_tokens for c in calls),
            "completion_tokens": sum(c.completion_tokens for c in calls),
            "reasoning_tokens": sum(c.reasoning_tokens for c in calls),
            "model_latency_ms": sum(c.latency_ms for c in calls),
        },
    }


def feedback_event(grade: dict[str, Any]) -> dict[str, Any]:
    """A rater's grade as a request-log line (`event: "feedback"`)."""
    return {"event": "feedback", **grade}


def write(line: dict[str, Any]) -> Path | None:
    """Append `line` to today's request log. Never raises."""
    global _write_failed

    settings = get_settings()
    if not settings.enable_traces:
        return None
    try:
        directory = settings.trace_path
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"requests-{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        text = json.dumps(line, ensure_ascii=False)
        with _lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        return path
    except OSError as exc:
        with _lock:
            first_failure = not _write_failed
            _write_failed = True
        if first_failure:
            _logger.error("Request log write failed (%s): %s", settings.trace_path, exc)
        return None


def write_feedback(grade: dict[str, Any]) -> Path | None:
    """Put a rater's grade in today's request log, replacing their earlier
    grade of the same simulation wherever it was logged (a simulation may be
    graded again on a later day). Never raises."""
    from simchat.feedback import replace_grade_lines

    global _write_failed

    settings = get_settings()
    if not settings.enable_traces:
        return None
    line = feedback_event(grade)
    try:
        directory = settings.trace_path
        directory.mkdir(parents=True, exist_ok=True)
        today = directory / f"requests-{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        with _lock:
            for path in sorted(directory.glob("requests-*.jsonl")):
                if path != today:
                    replace_grade_lines(path, line, append=False)
            replace_grade_lines(today, line, append=True)
        return today
    except OSError as exc:
        with _lock:
            first_failure = not _write_failed
            _write_failed = True
        if first_failure:
            _logger.error("Request log write failed (%s): %s", settings.trace_path, exc)
        return None


def read_all(directory: str | Path | None = None) -> list[dict[str, Any]]:
    """Every request line on disk, oldest file first."""
    root = Path(directory) if directory else get_settings().trace_path
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("requests-*.jsonl")):
        for raw in path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw:
                try:
                    out.append(json.loads(raw))
                except ValueError:
                    continue
    return out
