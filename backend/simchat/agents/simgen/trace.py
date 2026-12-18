"""Append-only JSONL trace of every generation attempt.

This is the RQ2 dataset. It is written by the ordinary runtime path, not only
by the evaluation harness, so a semester of student use produces the same
records a batch run does — and the two can be analysed together.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simchat.settings import get_settings

_lock = threading.Lock()

_logger = logging.getLogger(__name__)

#: Set once the first trace write fails, so the warning is logged one time
#: rather than on every generation. A mount that is missing stays missing, and
#: an error repeated per request is noise that buries whatever came next.
_write_failed = False


@dataclass
class Attempt:
    """One generate-then-validate cycle."""

    index: int
    """0 for the first generation, 1+ for repair attempts."""
    raw_response: str
    issues: list[dict[str, Any]] = field(default_factory=list)
    ok: bool = False
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    refusal: str | None = None
    error: str | None = None


_CONVERSATION: ContextVar[str | None] = ContextVar("simchat_conversation", default=None)


@contextmanager
def in_conversation(conversation_id: str | None) -> Iterator[None]:
    """Every trace written inside belongs to this chat conversation. Set once
    per request (`simchat.answering`), so each generator, the fallback and the
    diagram branch alike record it without being handed it."""
    token = _CONVERSATION.set(conversation_id)
    try:
        yield
    finally:
        _CONVERSATION.reset(token)


@dataclass
class GenerationTrace:
    """One end-to-end request, from student message to rendered spec or refusal."""

    request: str
    strategy: str
    model: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    scenario: str | None = None
    """Set by the evaluation harness; null for live student traffic."""
    role: str | None = None
    """Which access key produced this trace — `author` or `reviewer`.

    Null for the eval harness and for unauthenticated local runs. Recorded so
    that `reviewer` sessions on a deployed instance can be separated from
    `author` development traffic when the RQ2 dataset is analysed; without it
    the two land in one undifferentiated pile and no later filter can tell them
    apart.
    """
    condition: str = "final"
    """Prompt version; `initial` only when the evaluation reproduces its first run."""
    conversation: str | None = None
    """The excerpt of earlier turns the generator received with `request`.

    A follow-up such as "I mean visually" means nothing on its own; this is
    what makes it, and any grade given to its simulation, interpretable."""
    previous_simulation: bool = False
    """Whether the simulation already on screen was sent with the request, so
    a follow-up could edit it. Never set by the benchmark, whose requests are
    all self-contained."""
    conversation_id: str | None = field(default_factory=lambda: _CONVERSATION.get())
    """The saved chat conversation this request belongs to
    (`simchat.conversations`), joining a follow-up to the request it followed.
    Null for the evaluation page, the benchmark, and chats before ids existed."""
    attempts: list[Attempt] = field(default_factory=list)
    succeeded: bool = False
    final_spec: dict[str, Any] | None = None
    total_latency_ms: int = 0
    fidelity: dict[str, Any] | None = None
    """Verdict from `agents.simgen.fidelity`, or null when it did not run.

    Recorded separately from `attempts` because it asks a different question
    from the validators: not whether the spec holds together, but whether it is
    a simulation of what was asked for. Keeping it in the trace is what lets
    the two failure kinds be counted apart when the dataset is analysed."""
    out_of_scope: bool = False
    """True when the request needed physics the schema cannot express.

    Distinct from `succeeded = False`, which means generation broke. This one
    means generation worked and the answer is still not a simulation — the
    student gets prose. Counting the two together would hide the schema's
    expressiveness ceiling inside the failure rate."""

    @property
    def repair_count(self) -> int:
        """Repairs used. 0 means the first generation validated cleanly."""
        return max(0, len(self.attempts) - 1)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def write(trace: GenerationTrace) -> Path | None:
    """Append `trace` to today's trace file. Never raises — losing a trace must
    not cost a student their simulation.

    Swallowing the error is right for the request and wrong for the operator:
    a share that failed to mount looks exactly like a working one from the
    outside, and the RQ2 dataset quietly goes nowhere while every simulation
    still renders. So the first failure is logged, once, with the path it was
    trying to write. That is the difference between noticing on the next
    deployment and noticing when the data is needed.
    """
    global _write_failed

    settings = get_settings()
    if not settings.enable_traces:
        return None

    try:
        directory = settings.trace_path
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"generation-{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        line = json.dumps(trace.as_dict(), ensure_ascii=False)
        with _lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return path
    except OSError as exc:
        with _lock:
            first_failure = not _write_failed
            _write_failed = True
        if first_failure:
            _logger.error(
                "Trace write failed; traces are being lost. Target: %s (%s: %s). "
                "In a container this usually means the file share is not mounted "
                "at that path — check the volume and volumeMount names match.",
                settings.trace_path,
                type(exc).__name__,
                exc,
            )
        return None


def read_all(directory: str | Path | None = None) -> list[dict[str, Any]]:
    """Load every trace on disk, for the evaluation report."""
    base = Path(directory) if directory else get_settings().trace_path
    if not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(base.glob("generation-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a truncated final line from a killed process
    return out
