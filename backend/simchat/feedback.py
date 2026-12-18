"""Expert feedback on a generated simulation (RQ4).

Two questions, asked under every simulation, structured or JavaScript:

    Does the simulation correspond to your request?   -> `matches_request`
    Is the physics correct?                          -> `physics_correct`

plus an optional comment. The physics question also accepts "unclear", for a
scene that did not show enough to judge — a projectile that lands within a
second, a body too small to follow. That is neither a yes nor a no, and forcing
one would put a guess into the data. Otherwise yes/no rather than a scale, on
purpose: Geisler and
Kortemeyer, benchmarking LLM judges against expert labels on generated physics
exercises, found relevance judged reliably as yes/no and poorly as a degree
($F_1 = 0.47$). "Does this correspond to what you asked" has an answer; "how
relevant, from 1 to 5" mostly measures the rater.

The two questions are kept apart because they can disagree, and each is a
human check on an automated one:

- `matches_request` is ground truth for `agents.simgen.fidelity`, which is
  otherwise a model judging a model.
- `physics_correct` is ground truth for validation and for the evaluation
  harness's comparison with theory --- and the only verdict available at all
  for the JavaScript strategy, whose physics no automated check can read.

Each entry records the `rater` (the name behind a named reviewer key), so the
two experts' grades stay separable. Stored as JSONL beside the traces, keyed by
`trace_id`, so feedback joins to the generation that produced it --- its
prompt, its repairs, its fidelity verdict and its latency --- without
duplicating any of that here. Older rows used `accurate`/`useful`; they are
read back as they are.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from simchat.settings import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_write_failed = False


@dataclass
class Feedback:
    """One rater's response to one simulation."""

    trace_id: str
    """Joins to the generation trace. The only key: everything else about the
    simulation is already recorded there."""
    matches_request: bool | None = None
    """Does the simulation correspond to the request? `None` if unanswered."""
    physics_correct: bool | Literal["unclear"] | None = None
    """Is the physics correct? `"unclear"` if the scene did not show enough to
    judge, `None` if unanswered."""
    comment: str | None = None
    role: str | None = None
    rater: str | None = None
    """The name behind a named reviewer key, else the role."""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def feedback_path() -> Path:
    """Beside the traces, and under the same mount.

    In the container the trace directory is an Azure Files share; container
    storage is ephemeral, so feedback written anywhere else is lost on the next
    redeploy — which for a study running over a single session would mean
    losing the study."""
    settings = get_settings()
    directory = settings.trace_path
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "feedback.jsonl"


def grade_key(row: dict[str, Any]) -> tuple[str, str]:
    """One grade per simulation and rater."""
    return (row.get("trace_id") or "", row.get("rater") or row.get("role") or "")


def replace_grade_lines(path: Path, row: dict[str, Any], *, append: bool) -> None:
    """Drop the lines holding an earlier grade of the same simulation by the same
    rater, then append `row` if `append`. Rewritten through a temporary file
    renamed into place, so a crash leaves the old file or the new one, never a
    half-written one. The caller holds the lock."""
    key = grade_key(row)
    kept: list[str] = []
    changed = False
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                existing = json.loads(line)
            except ValueError:
                kept.append(line)
                continue
            if existing.get("event", "feedback") == "feedback" and grade_key(existing) == key \
                    and "trace_id" in existing:
                changed = True
                continue
            kept.append(line)
    if append:
        kept.append(json.dumps(row, ensure_ascii=False))
        changed = True
    if not changed:
        return
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
    os.replace(tmp, path)


def record(entry: Feedback) -> bool:
    """Store one response, replacing the rater's earlier grade of the same
    simulation. Returns whether it was written.

    Every save carries both answers and the comment as they stand, so the
    latest one is the rater's grade and earlier ones are not kept.

    Failure is logged once and swallowed. A student who cannot submit feedback
    should still have a working simulation, and an exception here would take
    the request down with it."""
    global _write_failed
    settings = get_settings()
    if not settings.enable_traces:
        return False

    try:
        with _lock:
            replace_grade_lines(feedback_path(), entry.as_dict(), append=True)
        return True
    except OSError as exc:
        if not _write_failed:
            _write_failed = True
            logger.warning("cannot write feedback to %s: %s", feedback_path(), exc)
        return False


def read_all() -> list[dict[str, Any]]:
    """Every response recorded, for the evaluation harness."""
    path = feedback_path()
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out
