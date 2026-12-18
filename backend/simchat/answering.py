"""Answer one message: the pipeline the chat endpoint runs, outside any HTTP request.

Shared by `POST /api/chat` and the expert evaluation's batch worker, so a
question asked in a batch goes through exactly what a question asked in the
chat does: the chosen model profile for every call, intent detection, the
generator and its checks, and one line in the request log with the duration
and every model call.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from simchat import request_log
from simchat.agents import llm
from simchat.agents.simgen import trace as trace_log
from simchat.flows import sim_intent_chat


class ProfileNotConfigured(RuntimeError):
    """The chosen model has no key or endpoint in the environment."""

    def __init__(self, profile: str) -> None:
        variable = "AZURE_ASTRA_OPENAI_API_KEY" if profile == "astra" else "AZURE_OPENAI_API_KEY"
        super().__init__(
            f"Azure OpenAI is not configured for the {profile!r} model. "
            f"Set {variable} in .env (see .env.example)."
        )
        self.profile = profile


@dataclass
class Answer:
    state: dict[str, Any]
    """The flow's final state: answer kind and text, spec or html, intent, trace id."""
    profile: str
    """The model profile that answered."""
    duration_ms: int


async def answer(
    messages: list[dict[str, Any]],
    *,
    rater: str | None,
    key_id: str | None = None,
    strategy: str | None = None,
    model: str | None = None,
    intent_options: dict[str, Any] | None = None,
    previous_spec: dict[str, Any] | None = None,
    previous_html: str | None = None,
    previous_diagram: dict[str, Any] | None = None,
    force_simulation: bool = False,
    fallback_to_js: bool = False,
    source: str | None = None,
    conversation_id: str | None = None,
) -> Answer:
    """Run the pipeline on `messages` and log the request, successful or not.

    `source` names where the request came from (`"chat"` or `"evaluation"`)
    and is written to the log line as it is. `conversation_id` is the chat
    conversation it belongs to, recorded on the log line and on every trace.

    Raises `ProfileNotConfigured` before any call when the model has no
    credentials, and re-raises whatever the pipeline raises after logging it;
    turning either into an HTTP status is the caller's business.
    """
    with llm.use_profile(model) as profile:
        if not llm.profile_configured(profile):
            raise ProfileNotConfigured(profile)

        request_id = request_log.new_request_id()
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        state: dict[str, Any] = {}
        error: str | None = None
        with llm.ledger() as calls, trace_log.in_conversation(conversation_id):
            try:
                state = await sim_intent_chat.run(
                    messages,
                    intent_options=intent_options,
                    strategy=strategy,
                    role=rater,
                    previous_spec=previous_spec,
                    previous_html=previous_html,
                    previous_diagram=previous_diagram,
                    force_simulation=force_simulation,
                    fallback_to_js=fallback_to_js,
                )
            except asyncio.CancelledError:
                error = "cancelled: stopped from the evaluation page"
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                duration_ms = int((time.perf_counter() - started) * 1000)
                request_log.write(request_log.entry(
                    request_id=request_id,
                    started_at=started_at,
                    duration_ms=duration_ms,
                    rater=rater,
                    profile=profile,
                    key_id=key_id,
                    requested_strategy=strategy,
                    calls=calls,
                    state=dict(state),
                    error=error,
                    source=source,
                    conversation_id=conversation_id,
                    message=next(
                        (str(m.get("content") or "") for m in reversed(messages)
                         if m.get("role") == "user"),
                        None,
                    ),
                ))
    return Answer(state=state, profile=profile, duration_ms=duration_ms)
