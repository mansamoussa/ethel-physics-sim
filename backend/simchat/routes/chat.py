"""Chat API.

Response shape is a tagged union on `kind`, which is what lets the frontend
decide between a markdown bubble and a mounted simulation without sniffing the
payload. `intent` and `trace_id` ride along on every response — they cost
nothing and make the RQ3 confusion matrix and the RQ2 traces joinable to real
conversations.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from simchat.agents import llm
from simchat.agents.intent.models import DEFAULT_INTENT_OPTIONS
from simchat.agents.simgen import trace as trace_log
from simchat import keys
from simchat.auth import (
    Role, auth_required, current_key, current_rater, current_role, require_access, require_author,
)
from simchat import answering, conversations, feedback, request_log
from simchat.schema.examples import REFERENCE_SCENARIOS, load_example_json
from simchat.schema.spec import SimulationSpec, strict_schema
from simchat.schema.diagram import DiagramSpec
from simchat.settings import get_settings

#: Everything that costs a model call or exposes research data. The dependency
#: sits on the router rather than on each endpoint so that a route added later
#: is protected by default — the failure mode of the alternative is a new
#: endpoint that is quietly open, which is exactly the kind of thing nobody
#: notices until the Azure bill does.
router = APIRouter(tags=["chat"], dependencies=[Depends(require_access)])

#: Reachable without a key: the container's health probe has no key to present,
#: and the frontend needs to ask whether a key is required before it can decide
#: to show the login screen.
public_router = APIRouter(tags=["public"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    intent_options: dict[str, Any] | None = None
    strategy: Literal["json", "js"] | None = None
    """Override the configured generation strategy for this request alone.

    Sits beside `intent_options`, which already establishes per-request
    override as the way this API is swept. Absent means the configured default,
    which is `json`.
    """
    model: Literal["ethel56", "astra"] | None = None
    """Override the configured model profile (`MODEL_PROFILE`) for this request
    alone. Every model call the request makes uses it."""
    previous_spec: dict[str, Any] | None = None
    """The most recent structured simulation in the conversation, so that a
    follow-up such as "make the ramp steeper" edits it instead of starting over.
    The generator decides whether the request refines it or asks for another."""
    previous_html: str | None = Field(default=None, max_length=200_000)
    """The same for the `js` strategy: the most recent generated document."""
    previous_diagram: dict[str, Any] | None = None
    """The most recent 2D diagram in the conversation, so a follow-up edits it."""
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{6,64}$")
    """The saved conversation this message belongs to, recorded on the request
    log line and the trace so follow-ups can be joined to what they followed."""


class Quota(BaseModel):
    """Requests left on a limited key. Absent for unlimited keys and the author."""

    limit: int
    used: int
    remaining: int


def _quota(entry: keys.AccessKey | None) -> Quota | None:
    if entry is None or entry.limit is None:
        return None
    return Quota(limit=entry.limit, used=entry.used, remaining=entry.remaining or 0)


class IntentInfo(BaseModel):
    intent: str
    confidence: float
    topic: str | None = None
    language: str | None = None
    matched: bool = False


class ChatResponse(BaseModel):
    kind: Literal["text", "simulation", "diagram", "error"]
    text: str
    spec: SimulationSpec | None = None
    diagram: DiagramSpec | None = None
    """Set with `kind: "diagram"`: a 2D diagram, drawn by the frontend as SVG."""
    html: str | None = None
    """Set instead of `spec` when the `js` baseline produced this answer. The
    frontend mounts it in a sandboxed frame; it is never rendered as markup."""
    intent: IntentInfo | None = None
    trace_id: str | None = None
    generation_attempts: int = 0
    strategy: str | None = None
    """The strategy that actually ran, not the one that was asked for. Reported
    back so a session cannot silently disagree with its own traces."""
    model: str | None = None
    """The model profile that answered."""
    quota: Quota | None = None
    """Requests left on the caller's key after this one, when it is limited."""
    fell_back: bool = False
    """The `json` strategy built nothing, and this `html` was written by the
    `js` generator instead, without the theory checks."""
    out_of_scope: bool = False
    """This `text` answer is a refusal to simulate, not a failure to.

    Two quite different things produce `kind: "text"` after a simulation
    intent — generation broke, or the physics is outside what the renderer
    builds — and a client that cannot tell them apart will offer "try again" for
    a request no number of retries will ever satisfy."""


def _upstream_detail(exc: Exception) -> str:
    """Explain an upstream failure in terms of what to go and fix.

    Written after a deployment was renamed on the Azure resource: every request
    returned a raw `NotFoundError: Error code: 404 - {...}` naming neither the
    setting at fault nor the file holding it, which is a long way from the
    two-line change that actually resolves it.
    """
    name = type(exc).__name__
    settings = get_settings()

    if llm.active_profile() == "astra":
        if name == "NotFoundError":
            return (
                f"Azure has no deployment named ASTRA_DEPLOYMENT="
                f"{settings.astra_deployment!r} on {settings.azure_astra_openai_endpoint}. "
                f"({name}: {exc})"
            )
        if name in ("AuthenticationError", "PermissionDeniedError"):
            return (
                "Azure rejected the credentials. Check AZURE_ASTRA_OPENAI_API_KEY in "
                f".env, and that it belongs to {settings.azure_astra_openai_endpoint}. "
                f"({name}: {exc})"
            )

    if name == "NotFoundError":
        return (
            f"Azure has no deployment matching REASONING_DEPLOYMENT="
            f"{settings.reasoning_deployment!r} / INTENT_DEPLOYMENT="
            f"{settings.intent_deployment!r}. Deployments get renamed when a "
            "resource is upgraded — check the current names in the Azure portal "
            f"under the resource for {settings.azure_openai_endpoint}, and update "
            f".env to match. ({name}: {exc})"
        )
    if name in ("AuthenticationError", "PermissionDeniedError"):
        return (
            "Azure rejected the credentials. Check AZURE_OPENAI_API_KEY in .env, "
            f"and that the key belongs to {settings.azure_openai_endpoint}. "
            f"({name}: {exc})"
        )
    if name in ("RateLimitError", "APITimeoutError", "APIConnectionError"):
        return f"Azure is unreachable or throttling; retry shortly. ({name}: {exc})"
    return f"{name}: {exc}"


@router.post("/chat", response_model=ChatResponse, summary="Send a message")
async def chat(
    request: ChatRequest,
    role: Role = Depends(require_access),
    rater: str | None = Depends(current_rater),
    access: keys.AccessKey | None = Depends(current_key),
) -> ChatResponse:
    # Every message counts against a limited key, before any model is called,
    # so a key at its limit costs nothing.
    if access is not None:
        access = keys.consume(access.id)
        if access is None:
            raise HTTPException(
                status_code=429,
                detail="Your request limit has been reached. Ask the author for more.",
            )

    # Both roles may choose either strategy. `js` is gated behind having a key
    # at all, not behind a particular one: the warning that it must never be
    # pointed at students protects learners from unvalidated model-written
    # code, and everyone holding a key here is evaluating the system rather
    # than learning from it. The configured default stays `json` for both, so
    # switching is a deliberate act.
    #
    # The pipeline itself, and the request log line every request leaves, are
    # shared with the expert evaluation's batch worker (`simchat.answering`).
    #
    # In a saved conversation the server writes the turn: the message now, with
    # a placeholder, and the reply when it is ready, so a page closed while it
    # is answered finds it there on return (`simchat.conversations`).
    owner = conversations.owner_of(access.id if access is not None else None)
    pending: str | None = None
    if request.conversation_id:
        asked = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        try:
            pending = conversations.begin_turn(owner, request.conversation_id, asked)
        except conversations.Deleted as exc:
            raise HTTPException(status_code=409, detail="This conversation was deleted.") from exc
        except conversations.TooLarge as exc:
            raise HTTPException(status_code=413, detail=f"This conversation is full: {exc}.") from exc

    def close_turn(reply: dict[str, Any]) -> None:
        if request.conversation_id and pending:
            conversations.finish_turn(owner, request.conversation_id, pending, reply)

    async def turn() -> ChatResponse:
        try:
            result = await answering.answer(
                [m.model_dump() for m in request.messages],
                # The rater's name when a named key was used, so traces of the
                # two experts stay separable; otherwise the role.
                rater=rater or role,
                key_id=access.id if access is not None else None,
                strategy=request.strategy,
                model=request.model,
                intent_options=request.intent_options,
                previous_spec=request.previous_spec,
                previous_html=request.previous_html,
                previous_diagram=request.previous_diagram,
                # The chat answers a request the structured strategy cannot
                # build with a JavaScript page, marked as unchecked. The
                # evaluation page does not: it runs both strategies on every
                # question.
                fallback_to_js=True,
                source="chat",
                conversation_id=request.conversation_id,
            )
        except answering.ProfileNotConfigured as exc:
            close_turn({"role": "assistant", "kind": "error", "text": str(exc)})
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            # Explained under the profile the request asked for, since the
            # explanation names that profile's settings.
            with llm.use_profile(request.model):
                detail = _upstream_detail(exc)
            close_turn({"role": "assistant", "kind": "error", "text": detail})
            raise HTTPException(status_code=502, detail=detail) from exc
        response = _response(result.state, result.profile, access)
        close_turn(_as_message(response, result.duration_ms))
        return response

    # Shielded: a client that goes away cancels this handler, not the turn,
    # which runs to the end and lands in the conversation.
    task = asyncio.create_task(turn())
    return await asyncio.shield(task)


def _response(state: dict[str, Any], profile: str, access: keys.AccessKey | None) -> ChatResponse:
    spec_payload = state.get("simulation_spec")
    diagram_payload = state.get("diagram_spec")
    return ChatResponse(
        kind=state.get("answer_kind", "text"),
        text=state.get("assistant_answer", ""),
        spec=SimulationSpec.model_validate(spec_payload) if spec_payload else None,
        html=state.get("simulation_html"),
        diagram=DiagramSpec.model_validate(diagram_payload) if diagram_payload else None,
        intent=IntentInfo(
            intent=state.get("intent", "chat"),
            confidence=state.get("intent_confidence", 0.0),
            topic=state.get("intent_topic"),
            language=state.get("intent_language"),
            matched=bool(state.get("intent_matched")),
        ),
        trace_id=state.get("trace_id"),
        generation_attempts=state.get("generation_attempts", 0),
        strategy=state.get("strategy"),
        model=profile,
        quota=_quota(access),
        out_of_scope=bool(state.get("out_of_scope")),
        fell_back=bool(state.get("fell_back")),
    )


def _as_message(response: ChatResponse, duration_ms: int) -> dict[str, Any]:
    """The reply as the chat page keeps it (`Message` in `ChatPage.tsx`)."""
    return {
        "role": "assistant",
        "kind": response.kind,
        "text": response.text,
        "spec": response.spec.model_dump() if response.spec else None,
        "html": response.html,
        "diagram": response.diagram.model_dump() if response.diagram else None,
        "intent": response.intent.model_dump() if response.intent else None,
        "attempts": response.generation_attempts,
        "traceId": response.trace_id,
        "strategy": response.strategy,
        "model": response.model,
        "fellBack": response.fell_back,
        "durationMs": duration_ms,
    }


class FeedbackRequest(BaseModel):
    """One rater's response to one simulation, structured or JavaScript.

    Both answers are optional: a rater may answer one question and not the
    other, and half an answer is worth more than none."""

    trace_id: str
    matches_request: bool | None = None
    physics_correct: bool | Literal["unclear"] | None = None
    comment: str | None = None


@router.post("/feedback", summary="Rate a generated simulation")
async def submit_feedback(
    request: FeedbackRequest,
    role: Role | None = Depends(current_role),
    rater: str | None = Depends(current_rater),
) -> dict[str, bool]:
    """Record what a rater thought of a simulation.

    Never fails the caller. Feedback that cannot be stored is a lost data
    point; an error here would be a broken page under a working simulation."""
    grade = feedback.Feedback(
        trace_id=request.trace_id,
        matches_request=request.matches_request,
        physics_correct=request.physics_correct,
        comment=(request.comment or "").strip()[:2000] or None,
        role=role.value if hasattr(role, "value") else (str(role) if role else None),
        rater=rater,
    )
    stored = feedback.record(grade)
    # The grade also goes into the request log, beside the request it judges,
    # replacing the rater's earlier grade of the same simulation.
    request_log.write_feedback(grade.as_dict())
    return {"stored": stored}


@router.get("/examples", summary="List reference scenarios")
async def list_examples() -> dict[str, Any]:
    """The hand-authored reference specs.

    Served so the frontend can exercise the renderer — and the eval harness can
    check parity — without spending a model call.
    """
    return {
        "scenarios": [
            {"name": name, "law": law, "spec": load_example_json(name)}
            for name, law in REFERENCE_SCENARIOS.items()
        ]
    }


@router.get("/examples/{name}", summary="Get one reference scenario")
async def get_example(name: str) -> dict[str, Any]:
    try:
        return load_example_json(name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/schema", summary="SimulationSpec JSON Schema")
async def get_schema() -> dict[str, Any]:
    """The strict schema actually sent to the model — useful when debugging a
    generation failure, and the source for the frontend's generated types."""
    return strict_schema(SimulationSpec)


@router.get("/traces", summary="Generation traces")
async def get_traces(
    limit: int = 50, _: Role = Depends(require_author)
) -> dict[str, Any]:
    """Generation traces. Author key only — these are verbatim student prompts
    and model responses, which is research data rather than something a
    deployment should hand to whoever asks.

    Kept free of thesis vocabulary because FastAPI publishes endpoint
    docstrings at `/docs` and `/openapi.json`, which the deployed site serves.
    """
    traces = trace_log.read_all()
    return {"count": len(traces), "traces": traces[-limit:]}


@public_router.get("/health", summary="Health check")
async def health(role: Role | None = Depends(current_role)) -> dict[str, Any]:
    """Unauthenticated, because the container platform's probe cannot present a
    key. Kept thin for that reason: deployment names and thresholds are shown
    only to the author, since an open endpoint on a public URL should not
    describe the Azure resources behind it."""
    settings = get_settings()
    body: dict[str, Any] = {"ok": True, "configured": llm.profile_configured()}
    if role == "author":
        body |= {
            "strategy": settings.simgen_strategy,
            "intent_threshold": DEFAULT_INTENT_OPTIONS["confidence_threshold"],
            "model_profile": settings.model_profile,
            "reasoning_deployment": llm.default_deployment(),
            "traces_at": str(settings.trace_path),
        }
    return body


@public_router.get("/session", summary="Who am I")
async def session(
    role: Role | None = Depends(current_role),
    rater: str | None = Depends(current_rater),
    access: keys.AccessKey | None = Depends(current_key),
) -> dict[str, Any]:
    """What the frontend needs to decide between the chat and the login screen.

    `auth_required` false is the local case: no keys configured, so there is
    nothing to log in to and the gate renders nothing.
    """
    settings = get_settings()
    return {
        "auth_required": auth_required(),
        "authenticated": role is not None,
        "role": role,
        "name": rater,
        "quota": _quota(access).model_dump() if _quota(access) else None,
        "default_strategy": settings.simgen_strategy,
        "model_profile": settings.model_profile,
        # Any authenticated role may switch. Unauthenticated callers never
        # reach the chat endpoint at all, so there is nothing to show them.
        "can_switch_strategy": role is not None,
    }
