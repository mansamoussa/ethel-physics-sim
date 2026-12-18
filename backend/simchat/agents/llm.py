"""Azure OpenAI client wrapper.

Async port of `ethel-test/test_ethel.py`, which confirmed the deployment and
key work. Adds what the pipeline needs on top of a plain completion: strict
structured output, token/latency accounting for the traces, a choice between
two model profiles, and a ledger of every call a request makes.

**Model profiles.** `ethel56` is the deployment Ethel runs (`Ethel_56sol`),
which produced the original RQ2/RQ3 results; `astra` is `gpt-6-astra` on a
separate Azure resource, added for the model comparison and the expert
evaluation. The active profile is a context variable, set per request or per
evaluation run with `use_profile`, and defaults to `MODEL_PROFILE`. Every call
in the pipeline — generation, repair, fidelity judge, intent classification,
chat and fallback answers — resolves its client and deployment through it, so
a request never mixes models.

**Call ledger.** `ledger()` opens a per-request record; every model call made
inside it appends one `CallRecord` (purpose, deployment, latency, tokens).
The chat route writes it to the request log, so a request's full cost is on
disk rather than reconstructed from traces that only see generation.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Literal

from openai import AsyncAzureOpenAI

from simchat.settings import get_settings

Profile = Literal["ethel56", "astra"]
PROFILES: tuple[str, ...] = ("ethel56", "astra")

#: What a call is for. Recorded on every ledger entry.
Purpose = Literal["intent", "generate", "repair", "rebuild", "judge", "fallback", "chat", "other"]


@dataclass
class LLMResult:
    """A single completion plus everything the trace log wants to record."""

    text: str
    parsed: Any | None = None
    model: str = ""
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    refusal: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMError(RuntimeError):
    pass


# ── model profiles ────────────────────────────────────────────────────

_PROFILE: ContextVar[str | None] = ContextVar("simchat_model_profile", default=None)


def active_profile() -> str:
    """The profile in force for the current request or run."""
    return _PROFILE.get() or get_settings().model_profile


@contextmanager
def use_profile(profile: str | None) -> Iterator[str]:
    """Run the enclosed calls on `profile` (`None` keeps the configured one)."""
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"unknown model profile {profile!r}; expected one of {PROFILES}")
    token = _PROFILE.set(profile) if profile is not None else None
    try:
        yield active_profile()
    finally:
        if token is not None:
            _PROFILE.reset(token)


def default_deployment(kind: Literal["reasoning", "intent", "fidelity"] = "reasoning") -> str:
    """The deployment a call of this kind uses under the active profile.

    `ethel56` keeps its separate reasoning / intent / fidelity settings, which is
    how the original runs were configured. `astra` is one deployment for all."""
    s = get_settings()
    if active_profile() == "astra":
        return s.astra_deployment
    if kind == "intent":
        return s.intent_deployment
    if kind == "fidelity":
        return s.fidelity_deployment or s.reasoning_deployment
    return s.reasoning_deployment


def profile_configured(profile: str | None = None) -> bool:
    s = get_settings()
    if (profile or active_profile()) == "astra":
        return bool(s.azure_astra_openai_api_key and s.azure_astra_openai_endpoint)
    return s.configured


_clients: dict[str, AsyncAzureOpenAI] = {}


def get_client(profile: str | None = None) -> AsyncAzureOpenAI:
    name = profile or active_profile()
    client = _clients.get(name)
    if client is None:
        s = get_settings()
        if not profile_configured(name):
            variable = "AZURE_ASTRA_OPENAI_API_KEY" if name == "astra" else "AZURE_OPENAI_API_KEY"
            raise LLMError(
                f"Azure OpenAI is not configured for the {name!r} profile. "
                f"Set {variable} in .env (see .env.example)."
            )
        if name == "astra":
            client = AsyncAzureOpenAI(
                api_key=s.azure_astra_openai_api_key,
                azure_endpoint=s.azure_astra_openai_endpoint,
                api_version=s.azure_astra_openai_api_version,
            )
        else:
            client = AsyncAzureOpenAI(
                api_key=s.azure_openai_api_key,
                azure_endpoint=s.azure_openai_endpoint,
                api_version=s.azure_openai_api_version,
            )
        _clients[name] = client
    return client


# ── call ledger ───────────────────────────────────────────────────────


@dataclass
class CallRecord:
    purpose: str
    profile: str
    deployment: str
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_LEDGER: ContextVar[list[CallRecord] | None] = ContextVar("simchat_call_ledger", default=None)


@contextmanager
def ledger() -> Iterator[list[CallRecord]]:
    """Collect every model call made inside the block, in order."""
    calls: list[CallRecord] = []
    token = _LEDGER.set(calls)
    try:
        yield calls
    finally:
        _LEDGER.reset(token)


def record_call(
    *,
    purpose: str,
    deployment: str,
    latency_ms: int,
    usage: Any = None,
    error: str | None = None,
) -> CallRecord:
    """Append one call to the open ledger, if any, and return the record.

    `usage` is the SDK's usage object (or `None`); fields it lacks count as 0,
    so a response without usage — a scripted test client — still records."""
    record = CallRecord(
        purpose=purpose,
        profile=active_profile(),
        deployment=deployment,
        latency_ms=latency_ms,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        reasoning_tokens=_reasoning_tokens(usage),
        error=error,
    )
    calls = _LEDGER.get()
    if calls is not None:
        calls.append(record)
    return record


def _reasoning_tokens(usage: Any) -> int:
    details = getattr(usage, "completion_tokens_details", None)
    return (getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0


# ── completions ───────────────────────────────────────────────────────


def _client_for(timeout: float | None) -> AsyncAzureOpenAI:
    """The client, with a per-call timeout when one is given.

    Without one the OpenAI client waits ten minutes for an answer and then
    retries, so a request that hangs, which happens when a pooled connection
    has quietly died, costs eleven minutes before it succeeds in forty
    seconds. A generation call is cut at a few times the slowest normal one and
    retried once; every other call keeps the client's defaults."""
    client = get_client()
    if timeout is None:
        return client
    return client.with_options(timeout=timeout, max_retries=1)


async def complete(
    messages: list[dict[str, Any]],
    *,
    deployment: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    purpose: str = "other",
    timeout: float | None = None,
) -> LLMResult:
    """Plain text completion. See `_client_for` for `timeout`."""
    model = deployment or default_deployment("reasoning")
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens

    started = time.perf_counter()
    try:
        response = await _client_for(timeout).chat.completions.create(**kwargs)
    except Exception as exc:
        record_call(purpose=purpose, deployment=model,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    error=f"{type(exc).__name__}: {exc}")
        raise
    latency_ms = int((time.perf_counter() - started) * 1000)

    choice = response.choices[0]
    usage = response.usage
    record_call(purpose=purpose, deployment=model, latency_ms=latency_ms, usage=usage)
    return LLMResult(
        text=choice.message.content or "",
        model=model,
        latency_ms=latency_ms,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        reasoning_tokens=_reasoning_tokens(usage),
        refusal=getattr(choice.message, "refusal", None),
    )


async def complete_structured(
    messages: list[dict[str, Any]],
    *,
    schema: dict[str, Any],
    schema_name: str,
    deployment: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    purpose: str = "other",
    timeout: float | None = None,
) -> LLMResult:
    """Completion constrained to a JSON Schema. See `_client_for` for `timeout`.

    `schema` must already satisfy Azure's strict-mode rules — build it with
    `simchat.schema.spec.strict_schema()` rather than passing
    `Model.model_json_schema()` directly, or the API rejects the request.
    """
    model = deployment or default_deployment("reasoning")
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema,
                "strict": True,
            },
        },
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens

    started = time.perf_counter()
    try:
        response = await _client_for(timeout).chat.completions.create(**kwargs)
    except Exception as exc:
        record_call(purpose=purpose, deployment=model,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    error=f"{type(exc).__name__}: {exc}")
        raise
    latency_ms = int((time.perf_counter() - started) * 1000)

    choice = response.choices[0]
    usage = response.usage
    record_call(purpose=purpose, deployment=model, latency_ms=latency_ms, usage=usage)
    text = choice.message.content or ""
    refusal = getattr(choice.message, "refusal", None)

    parsed: Any | None = None
    if text and not refusal:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Strict mode should make this unreachable; if it fires, the repair
            # loop treats it as a tier-A failure rather than crashing.
            parsed = None

    return LLMResult(
        text=text,
        parsed=parsed,
        model=model,
        latency_ms=latency_ms,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        reasoning_tokens=_reasoning_tokens(usage),
        refusal=refusal,
    )
