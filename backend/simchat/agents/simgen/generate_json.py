"""Structured-JSON simulation generation with a validation-and-repair loop.

This is the learner-facing path. The model never emits code; it fills in a
schema that a fixed renderer knows how to draw, and every candidate is checked
before a student sees it.

    generate → validate → (repair)* → render
                  │
                  └─ still failing after N repairs → plain text, never a
                     broken canvas

Direct JavaScript generation lives in `generate_js.py` and exists only as the
RQ2 comparison baseline.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simchat.agents import llm
from simchat.agents.simgen import fidelity as fidelity_check
from simchat.agents.simgen import prompt_text
from simchat.agents.simgen import trace as trace_log
from simchat.schema.examples import load_example_json
from simchat.schema.spec import SimulationSpec, strict_schema
from simchat.schema.validators import ValidationReport, validate
from simchat.settings import get_settings

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

#: Re-exported so existing callers and tests keep working; both now live in
#: `prompt_text`, which can be imported without dragging in the HTTP client.
FEWSHOT = prompt_text.FEWSHOT
system_prompt = prompt_text.system_prompt


@dataclass
class GenerationResult:
    spec: SimulationSpec | None
    report: ValidationReport | None
    trace: trace_log.GenerationTrace
    fidelity: fidelity_check.FidelityVerdict | None = None
    out_of_scope: bool = False
    """The request needed physics the schema cannot express.

    Not a failure: generation worked, the schema is simply the wrong shape for
    the question. The caller answers in prose and says so, rather than
    shipping a scene of different physics — which is what happens when this
    case is folded into ordinary failure and repaired at."""

    @property
    def ok(self) -> bool:
        return self.spec is not None

    @property
    def requested_physics(self) -> str:
        return self.fidelity.requested_physics if self.fidelity else ""

    @property
    def failure_summary(self) -> str:
        if self.out_of_scope and self.fidelity:
            topic = self.fidelity.requested_physics or "this"
            return (
                f"The renderer cannot express the physics this asks for ({topic}). "
                f"{self.fidelity.reason}"
            )
        if self.report is None:
            return "The simulation generator did not return a usable response."
        return self.report.as_prompt_feedback()


#: A specification larger than this is not sent back as context. Generated ones
#: run to a few thousand characters; the cap only guards the prompt against an
#: oversized payload from the client.
PREVIOUS_SPEC_MAX_CHARS = 60_000

PREVIOUS_SPEC_INSTRUCTION = (
    "Simulation currently on screen — the specification produced for an earlier "
    "request in this conversation. If the student's request changes this "
    "simulation (a different value, an added or removed body, control or "
    "readout), return it with only those changes and keep everything else as it "
    "is. If the request asks for a different simulation, ignore it and start a "
    "new one."
)


def _previous_spec_block(previous_spec: dict[str, Any] | None) -> str | None:
    """The simulation on screen, so a follow-up edits it instead of starting over.

    Without it a refinement such as "make the ramp steeper" is generated from
    the conversation text alone: the subject carries over, the scene does not,
    and masses, coefficients or layout change though nobody asked. Whether the
    request refines the scene or asks for another is left to the generator,
    which sees the request, the conversation and the scene together; the
    fidelity judge still checks that the result answers the request.
    """
    if not previous_spec:
        return None
    text = json.dumps(previous_spec, separators=(",", ":"), ensure_ascii=False)
    if len(text) > PREVIOUS_SPEC_MAX_CHARS:
        return None
    return f"{PREVIOUS_SPEC_INSTRUCTION}\n```json\n{text}\n```"


def _user_prompt(
    request: str,
    context: str | None,
    conversation: str | None = None,
    previous_spec: dict[str, Any] | None = None,
) -> str:
    parts = []
    if conversation and conversation.strip():
        # Before the request, so a follow-up such as "give me one simulation
        # example" is read against the subject it refers to rather than in
        # isolation.
        parts.append(
            "Conversation so far — the request continues it, so keep the "
            "simulation on the same subject:\n" + conversation.strip()
        )
    previous = _previous_spec_block(previous_spec)
    if previous:
        parts.append(previous)
    parts.append(f"Student request:\n{request.strip()}")
    if context and context.strip():
        parts.append(
            "Relevant course material — prefer its notation, symbols and "
            "conventions where they apply:\n" + context.strip()
        )
    return "\n\n".join(parts)


def _repair_prompt(report: ValidationReport, attempt: int, total: int) -> str:
    return (
        f"The specification you produced failed validation (attempt {attempt} "
        f"of {total}). Fix every problem listed and return the corrected "
        f"specification in full.\n\n"
        f"{report.as_prompt_feedback()}\n\n"
        "Change only what is needed to resolve these issues. Keep the same "
        "scenario, and re-check that the explanation still matches the "
        "parameters after your edits."
    )


def _fidelity_repair_prompt(verdict: fidelity_check.FidelityVerdict) -> str:
    """Feedback for a spec that validated but demonstrates the wrong physics.

    Worded to forbid the cheap fix. Told only that the scene is wrong, a model
    will keep the geometry and rewrite the title and the explanation around it
    — the scene still shows a pendulum, and now the prose no longer admits it.
    """
    return (
        "The specification you produced is valid, but it does not simulate what "
        "the student asked for.\n\n"
        f"{verdict.as_prompt_feedback()}\n\n"
        "Start the scene again from the physics of the request. Changing the "
        "title, the explanation or the declared law without changing the bodies "
        "and forces is not a fix."
    )


async def generate(
    request: str,
    *,
    context: str | None = None,
    conversation: str | None = None,
    previous_spec: dict[str, Any] | None = None,
    scenario: str | None = None,
    max_repairs: int | None = None,
    deployment: str | None = None,
    role: str | None = None,
    condition: str = "final",
) -> GenerationResult:
    """Generate a validated `SimulationSpec` for a student request.

    Returns a result whose `spec` is `None` if every attempt failed; the caller
    is expected to fall back to a text answer rather than render anything.
    """
    settings = get_settings()
    budget = settings.max_repair_attempts if max_repairs is None else max_repairs
    schema = strict_schema(SimulationSpec)
    trace = trace_log.GenerationTrace(
        request=request,
        strategy="json",
        model=deployment or llm.default_deployment(),
        scenario=scenario,
        role=role,
        condition=condition,
        conversation=(conversation or "").strip() or None,
        previous_simulation=_previous_spec_block(previous_spec) is not None,
    )
    started = time.perf_counter()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(condition)},
        {"role": "user", "content": _user_prompt(request, context, conversation, previous_spec)},
    ]

    spec: SimulationSpec | None = None
    report: ValidationReport | None = None

    for attempt_index in range(budget + 1):
        attempt = trace_log.Attempt(index=attempt_index, raw_response="")
        try:
            result = await llm.complete_structured(
                messages,
                schema=schema,
                schema_name="simulation_spec",
                deployment=deployment,
                purpose="generate" if attempt_index == 0 else "repair",
                timeout=settings.structured_timeout_s,
            )
        except Exception as exc:  # network, auth, rate limit, content filter
            attempt.error = f"{type(exc).__name__}: {exc}"
            trace.attempts.append(attempt)
            break

        attempt.raw_response = result.text
        attempt.latency_ms = result.latency_ms
        attempt.prompt_tokens = result.prompt_tokens
        attempt.completion_tokens = result.completion_tokens
        attempt.refusal = result.refusal

        if result.refusal or result.parsed is None:
            attempt.error = result.refusal or "response was not valid JSON"
            trace.attempts.append(attempt)
            # A refusal will not resolve itself on a retry with the same input.
            if result.refusal:
                break
            messages += [
                {"role": "assistant", "content": result.text},
                {"role": "user", "content": "That was not valid JSON. Return the "
                                            "specification as a single JSON object."},
            ]
            continue

        report = validate(result.parsed)
        attempt.issues = [i.as_dict() for i in report.issues]
        attempt.ok = report.ok
        trace.attempts.append(attempt)

        if report.ok:
            spec = report.spec
            break

        if attempt_index < budget:
            messages += [
                {"role": "assistant", "content": result.text},
                {"role": "user", "content": _repair_prompt(report, attempt_index + 1, budget)},
            ]

    # ── fidelity ──────────────────────────────────────────────────────
    #
    # After the loop, not inside it. The validators answer "does this hold
    # together"; this answers "is this the thing that was asked for", and it is
    # only worth a model call on a spec that already holds together. Repairing
    # a scene for being the wrong scenario while it is also physically broken
    # would confuse the two failures in the trace and in the feedback.
    verdict: fidelity_check.FidelityVerdict | None = None
    out_of_scope = False

    if spec is not None:
        verdict = await fidelity_check.judge(
            request, spec, conversation=conversation, deployment=deployment
        )

        if verdict.repairable and fidelity_attempts_left(trace, budget):
            # One rebuild, and only one. A model that has already produced the
            # wrong scenario twice is not converging on the right one, and the
            # honest answer is prose rather than a third scene.
            messages += [
                {"role": "assistant", "content": spec.model_dump_json()},
                {"role": "user", "content": _fidelity_repair_prompt(verdict)},
            ]
            text, retry = await _attempt(messages, schema, deployment, "rebuild", trace)
            # A rebuilt scene that does not validate is repaired like any other,
            # within what is left of the budget. Without this a reviewer's crate
            # was declined over one fixable error with a repair still unspent.
            while retry is not None and not retry.ok and len(trace.attempts) <= budget:
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": _repair_prompt(retry, len(trace.attempts), budget)},
                ]
                text, retry = await _attempt(messages, schema, deployment, "repair", trace)
            if retry is not None and retry.ok and retry.spec is not None:
                recheck = await fidelity_check.judge(
                    request, retry.spec, conversation=conversation, deployment=deployment,
                )
                # Keep the rebuilt scene only if it is actually better. A
                # repair that swaps one wrong scenario for another leaves the
                # student no better off, and the first spec at least validated
                # against its own law.
                if recheck.ok:
                    spec, report, verdict = retry.spec, retry, recheck
                else:
                    verdict = recheck

        if not verdict.ok:
            # Either the physics is not expressible, or repair did not reach
            # it. Both end the same way: no spec is shipped, and the caller
            # explains in words. Shipping the scene anyway is the failure this
            # whole path exists to prevent — it renders perfectly and teaches
            # the wrong thing.
            out_of_scope = True
            spec = None

    trace.total_latency_ms = int((time.perf_counter() - started) * 1000)
    trace.succeeded = spec is not None
    trace.final_spec = spec.model_dump() if spec else None
    trace.fidelity = verdict.as_dict() if verdict else None
    trace.out_of_scope = out_of_scope
    trace_log.write(trace)

    return GenerationResult(
        spec=spec,
        report=report,
        trace=trace,
        fidelity=verdict,
        out_of_scope=out_of_scope,
    )


async def _attempt(
    messages: list[dict[str, Any]],
    schema: dict[str, Any],
    deployment: str | None,
    purpose: str,
    trace: trace_log.GenerationTrace,
) -> tuple[str, ValidationReport | None]:
    """One structured call after the first loop, validated and recorded.

    Returns the raw text, for the conversation, and the report, or None when
    the call failed or returned nothing to validate."""
    settings = get_settings()
    attempt = trace_log.Attempt(index=len(trace.attempts), raw_response="")
    report: ValidationReport | None = None
    try:
        result = await llm.complete_structured(
            messages,
            schema=schema,
            schema_name="simulation_spec",
            deployment=deployment,
            purpose=purpose,
            timeout=settings.structured_timeout_s,
        )
        attempt.raw_response = result.text
        attempt.latency_ms = result.latency_ms
        attempt.prompt_tokens = result.prompt_tokens
        attempt.completion_tokens = result.completion_tokens
        attempt.refusal = result.refusal
        if result.parsed is not None and not result.refusal:
            report = validate(result.parsed)
            attempt.issues = [i.as_dict() for i in report.issues]
            attempt.ok = report.ok
        else:
            attempt.error = result.refusal or "response was not valid JSON"
    except Exception as exc:
        attempt.error = f"{type(exc).__name__}: {exc}"
    trace.attempts.append(attempt)
    return attempt.raw_response, report


def fidelity_attempts_left(trace: trace_log.GenerationTrace, budget: int) -> bool:
    """Whether the repair budget still has room for a fidelity rebuild.

    Shares the budget with validation repairs rather than adding to it: a spec
    that took two rounds to become buildable has already cost what a generation
    is worth, and a third call to fix what it *shows* is the point at which
    prose is cheaper and more honest than another scene."""
    return len(trace.attempts) <= budget
