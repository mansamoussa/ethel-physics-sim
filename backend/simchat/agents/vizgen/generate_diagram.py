"""2D diagram generation with a validation-and-repair loop.

The `visualization` intent's handler, built like `agents.simgen.generate_json`:

    generate → validate → (repair)* → judge → (rebuild once) → render

The model fills in a `DiagramSpec`; nothing it writes is executed. Every
number on the diagram is computed by `simchat.physics.vectors`, and the values
the model claims for its declared relation are checked against the same
formulas before a student sees them.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from simchat.agents import llm
from simchat.agents.simgen import trace as trace_log
from simchat.agents.simgen.fidelity import FidelityVerdict
from simchat.agents.vizgen import fidelity
from simchat.schema.diagram import DiagramSpec
from simchat.schema.diagram_validators import validate_diagram
from simchat.schema.spec import strict_schema
from simchat.schema.validators import ValidationReport
from simchat.settings import get_settings

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

#: Worked examples appended to the system prompt: a route and its resultant,
#: a force resolved into components, and a graph of motion against time. One
#: of each kind of diagram, so the conventions are fixed for all three.
FEWSHOT = ("hiker", "slope_components", "braking_graph")

PREVIOUS_DIAGRAM_MAX_CHARS = 40_000

PREVIOUS_DIAGRAM_INSTRUCTION = (
    "Diagram currently on screen, produced for an earlier request in this "
    "conversation. If the student's request changes it, return it with only "
    "those changes; if the request asks for a different diagram, ignore it."
)


@lru_cache(maxsize=1)
def system_prompt() -> str:
    blocks = [(PROMPTS_DIR / "system_diagram.md").read_text(encoding="utf-8"), "\n## Worked examples\n"]
    for name in FEWSHOT:
        example = json.loads((PROMPTS_DIR / "examples" / f"{name}.json").read_text(encoding="utf-8"))
        blocks.append(
            f"\n### {name.replace('_', ' ').title()}\n\n```json\n"
            + json.dumps(example, indent=2, ensure_ascii=False)
            + "\n```\n"
        )
    return "".join(blocks)


@dataclass
class DiagramResult:
    diagram: DiagramSpec | None
    report: ValidationReport | None
    trace: trace_log.GenerationTrace
    fidelity: FidelityVerdict | None = None
    out_of_scope: bool = False
    """The request needs something a diagram cannot show. The caller answers
    in prose, as it does for a simulation the schema cannot express."""

    @property
    def ok(self) -> bool:
        return self.diagram is not None

    @property
    def requested_physics(self) -> str:
        return self.fidelity.requested_physics if self.fidelity else ""

    @property
    def failure_summary(self) -> str:
        if self.out_of_scope and self.fidelity:
            return f"A diagram cannot show this ({self.requested_physics}). {self.fidelity.reason}"
        if self.report is None:
            return "The diagram generator did not return a usable response."
        return self.report.as_prompt_feedback()


def _user_prompt(request: str, context: str | None, conversation: str | None,
                 previous: dict[str, Any] | None) -> str:
    parts = []
    if conversation and conversation.strip():
        parts.append("Conversation so far, which the request continues:\n" + conversation.strip())
    if previous:
        text = json.dumps(previous, separators=(",", ":"), ensure_ascii=False)
        if len(text) <= PREVIOUS_DIAGRAM_MAX_CHARS:
            parts.append(f"{PREVIOUS_DIAGRAM_INSTRUCTION}\n```json\n{text}\n```")
    parts.append(f"Student request:\n{request.strip()}")
    if context and context.strip():
        parts.append("Relevant course material; prefer its notation:\n" + context.strip())
    return "\n\n".join(parts)


def _repair_prompt(report: ValidationReport, attempt: int, total: int) -> str:
    return (
        f"The diagram you produced failed validation (attempt {attempt} of {total}). "
        "Fix every problem listed and return the corrected diagram in full.\n\n"
        f"{report.as_prompt_feedback()}\n\n"
        "Change only what is needed, and keep the explanation's numbers equal to "
        "the values you claim."
    )


async def generate(
    request: str,
    *,
    context: str | None = None,
    conversation: str | None = None,
    previous_diagram: dict[str, Any] | None = None,
    scenario: str | None = None,
    max_repairs: int | None = None,
    deployment: str | None = None,
    role: str | None = None,
) -> DiagramResult:
    settings = get_settings()
    budget = settings.max_repair_attempts if max_repairs is None else max_repairs
    schema = strict_schema(DiagramSpec)
    trace = trace_log.GenerationTrace(
        request=request,
        strategy="diagram",
        model=deployment or llm.default_deployment(),
        scenario=scenario,
        role=role,
        conversation=(conversation or "").strip() or None,
        previous_simulation=bool(previous_diagram),
    )
    started = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": _user_prompt(request, context, conversation, previous_diagram)},
    ]

    diagram: DiagramSpec | None = None
    report: ValidationReport | None = None

    async def attempt_once(purpose: str, index: int) -> tuple[ValidationReport | None, str]:
        attempt = trace_log.Attempt(index=index, raw_response="")
        try:
            result = await llm.complete_structured(
                messages, schema=schema, schema_name="diagram_spec", deployment=deployment,
                purpose=purpose, timeout=settings.structured_timeout_s,
            )
        except Exception as exc:  # network, auth, rate limit, content filter
            attempt.error = f"{type(exc).__name__}: {exc}"
            trace.attempts.append(attempt)
            return None, "error"
        attempt.raw_response = result.text
        attempt.latency_ms = result.latency_ms
        attempt.prompt_tokens = result.prompt_tokens
        attempt.completion_tokens = result.completion_tokens
        attempt.refusal = result.refusal
        if result.refusal or result.parsed is None:
            attempt.error = result.refusal or "response was not valid JSON"
            trace.attempts.append(attempt)
            return None, "refusal" if result.refusal else "unparsed"
        checked = validate_diagram(result.parsed)
        attempt.issues = [i.as_dict() for i in checked.issues]
        attempt.ok = checked.ok
        trace.attempts.append(attempt)
        messages.append({"role": "assistant", "content": result.text})
        return checked, "ok"

    for index in range(budget + 1):
        checked, status = await attempt_once("generate" if index == 0 else "repair", index)
        if status in ("error", "refusal"):
            break
        if status == "unparsed":
            messages.append({"role": "user", "content": "That was not valid JSON. Return the diagram as one JSON object."})
            continue
        report = checked
        if report.ok:
            diagram = report.spec  # type: ignore[assignment]
            break
        if index < budget:
            messages.append({"role": "user", "content": _repair_prompt(report, index + 1, budget)})

    verdict: FidelityVerdict | None = None
    out_of_scope = False
    if diagram is not None:
        verdict = await fidelity.judge(request, diagram, conversation=conversation, deployment=deployment)
        if verdict.repairable and len(trace.attempts) <= budget:
            # One rebuild, as for a simulation: a model that drew the wrong
            # thing twice is not converging on the right one.
            messages.append({"role": "user", "content": verdict.as_prompt_feedback().replace(
                "specification demonstrates different physics", "diagram shows something else"
            ).replace("change the bodies, the forces and the declared law", "change what is drawn and the declared relation")})
            checked, status = await attempt_once("rebuild", len(trace.attempts))
            # A rebuild that does not validate is repaired within what is left
            # of the budget, as for a simulation.
            while status == "ok" and checked is not None and not checked.ok and len(trace.attempts) <= budget:
                messages.append({"role": "user", "content": _repair_prompt(checked, len(trace.attempts), budget)})
                checked, status = await attempt_once("repair", len(trace.attempts))
            if status == "ok" and checked is not None and checked.ok:
                recheck = await fidelity.judge(request, checked.spec, conversation=conversation, deployment=deployment)  # type: ignore[arg-type]
                if recheck.ok:
                    diagram, report, verdict = checked.spec, checked, recheck  # type: ignore[assignment]
                else:
                    verdict = recheck
        if not verdict.ok:
            out_of_scope = True
            diagram = None

    trace.total_latency_ms = int((time.perf_counter() - started) * 1000)
    trace.succeeded = diagram is not None
    trace.final_spec = diagram.model_dump() if diagram else None
    trace.fidelity = verdict.as_dict() if verdict else None
    trace.out_of_scope = out_of_scope
    trace_log.write(trace)
    return DiagramResult(diagram=diagram, report=report, trace=trace, fidelity=verdict, out_of_scope=out_of_scope)
