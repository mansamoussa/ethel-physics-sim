"""Direct JavaScript generation — the RQ2 comparison baseline.

Not a learner-facing path. Enabled only via `SIMGEN_STRATEGY=js`, and existing
only so the thesis can quantify what the structured-JSON approach buys: the
preliminary study §3.2 predicts higher expressiveness at the cost of
hallucinated API calls and runtime crashes, and this is what measures that.

There is no repair loop here, by design. Whether generated code runs is the
metric; iterating until it does would erase the difference being measured. The
one validation applied is structural (is there a document at all), matching
what a browser would reject outright.

Security: the output is executed in an iframe with `sandbox="allow-scripts"`
and no `allow-same-origin`, so it cannot reach the parent document, its
storage, or the session. See `frontend/src/sim/JsSandbox.tsx`.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from simchat.agents import llm
from simchat.settings import get_settings
from simchat.agents.simgen import prompt_text
from simchat.agents.simgen import trace as trace_log
from simchat.schema.validators import SpecIssue, ValidationReport

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass
class JsGenerationResult:
    """Mirrors `GenerationResult` so the flow can treat both strategies alike.

    `spec` is always `None` — there is no spec on this path — and `html` carries
    the payload instead.
    """

    html: str | None
    report: ValidationReport | None
    trace: trace_log.GenerationTrace
    spec: None = None

    @property
    def ok(self) -> bool:
        return self.html is not None

    @property
    def failure_summary(self) -> str:
        if self.report is None:
            return "The simulation generator did not return a usable response."
        return self.report.as_prompt_feedback()


@lru_cache(maxsize=len(prompt_text.CONDITIONS))
def system_prompt(condition: str = "final") -> str:
    return prompt_text.prompt_file("js", condition).read_text(encoding="utf-8")


_FENCE = re.compile(r"^\s*```(?:html|javascript|js)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


def extract_document(text: str) -> str | None:
    """Pull the HTML document out of a model response.

    Models wrap output in fences despite instructions not to, often enough that
    counting it as a failure would measure formatting compliance rather than
    the code generation the RQ is about.
    """
    candidate = text.strip()
    fenced = _FENCE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    lowered = candidate.lower()
    if "<!doctype html" in lowered or "<html" in lowered:
        return candidate
    if "<script" in lowered and "<body" in lowered:
        return candidate
    return None


#: A previous document larger than this is not sent back as context. Generated
#: documents run to roughly 30,000 characters; the cap guards the prompt against
#: an oversized payload from the client.
PREVIOUS_HTML_MAX_CHARS = 150_000


def _previous_html_block(previous_html: str | None) -> str | None:
    """The document on screen, so a follow-up edits it instead of starting over.

    The same rule as the structured strategy's (`generate_json`): the generator
    decides whether the request refines this simulation or asks for another.
    """
    if not previous_html or not previous_html.strip():
        return None
    if len(previous_html) > PREVIOUS_HTML_MAX_CHARS:
        return None
    return (
        "Simulation currently on screen — the document produced for an earlier "
        "request in this conversation. If the student's request changes this "
        "simulation (a different value, an added or removed object, control or "
        "readout), return the full document with only those changes and keep "
        "everything else as it is. If the request asks for a different "
        "simulation, ignore it and write a new one.\n"
        f"```html\n{previous_html.strip()}\n```"
    )


async def generate(
    request: str,
    *,
    context: str | None = None,
    conversation: str | None = None,
    previous_html: str | None = None,
    scenario: str | None = None,
    deployment: str | None = None,
    role: str | None = None,
    condition: str = "final",
) -> JsGenerationResult:
    trace = trace_log.GenerationTrace(
        request=request,
        strategy="js",
        model=deployment or llm.default_deployment(),
        scenario=scenario,
        role=role,
        condition=condition,
        conversation=(conversation or "").strip() or None,
        previous_simulation=_previous_html_block(previous_html) is not None,
    )
    started = time.perf_counter()

    user = f"Student request:\n{request.strip()}"
    previous = _previous_html_block(previous_html)
    if previous:
        user = f"{previous}\n\n{user}"
    if conversation and conversation.strip():
        user = (
            "Conversation so far — the request continues it, so keep the "
            f"simulation on the same subject:\n{conversation.strip()}\n\n{user}"
        )
    if context and context.strip():
        user += f"\n\nRelevant course material:\n{context.strip()}"

    attempt = trace_log.Attempt(index=0, raw_response="")
    html: str | None = None
    report: ValidationReport | None = None

    try:
        result = await llm.complete(
            [
                {"role": "system", "content": system_prompt(condition)},
                {"role": "user", "content": user},
            ],
            deployment=deployment,
            purpose="generate",
            timeout=get_settings().javascript_timeout_s,
        )
        attempt.raw_response = result.text
        attempt.latency_ms = result.latency_ms
        attempt.prompt_tokens = result.prompt_tokens
        attempt.completion_tokens = result.completion_tokens
        attempt.refusal = result.refusal

        html = extract_document(result.text)
        if html is None:
            issue = SpecIssue(
                tier="A",
                code="no_html_document",
                path="<response>",
                message="the response contains no HTML document.",
                hint="Return a complete self-contained HTML document.",
            )
            report = ValidationReport(issues=[issue])
            attempt.issues = [issue.as_dict()]
        else:
            report = ValidationReport(issues=[])
            attempt.ok = True
    except Exception as exc:
        attempt.error = f"{type(exc).__name__}: {exc}"

    trace.attempts.append(attempt)
    trace.total_latency_ms = int((time.perf_counter() - started) * 1000)
    trace.succeeded = html is not None
    # Traces stay uniform across strategies so both can be analysed together;
    # the JS payload goes in `final_spec` under an explicit `html` key rather
    # than pretending to be a spec.
    trace.final_spec = {"html": html} if html else None
    trace_log.write(trace)

    return JsGenerationResult(html=html, report=report, trace=trace)
