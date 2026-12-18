"""The validation-and-repair loop.

"Generate JSON, validate it,
test whether the simulation is physically and technically plausible, and ask
the model to revise if needed." These tests pin down what "if needed" means and
what happens when revision does not help.
"""

from __future__ import annotations

import copy

import pytest

from simchat.agents.simgen import generate_js, generate_json
from simchat.schema.examples import load_example_json


def good_spec() -> dict:
    return copy.deepcopy(load_example_json("inclined_plane"))


def broken_spec(**overrides) -> dict:
    """A spec that fails tier B — negative mass."""
    spec = good_spec()
    spec["scene"]["bodies"][1]["mass_kg"] = -5.0
    spec.update(overrides)
    return spec


# ── the happy path ────────────────────────────────────────────────────


async def test_valid_first_attempt_uses_no_repairs(scripted) -> None:
    stub = scripted([good_spec()])
    result = await generate_json.generate("show me a box on a ramp")

    assert result.ok
    assert result.spec.title
    assert stub.call_count == 1
    assert result.trace.repair_count == 0
    assert result.trace.succeeded


# ── repair ────────────────────────────────────────────────────────────


async def test_invalid_spec_triggers_a_repair_that_converges(scripted) -> None:
    stub = scripted([broken_spec(), good_spec()])
    result = await generate_json.generate("show me a box on a ramp")

    assert result.ok, "the loop should have recovered on the second attempt"
    assert stub.call_count == 2
    assert result.trace.repair_count == 1
    assert result.trace.attempts[0].ok is False
    assert result.trace.attempts[1].ok is True


async def test_repair_prompt_states_the_actual_problem(scripted) -> None:
    """The repair message is the only signal the model gets. If it does not
    name the offending field, the retry is a coin flip."""
    stub = scripted([broken_spec(), good_spec()])
    await generate_json.generate("show me a box on a ramp")

    repair_turn = stub.calls[1][-1]
    assert repair_turn["role"] == "user"
    body = repair_turn["content"].lower()
    assert "mass" in body
    assert "mass_kg" in repair_turn["content"]
    assert "-5" in repair_turn["content"] or "must be > 0" in repair_turn["content"]


async def test_repair_budget_is_respected(scripted) -> None:
    stub = scripted([broken_spec(), broken_spec(), broken_spec(), good_spec()])
    result = await generate_json.generate("show me a box on a ramp", max_repairs=2)

    assert not result.ok, "must give up after the budget, not keep paying for calls"
    assert stub.call_count == 3  # 1 initial + 2 repairs
    assert result.trace.repair_count == 2
    assert result.trace.succeeded is False


async def test_failure_returns_no_spec_and_an_explanation(scripted) -> None:
    """A student must get text, never a half-built canvas."""
    scripted([broken_spec(), broken_spec(), broken_spec()])
    result = await generate_json.generate("show me a box on a ramp", max_repairs=2)

    assert result.spec is None
    assert result.failure_summary
    assert result.trace.final_spec is None


# ── malformed and refused responses ───────────────────────────────────


async def test_unparsable_response_is_retried(scripted) -> None:
    stub = scripted(["this is not json at all", good_spec()])
    result = await generate_json.generate("show me a box on a ramp")

    assert result.ok
    assert stub.call_count == 2


async def test_api_error_aborts_rather_than_burning_the_budget(scripted) -> None:
    stub = scripted([RuntimeError("rate limited"), good_spec()])
    result = await generate_json.generate("show me a box on a ramp")

    assert not result.ok
    assert stub.call_count == 1, "a transport failure is not a repairable spec"
    assert "rate limited" in result.trace.attempts[0].error


# ── traces: the RQ2 dataset ───────────────────────────────────────────


async def test_trace_records_every_attempt_with_its_issues(scripted) -> None:
    scripted([broken_spec(), good_spec()])
    result = await generate_json.generate("box on a ramp", scenario="inclined_plane")
    trace = result.trace

    assert trace.strategy == "json"
    assert trace.scenario == "inclined_plane"
    assert trace.request == "box on a ramp"
    assert len(trace.attempts) == 2
    assert trace.attempts[0].issues, "the failing attempt must record why"
    assert {i["code"] for i in trace.attempts[0].issues} >= {"mass_nonpositive"}
    assert trace.attempts[0].completion_tokens == 200
    assert trace.trace_id


async def test_traces_are_written_to_disk(scripted) -> None:
    from simchat.agents.simgen import trace as trace_log

    scripted([good_spec()])
    result = await generate_json.generate("box on a ramp")

    on_disk = trace_log.read_all()
    assert any(t["trace_id"] == result.trace.trace_id for t in on_disk)


# ── prompt construction ───────────────────────────────────────────────


def test_system_prompt_carries_the_few_shot_examples() -> None:
    prompt = generate_json.system_prompt()
    for name in generate_json.FEWSHOT:
        assert name.split("_")[0] in prompt.lower()
    assert "bodies.<body-id>.mass_kg" in prompt
    assert "mu_k" in prompt


def test_final_prompt_is_the_initial_one_plus_its_rules() -> None:
    """The prompt the system uses is the one the first RQ2 run used, plus one
    rule per strategy appended after that run; for the structured prompt, one
    paragraph on friction controls added after the author's review; and, after
    the main run, for the expert evaluation, the section on readouts held at a
    moment, a sentence on raised launches, full-size controls for a box's
    dimensions, speed and angle controls for a launch, and the moon's distance
    stated as the validator applies it, several laws per scene, conservation
    laws, and building what was asked. The initial version is kept only to reproduce the first run."""
    import re

    initial = generate_json.system_prompt("initial")
    final = generate_json.system_prompt()
    rule = "Every quantity the law depends on is a control"
    assert rule not in initial and rule in final

    friction = "A control on a friction coefficient sets the pair, too"
    assert friction not in initial and friction in final
    without_friction = re.sub(
        r"\n\n   A control on a friction coefficient.*?on the other surface\.", "", final,
        flags=re.DOTALL,
    )
    readouts = "## Readouts — live values and values at a moment"
    raised = "A launch above the ground is"
    assert readouts not in initial and readouts in final
    assert raised not in initial and raised in final
    without_later = re.sub(
        r"## Readouts — live values and values at a moment\n.*?(?=## `expected_physics`)", "",
        without_friction, flags=re.DOTALL,
    )
    without_later = re.sub(
        r" A launch above the ground is.*?pass its launch height again\.", "", without_later,
        flags=re.DOTALL,
    )
    full_size = "**A control on a box's dimension shows its full size.**"
    assert full_size not in initial and full_size in final
    launch = "**A control on a launch shows its speed or angle.**"
    assert launch not in initial and launch in final
    without_later = without_later.replace("- `bodies.<body-id>.shape.size.y`\n", "")
    without_later = without_later.replace("- `bodies.<body-id>.linear_velocity.angle_deg`\n", "")
    without_later = re.sub(
        r"\n\*\*A control on a launch shows its speed or angle\.\*\*.*?`linear_velocity\.y`\.\n",
        "", without_later, flags=re.DOTALL,
    )
    without_later = re.sub(
        r"\*\*A control on a box's dimension shows its full size\.\*\*.*?bound as\nthey are\.\n\n",
        "", without_later, flags=re.DOTALL,
    )
    without_later = without_later.replace(
        "arm's length on a slider — `bodies.<arm-id>.shape.size.y`, its full length —\n"
        "or the student can only watch the null result.",
        "arm's length on a slider — `bodies.<arm-id>.shape.half_extents.y` — or the\n"
        "student can only watch the null result.",
    )
    moon = "**The moon must stay within a third of the planet's Hill radius**"
    assert moon not in initial and moon in final
    original_moon = (
        "- **The moon must sit inside the planet's Hill radius**,\n"
        "  $a\\,(\\mu_{\\text{planet}}/3\\mu_{\\text{star}})^{1/3}$, where $a$ is the planet's\n"
        "  own orbital radius. Outside it the star wins and the moon is stripped away\n"
        "  within an orbit or two."
    )
    without_later = re.sub(
        r"- \*\*The moon must stay within a third of the planet's Hill radius\*\*,.*?validator rejects a moon past it\.",
        lambda _: original_moon, without_later, flags=re.DOTALL,
    )
    sees = "## What the student sees without asking"
    assert sees not in initial and sees in final
    without_later = re.sub(
        r"## What the student sees without asking\n.*?(?=## The explanation)",
        "", without_later, flags=re.DOTALL,
    )
    end_row = "| `end` | the run ends, at `stop_after_s` or earlier at rest | the `speed` when a 3 s run ends |\n"
    assert end_row in final
    without_later = without_later.replace(end_row, "")
    pushes = "## Pushes and pulls — applied forces"
    assert pushes not in initial and pushes in final
    without_later = re.sub(
        r"## Pushes and pulls — applied forces\n.*?(?=## Motion without forces)",
        "", without_later, flags=re.DOTALL,
    )
    without_later = without_later.replace(
        "`orbital_speed`, `submerged_fraction`, `depth`, `acceleration` (its size) and\n"
        "`acceleration_x`, and also `time`",
        "`orbital_speed`, `submerged_fraction`, `depth`, and also `time`",
    )
    for line in (
        "| `applied_force` | `fx`, `mass`, and `mu_k`, `mu_s` of the pushed body |\n",
        "- `bodies.<body-id>.applied_force.x`, `.magnitude`, `.angle_deg`\n",
        "- `applied_force`: the force, the mass and the kinetic friction `mu_k`.\n",
    ):
        assert line in final
        without_later = without_later.replace(line, "")
    kinematics = "## Motion without forces — kinematics"
    assert kinematics not in initial and kinematics in final
    without_later = re.sub(
        r"## Motion without forces — kinematics\n.*?(?=## When the request is not rigid-body mechanics)",
        "", without_later, flags=re.DOTALL,
    )
    without_later = without_later.replace(
        "swinging on hinges, oscillating on springs, orbiting under a central force,\n"
        "floating in still fluid, pushed or pulled by a constant force, and following a\n"
        "motion given in advance. That is all of it.",
        "swinging on hinges, oscillating on springs, orbiting under a central force, and\n"
        "floating in still fluid. That is all of it.",
    )
    without_later = without_later.replace(
        "| `path_motion` | none: the one walking body in `bodies` |\n"
        "| `uniform_acceleration` | none: the one accelerating body in `bodies` |\n", "")
    fixed = "**A value the scene must keep gets no control.**"
    assert fixed not in initial and fixed in final
    without_later = re.sub(
        r"\n\*\*A value the scene must keep gets no control\.\*\*.*?`bodies\.arm\.attachments\.bob\.mass_kg`\.\n",
        "", without_later, flags=re.DOTALL,
    )
    for added in ("**Declare every law the scene shows.**", "## Build what was asked"):
        assert added not in initial and added in final
    without_later = without_later.replace(
        "| `energy_conservation` | none: list the bodies in `bodies` |\n"
        "| `momentum_total` | none: list the bodies in `bodies` |\n", "")
    without_later = re.sub(
        r"\n\*\*Declare every law the scene shows\.\*\*.*?instead\.\n", "",
        without_later, flags=re.DOTALL,
    )
    without_later = re.sub(
        r"## Build what was asked\n.*?(?=## Readouts|## `expected_physics`)", "", without_later,
        flags=re.DOTALL,
    )
    assert without_later.startswith(initial.split("\n## Worked examples\n")[0])

    assert "resetForces" not in generate_js.system_prompt("initial")
    assert "resetForces" in generate_js.system_prompt()


def test_unknown_prompt_version_is_rejected() -> None:
    with pytest.raises(ValueError):
        generate_json.system_prompt("tuned")


async def test_the_system_uses_the_final_prompt(scripted) -> None:
    stub = scripted([good_spec()])
    result = await generate_json.generate("box on a ramp")

    assert result.trace.condition == "final"
    assert "Every quantity the law depends on" in stub.calls[0][0]["content"]


async def test_the_initial_prompt_is_recorded_when_reproducing_the_first_run(scripted) -> None:
    stub = scripted([good_spec()])
    result = await generate_json.generate("box on a ramp", condition="initial")

    assert result.trace.condition == "initial"
    assert "Every quantity the law depends on" not in stub.calls[0][0]["content"]


async def test_rag_context_reaches_the_prompt(scripted) -> None:
    stub = scripted([good_spec()])
    await generate_json.generate("box on a ramp", context="Lecture 4: Coulomb friction")

    user_turn = stub.calls[0][-1]["content"]
    assert "Lecture 4: Coulomb friction" in user_turn


# ── JS baseline ───────────────────────────────────────────────────────


async def test_js_strategy_extracts_a_document(scripted) -> None:
    scripted(["<!DOCTYPE html><html><body><script>1</script></body></html>"])
    result = await generate_js.generate("show me a ramp")

    assert result.ok
    assert result.spec is None, "the JS path produces no spec"
    assert result.trace.strategy == "js"


async def test_js_strategy_unwraps_code_fences() -> None:
    """Models fence their output despite instructions; counting that as a
    failure would measure formatting compliance, not code generation."""
    fenced = "```html\n<!DOCTYPE html><html><body>hi</body></html>\n```"
    assert generate_js.extract_document(fenced) == "<!DOCTYPE html><html><body>hi</body></html>"


async def test_js_strategy_reports_a_missing_document(scripted) -> None:
    scripted(["I would be happy to help you build that simulation!"])
    result = await generate_js.generate("show me a ramp")

    assert not result.ok
    assert "no_html_document" in {i.code for i in result.report.issues}


async def test_js_strategy_does_not_repair(scripted) -> None:
    """Whether generated code runs first time is the RQ2 metric; repairing it
    would erase the difference being measured against the JSON path."""
    stub = scripted(["not a document", "<html><body>too late</body></html>"])
    result = await generate_js.generate("show me a ramp")

    assert not result.ok
    assert stub.call_count == 1
