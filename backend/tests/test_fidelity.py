"""The fidelity check: is the simulation about what was asked?

Tiers A, B and C are all closed-loop. They ask whether a spec parses, whether
it is buildable, and whether it agrees with the law it declares *about itself*
— and a spec can pass all three while simulating something else entirely. The
orbit-as-pendulum trace is the worked example: valid, rendered, and in perfect
agreement with the pendulum law it had chosen for itself.

The two outcomes need opposite handling, and most of what is pinned here is
that they stay apart. `wrong_scenario` is worth one more attempt.
`not_expressible` is not, and retrying it is precisely what manufactures the
substituted-physics failure: told to try again at something impossible, a model
reaches for the nearest expressible shape and relabels it.
"""

from __future__ import annotations

import copy

from simchat.agents.simgen import fidelity, generate_json
from simchat.flows import sim_intent_chat
from simchat.schema.examples import load_example, load_example_json


def good_spec() -> dict:
    return copy.deepcopy(load_example_json("inclined_plane"))


def verdict(kind: str, physics: str = "orbital mechanics") -> dict:
    return {
        "verdict": kind,
        "requested_physics": physics,
        "reason": "the scene demonstrates something else",
    }


# ── the three verdicts ────────────────────────────────────────────────


async def test_a_matching_spec_is_shipped(scripted, fidelity_on) -> None:
    stub = scripted([good_spec(), verdict("matches", "friction on a slope")])
    result = await generate_json.generate("show me a box on a ramp")

    assert result.ok
    assert not result.out_of_scope
    assert result.fidelity.verdict == "matches"
    assert stub.call_count == 2, "one generation, one judgement"
    assert result.trace.fidelity["verdict"] == "matches"


async def test_inexpressible_physics_is_never_shipped(scripted, fidelity_on) -> None:
    """The whole point. A spec that validates but answers the wrong question is
    withheld, and the student is told which physics is missing rather than
    handed a scene of a different one."""
    stub = scripted([good_spec(), verdict("not_expressible", "gas laws")])
    result = await generate_json.generate("show me Boyle's law in a piston")

    assert result.spec is None
    assert result.out_of_scope
    assert result.requested_physics == "gas laws"
    assert stub.call_count == 2, "an impossible request must not be repaired at"
    assert "gas laws" in result.failure_summary


async def test_inexpressible_physics_is_not_recorded_as_a_failure(
    scripted, fidelity_on
) -> None:
    """`succeeded` and `out_of_scope` mean different things: one says generation
    broke, the other says the schema was the wrong instrument. Collapsing them
    would hide the expressiveness ceiling inside the failure rate — which is
    the number RQ2 is about."""
    scripted([good_spec(), verdict("not_expressible", "thermodynamics")])
    result = await generate_json.generate("simulate Boyle's law")

    assert result.trace.out_of_scope is True
    assert result.trace.succeeded is False
    assert result.trace.attempts[0].ok is True, "the spec itself was valid"


async def test_a_wrong_scenario_gets_one_rebuild(scripted, fidelity_on) -> None:
    """Expressible but wrong is worth another attempt, and the rebuilt scene is
    kept only once the judge agrees with it."""
    other = good_spec()
    other["title"] = "Rebuilt as the requested scenario"

    stub = scripted([
        good_spec(),
        verdict("wrong_scenario", "projectile motion"),
        other,
        verdict("matches", "projectile motion"),
    ])
    result = await generate_json.generate("show me a ball thrown at 45 degrees")

    assert result.ok
    assert result.spec.title == "Rebuilt as the requested scenario"
    assert not result.out_of_scope
    assert stub.call_count == 4


async def test_a_rebuild_that_is_still_wrong_is_not_shipped(scripted, fidelity_on) -> None:
    """A second wrong scenario is not an improvement over the first, and
    shipping either teaches the wrong physics. Prose is the honest answer."""
    stub = scripted([
        good_spec(),
        verdict("wrong_scenario", "projectile motion"),
        good_spec(),
        verdict("wrong_scenario", "projectile motion"),
    ])
    result = await generate_json.generate("show me a ball thrown at 45 degrees")

    assert result.spec is None
    assert result.out_of_scope
    assert stub.call_count == 4, "one rebuild, not an unbounded hunt"


async def test_the_rebuild_prompt_forbids_relabelling(scripted, fidelity_on) -> None:
    """Told only that the scene is wrong, a model keeps the geometry and
    rewrites the title around it — the scene still shows a pendulum and the
    prose no longer admits it."""
    stub = scripted([
        good_spec(),
        verdict("wrong_scenario", "orbital mechanics"),
        good_spec(),
        verdict("matches"),
    ])
    await generate_json.generate("simulate the Earth orbiting the Sun")

    rebuild = stub.calls[-2][-1]["content"]
    assert "orbital mechanics" in rebuild
    assert "not a fix" in rebuild


# ── failing open ──────────────────────────────────────────────────────


async def test_a_judge_outage_does_not_withhold_a_valid_spec(
    scripted, fidelity_on
) -> None:
    """The check is a guard, not a gate. A second model call that times out must
    not cost the student a simulation that passed every other tier."""
    scripted([good_spec(), RuntimeError("judge deployment unreachable")])
    result = await generate_json.generate("show me a box on a ramp")

    assert result.ok
    assert not result.out_of_scope
    assert result.fidelity.checked is False


async def test_the_check_can_be_switched_off(scripted) -> None:
    """`fidelity_on` is absent here, so the setting is off: one call, no
    judgement, and the spec ships."""
    stub = scripted([good_spec()])
    result = await generate_json.generate("show me a box on a ramp")

    assert result.ok
    assert stub.call_count == 1
    assert result.trace.fidelity["checked"] is False


# ── what the judge is shown ───────────────────────────────────────────


def test_the_description_names_the_physics_not_the_coordinates() -> None:
    """Deliberately not the raw JSON: coordinates and colours are most of a spec
    by volume and none of it by meaning, and burying four relevant lines in
    three hundred irrelevant ones is how a judge starts agreeing with whatever
    the title says."""
    described = fidelity.describe(load_example("orbit"))

    assert "orbital motion: the period of a body orbiting an attracting body" in described
    assert "inverse-square attraction to star" in described
    assert "Gravity: zero" in described
    assert "#ffb000" not in described, "colours are noise to this judgement"


def test_the_capability_list_names_what_cannot_be_built() -> None:
    """The judge's `not_expressible` verdict is only as good as this list.

    It has to move when the schema does. `buoyancy` was on the missing side
    until `fluid_regions` landed, and a stale list would go on refusing a
    request the renderer can now answer — the mirror of the failure the judge
    exists to prevent."""
    for missing in ("thermodynamics", "charges", "waves", "flowing fluid"):
        assert missing in fidelity.CAPABILITIES, missing
    for present in ("buoyancy", "inverse-square", "spring joints"):
        assert present in fidelity.CAPABILITIES, present


# ── the answer the student gets ───────────────────────────────────────


async def test_an_out_of_scope_answer_names_the_missing_physics(scripted) -> None:
    """Not "I could not build that" — which invites a retry that cannot ever
    work — but which physics is absent and why.

    The instruction carries that; the *answer* is whatever the model wrote, with
    nothing prepended. See `test_no_english_is_glued_onto_a_french_answer`."""
    stub = scripted(["Le cycle diesel comprime l'air jusqu'à l'auto-inflammation..."])

    state = await sim_intent_chat.build_sim_answer({
        "messages": [{"role": "user", "content": "simule un moteur diesel"}],
        "simulation_spec": None,
        "simulation_html": None,
        "out_of_scope": True,
        "requested_physics": "thermodynamic cycle of a diesel engine",
        "intent_topic": "thermodynamics",
        "intent_language": "fr",
    })

    instruction = stub.calls[-1][-1]["content"]
    assert "thermodynamic cycle of a diesel engine" in instruction
    assert "cannot show" in instruction
    assert "student's own language" in instruction
    assert state["answer_kind"] == "text"


async def test_a_generation_failure_reads_differently_from_a_refusal(scripted) -> None:
    """The other path through the same node. A broken generation is worth
    retrying and should say so; an impossible one is not."""
    stub = scripted(["Friction opposes relative motion..."])

    await sim_intent_chat.build_sim_answer({
        "messages": [{"role": "user", "content": "show me friction"}],
        "simulation_spec": None,
        "simulation_html": None,
        "out_of_scope": False,
        "requested_physics": "",
        "intent_topic": "friction",
    })

    instruction = stub.calls[-1][-1]["content"]
    assert "could not be built" in instruction
    assert "cannot show" not in instruction, "this is a failure, not a refusal"


# ── one language, all the way through ─────────────────────────────────


async def test_no_english_is_glued_onto_a_french_answer(scripted) -> None:
    """The bug this section exists for.

    The refusal used to be a hard-coded English sentence pasted in front of a
    generated explanation. The explanation follows the student's language and
    the preamble could not, so a French question came back opening in English
    and continuing in French. The model now writes the whole reply, so there is
    nothing to disagree with."""
    french = "Je ne peux pas simuler un moteur diesel : il faudrait la thermodynamique."
    scripted([french])

    state = await sim_intent_chat.build_sim_answer({
        "messages": [{"role": "user", "content": "peux tu simuler un moteur diesel ?"}],
        "simulation_spec": None,
        "simulation_html": None,
        "out_of_scope": True,
        "requested_physics": "thermodynamic cycle of a diesel engine",
        "intent_topic": "thermodynamics",
        "intent_language": "fr",
    })

    assert state["assistant_answer"] == french, (
        "the answer must be exactly what the model wrote, with no preamble"
    )
    # And specifically none of the English the preamble used to contribute.
    for english in ("I can't simulate", "I could not build", "rigid-body", "instead."):
        assert english not in state["assistant_answer"]


async def test_the_chat_prompt_states_the_language_rule() -> None:
    """The model is the only thing that can get this right, so it has to be
    told. Nothing else in the pipeline knows what language the reply is in."""
    assert "language the student used" in sim_intent_chat.CHAT_SYSTEM


async def test_an_outage_answers_in_the_students_language(scripted) -> None:
    """The one path with no model to write the reply, so the text is canned —
    and canned text can only be translated in advance."""
    scripted([RuntimeError("deployment unreachable")])

    state = await sim_intent_chat.build_sim_answer({
        "messages": [{"role": "user", "content": "peux tu simuler un moteur diesel ?"}],
        "simulation_spec": None,
        "simulation_html": None,
        "out_of_scope": True,
        "requested_physics": "thermodynamic cycle of a diesel engine",
        "intent_language": "fr-CH",
    })

    answer = state["assistant_answer"]
    assert "Je ne peux pas simuler" in answer
    # No English noun phrase smuggled in by interpolation — the reason the
    # canned messages name no physics at all.
    assert "thermodynamic" not in answer
    assert "rigid-body" not in answer


async def test_an_unknown_language_falls_back_to_english(scripted) -> None:
    """A wrong-language reply is worse than an English one."""
    scripted([RuntimeError("deployment unreachable")])

    state = await sim_intent_chat.build_sim_answer({
        "messages": [{"role": "user", "content": "simular um motor diesel"}],
        "simulation_spec": None,
        "simulation_html": None,
        "out_of_scope": True,
        "intent_language": "pt",
    })

    assert "I can't simulate that" in state["assistant_answer"]


async def test_the_js_note_follows_the_language_too() -> None:
    """The `js` baseline has no generated prose to carry the note, so it is
    canned as well — and was English for every student."""
    state = await sim_intent_chat.build_sim_answer({
        "messages": [{"role": "user", "content": "simule une chute libre"}],
        "simulation_spec": None,
        "simulation_html": "<html></html>",
        "intent_language": "fr",
    })

    assert state["answer_kind"] == "simulation"
    assert "document autonome" in state["assistant_answer"]


async def test_the_judge_reports_its_metadata_in_english() -> None:
    """`requested_physics` and `reason` land in the trace log and the eval
    harness, where a field that changes language with the question cannot be
    counted across runs. The student never sees either."""
    assert "in English" in fidelity._SYSTEM
    assert "trace" in fidelity._SYSTEM


async def test_a_rebuild_that_does_not_validate_is_repaired(scripted, fidelity_on) -> None:
    """A reviewer's crate: the rebuilt scene failed validation on one fixable
    error and the request was declined with a repair still unspent. The
    rebuild shares the budget, so what is left of it repairs the rebuild."""
    broken = good_spec()
    broken["scene"]["bodies"][1]["mass_kg"] = -5.0
    fixed = good_spec()
    fixed["title"] = "Rebuilt and repaired"
    stub = scripted([
        good_spec(),
        verdict("wrong_scenario", "projectile motion"),
        broken,
        fixed,
        verdict("matches", "projectile motion"),
    ])
    result = await generate_json.generate("show me a ball thrown at 45 degrees")

    assert result.ok
    assert result.spec.title == "Rebuilt and repaired"
    assert [a.ok for a in result.trace.attempts] == [True, False, True]
    assert stub.call_count == 5


async def test_a_rebuild_is_repaired_only_within_the_budget(scripted, fidelity_on) -> None:
    broken = good_spec()
    broken["scene"]["bodies"][1]["mass_kg"] = -5.0
    stub = scripted([
        broken,
        good_spec(),
        verdict("wrong_scenario", "projectile motion"),
        broken,
    ])
    result = await generate_json.generate("show me a ball thrown at 45 degrees")

    assert result.spec is None and result.out_of_scope
    assert len(result.trace.attempts) == 3, "generate, repair, rebuild: the budget of two repairs is spent"
    assert stub.call_count == 4
