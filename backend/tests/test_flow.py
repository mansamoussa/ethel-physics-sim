"""Intent routing and the end-to-end flow.

The routing asymmetry from the preliminary study §3.1 is the thing under test:
a missed simulation request costs a text answer the student can retry, while a
false positive derails an ordinary question. The threshold is what encodes
that, so it gets tested rather than assumed.
"""

from __future__ import annotations

import copy

import pytest

from simchat.agents.intent import routing as intent_agent
from simchat.agents.intent.models import DEFAULT_INTENT_OPTIONS, IntentResult
from simchat.flows import sim_intent_chat
from simchat.schema.examples import load_example_json


def intent_payload(name: str, confidence: float, topic: str | None = None) -> dict:
    return {
        "intent": name,
        "confidence": confidence,
        "topic": topic,
        "language": "en",
        "reason": "test",
    }


# ── threshold behaviour ───────────────────────────────────────────────


def test_confident_simulation_intent_matches() -> None:
    result = IntentResult(intent="simulation", confidence=0.93)
    assert intent_agent.matches(result)


def test_simulation_below_threshold_falls_back_to_chat() -> None:
    """Below 0.70 the message is treated as an ordinary question — the cheap
    failure, not the expensive one."""
    result = IntentResult(intent="simulation", confidence=0.55)
    assert not intent_agent.matches(result)


def test_threshold_boundary_is_inclusive() -> None:
    assert intent_agent.matches(IntentResult(intent="simulation", confidence=0.70))
    assert not intent_agent.matches(IntentResult(intent="simulation", confidence=0.6999))


def test_threshold_comes_from_the_intent_options() -> None:
    """As in Ethel, where a course's environment pod may override the threshold."""
    result = IntentResult(intent="simulation", confidence=0.55)
    lenient = {**DEFAULT_INTENT_OPTIONS, "confidence_threshold": 0.50}
    strict = {**DEFAULT_INTENT_OPTIONS, "confidence_threshold": 0.90}
    assert intent_agent.matches(result, intent_options=lenient)
    assert not intent_agent.matches(result, intent_options=strict)


def test_explicit_threshold_overrides_the_options() -> None:
    result = IntentResult(intent="simulation", confidence=0.80)
    assert not intent_agent.matches(result, threshold=0.90)


def test_chat_intent_never_matches_a_specialised_branch() -> None:
    """`chat` is the default; it is where unmatched messages land, so it must
    not itself be treated as a match at any confidence."""
    assert not intent_agent.matches(IntentResult(intent="chat", confidence=1.0))


def test_unknown_intent_does_not_match() -> None:
    assert not intent_agent.matches(IntentResult(intent="make_coffee", confidence=1.0))


def test_default_options_declare_ethels_intents() -> None:
    options = DEFAULT_INTENT_OPTIONS["options"]
    assert set(options) == {"simulation", "exercise", "visualization", "chat"}
    assert DEFAULT_INTENT_OPTIONS["confidence_threshold"] == 0.70
    for name, option in options.items():
        assert option["description"], f"{name} has no description"
        assert option["examples"], f"{name} has no examples"


# ── routing ───────────────────────────────────────────────────────────


def test_router_sends_matched_simulation_to_generation() -> None:
    state = {"intent": "simulation", "intent_matched": True}
    assert sim_intent_chat.decide_intent_branch(state) == "simulation"


@pytest.mark.parametrize(
    "state",
    [
        {"intent": "simulation", "intent_matched": False},
        {"intent": "chat", "intent_matched": False},
        {"intent": "exercise", "intent_matched": True},  # no generator yet
        {"intent": "visualization", "intent_matched": False},
        {},
    ],
)
def test_router_sends_everything_else_to_chat(state: dict) -> None:
    assert sim_intent_chat.decide_intent_branch(state) == "chat"


def test_router_sends_a_matched_visualization_to_the_diagram_branch() -> None:
    """A stub in Ethel; here a reviewer's diagram request had gone to chat
    and come back as raw HTML, so it builds a diagram instead."""
    state = {"intent": "visualization", "intent_matched": True}
    assert sim_intent_chat.decide_intent_branch(state) == "visualization"


# ── end to end ────────────────────────────────────────────────────────


async def test_simulation_request_produces_a_spec(scripted) -> None:
    scripted([
        intent_payload("simulation", 0.95, topic="friction on an inclined plane"),
        load_example_json("inclined_plane"),
    ])

    state = await sim_intent_chat.run(
        [{"role": "user", "content": "show me what a box does on a steeper ramp"}]
    )

    assert state["answer_kind"] == "simulation"
    assert state["simulation_spec"] is not None
    assert state["simulation_spec"]["title"]
    assert state["assistant_answer"], "the explanation is the message body"
    assert state["trace_id"]


async def test_plain_question_produces_text_and_no_spec(scripted) -> None:
    """The false-positive guard: an ordinary question must not be interrupted
    by a simulation."""
    scripted([
        intent_payload("chat", 0.97, topic="Newton's laws"),
        "Newton's first law states that a body remains at rest or in uniform motion...",
    ])

    state = await sim_intent_chat.run(
        [{"role": "user", "content": "what is Newton's first law?"}]
    )

    assert state["answer_kind"] == "text"
    assert state["simulation_spec"] is None
    assert "Newton" in state["assistant_answer"]


async def test_low_confidence_simulation_is_answered_as_text(scripted) -> None:
    scripted([
        intent_payload("simulation", 0.42, topic="something"),
        "Here is an explanation instead.",
    ])

    state = await sim_intent_chat.run([{"role": "user", "content": "hmm, show?"}])

    assert state["answer_kind"] == "text"
    assert state["simulation_spec"] is None


async def test_generation_failure_degrades_to_a_text_answer(scripted) -> None:
    """After the repair budget is spent the student gets an honest explanation,
    never a broken canvas."""
    broken = copy.deepcopy(load_example_json("inclined_plane"))
    broken["scene"]["bodies"][1]["mass_kg"] = -5.0

    scripted([
        intent_payload("simulation", 0.95, topic="friction"),
        broken, broken, broken,          # initial + 2 repairs, all bad
        "Friction opposes relative motion between surfaces...",  # text fallback
    ])

    state = await sim_intent_chat.run([{"role": "user", "content": "show me friction"}])

    assert state["answer_kind"] == "text"
    assert state["simulation_spec"] is None
    # The answer is exactly what the model wrote. It used to have an English
    # sentence pasted in front of it, which is what made a French question come
    # back in two languages — see `test_fidelity.py`.
    assert state["assistant_answer"].startswith("Friction opposes")
    assert "Friction opposes" in state["assistant_answer"]


async def test_flow_records_intent_metadata(scripted) -> None:
    scripted([
        intent_payload("simulation", 0.88, topic="projectile motion"),
        load_example_json("projectile"),
    ])

    state = await sim_intent_chat.run([{"role": "user", "content": "show me a projectile"}])

    assert state["intent"] == "simulation"
    assert state["intent_confidence"] == 0.88
    assert state["intent_topic"] == "projectile motion"
    assert state["intent_matched"] is True


async def test_retrieved_context_reaches_the_generator(scripted) -> None:
    from simchat.rag import retriever as rag

    rag.set_retriever(rag.StaticRetriever([
        rag.Chunk(text="Coulomb friction: the block slides when tan(theta) exceeds mu_s.",
                  source="Lecture 4"),
    ]))
    try:
        stub = scripted([
            intent_payload("simulation", 0.95, topic="friction sliding block"),
            load_example_json("inclined_plane"),
        ])
        await sim_intent_chat.run([{"role": "user", "content": "show me a sliding block"}])

        generation_call = stub.calls[-1]
        assert "Lecture 4" in generation_call[-1]["content"]
    finally:
        rag.set_retriever(rag.NullRetriever())


# ── upstream failures ─────────────────────────────────────────────────


async def test_classifier_outage_falls_back_to_chat(scripted) -> None:
    """A classifier that cannot answer must not take the conversation with it.

    Routing is a branch selector, not the answer. When a deployment was renamed
    on the Azure resource, the uncaught 404 turned every request into a 502 —
    including plain questions that never needed a simulation and would have been
    answered perfectly well by the chat branch.
    """
    from openai import NotFoundError  # noqa: PLC0415

    stub = scripted([
        RuntimeError("deployment 'Ethel_54' does not exist"),
        "A body stays at rest unless acted on by a net force.",
    ])

    state = await sim_intent_chat.run(
        [{"role": "user", "content": "what is Newton's first law?"}]
    )

    assert state["answer_kind"] == "text"
    assert "net force" in state["assistant_answer"]
    assert state["intent"] == "chat"
    assert state["intent_confidence"] == 0.0
    assert stub.call_count == 2, "the chat answer must still be attempted"
    assert NotFoundError  # imported to document the real-world trigger


async def test_total_outage_names_the_setting_to_fix(scripted) -> None:
    """When nothing can be reached, the error has to be actionable."""
    from fastapi import HTTPException  # noqa: PLC0415

    from simchat.routes.chat import _upstream_detail  # noqa: PLC0415

    class NotFoundError(Exception):
        pass

    detail = _upstream_detail(NotFoundError("Error code: 404"))
    assert "REASONING_DEPLOYMENT" in detail
    assert "INTENT_DEPLOYMENT" in detail
    assert ".env" in detail
    assert HTTPException  # the route wraps this detail in a 502


async def test_auth_failure_points_at_the_key(scripted) -> None:
    from simchat.routes.chat import _upstream_detail  # noqa: PLC0415

    class AuthenticationError(Exception):
        pass

    detail = _upstream_detail(AuthenticationError("401"))
    assert "AZURE_OPENAI_API_KEY" in detail


# ── conversational follow-ups ─────────────────────────────────────────


async def test_a_follow_up_carries_the_earlier_subject_to_the_generator(scripted) -> None:
    """The generator sees the conversation, not just the last message.

    A reviewer asked about static and kinetic friction, then for "one
    simulation example", and got projectile motion: structurally valid,
    correctly scored, about the wrong subject. The intent classifier had always
    received the whole message list; the generator received one string, and a
    follow-up carries its subject in the turns before it.

    No scored run could have caught this — every benchmark prompt is
    self-contained, so none of them is a follow-up.
    """
    stub = scripted([
        intent_payload("simulation", 0.93, topic="friction"),
        load_example_json("inclined_plane"),
    ])

    await sim_intent_chat.run([
        {"role": "user", "content": "What is the difference between static and kinetic friction?"},
        {"role": "assistant", "content": "Static friction acts when surfaces are not sliding..."},
        {"role": "user", "content": "give me one simulation example"},
    ])

    # The generation call is the second one; the first is intent classification.
    generation_prompt = "".join(
        m["content"] for m in stub.calls[1] if m["role"] == "user"
    )
    assert "static and kinetic friction" in generation_prompt, (
        "the follow-up reached the generator with no subject attached"
    )
    assert "give me one simulation example" in generation_prompt


async def test_a_self_contained_request_carries_no_conversation(scripted) -> None:
    """Guards the obvious over-correction: a first message has no history, and
    padding the prompt with an empty context block helps nothing."""
    stub = scripted([
        intent_payload("simulation", 0.95, topic="projectile motion"),
        load_example_json("projectile"),
    ])

    await sim_intent_chat.run(
        [{"role": "user", "content": "Show me a projectile launched at 45 degrees"}]
    )

    generation_prompt = "".join(
        m["content"] for m in stub.calls[1] if m["role"] == "user"
    )
    assert "Conversation so far" not in generation_prompt
    assert "Simulation currently on screen" not in generation_prompt


async def test_a_follow_up_receives_the_simulation_on_screen(scripted) -> None:
    """A refinement edits the scene instead of regenerating it from text.

    Without the previous specification, "make the ramp steeper" kept the
    subject but not the scene: masses, coefficients and layout could change
    though only the angle was asked for.
    """
    previous = load_example_json("inclined_plane")
    stub = scripted([
        intent_payload("simulation", 0.95, topic="inclined plane"),
        load_example_json("inclined_plane"),
    ])

    state = await sim_intent_chat.run(
        [
            {"role": "user", "content": "Show me a box sliding down a ramp"},
            {"role": "assistant", "content": "Here is a steel box on a wooden ramp..."},
            {"role": "user", "content": "make the ramp steeper"},
        ],
        previous_spec=previous,
    )

    generation_prompt = "".join(
        m["content"] for m in stub.calls[1] if m["role"] == "user"
    )
    assert "Simulation currently on screen" in generation_prompt
    assert previous["title"] in generation_prompt, "the scene itself is in the prompt"
    assert generation_prompt.index("Simulation currently on screen") < generation_prompt.index(
        "make the ramp steeper"
    )
    assert state["answer_kind"] == "simulation"


async def test_the_json_strategy_ignores_a_previous_javascript_document(scripted) -> None:
    """Each strategy edits only its own kind of simulation."""
    stub = scripted([
        intent_payload("simulation", 0.95, topic="inclined plane"),
        load_example_json("inclined_plane"),
    ])

    await sim_intent_chat.run(
        [{"role": "user", "content": "make the ramp steeper"}],
        strategy="json",
        previous_html="<!doctype html><html><body><script></script></body></html>",
    )

    generation_prompt = "".join(
        m["content"] for m in stub.calls[1] if m["role"] == "user"
    )
    assert "Simulation currently on screen" not in generation_prompt


# ── Ethel's classifier (verbatim port) ────────────────────────────────


def test_ethel_prompt_shows_only_the_first_four_examples() -> None:
    """Ethel's service caps examples at four per intent; our richer simulation
    examples beyond the fourth never reach its model."""
    from simchat.agents.intent import ethel_classify

    prompt = ethel_classify._build_system_prompt(DEFAULT_INTENT_OPTIONS)
    examples = DEFAULT_INTENT_OPTIONS["options"]["simulation"]["examples"]
    assert ", ".join(examples[:4]) in prompt
    assert examples[4] not in prompt


def test_ethel_parser_is_lenient_like_ethels() -> None:
    from simchat.agents.intent import ethel_classify

    allowed = {"simulation", "chat"}
    fenced, _ = ethel_classify._coerce_to_result(
        '```json\n{"intent": "simulation", "confidence": 1.7}\n```', allowed, "chat")
    assert fenced["intent"] == "simulation" and fenced["confidence"] == 1.0
    unknown, _ = ethel_classify._coerce_to_result('{"intent": "dance"}', allowed, "chat")
    assert unknown["intent"] == "chat"
    word, reason = ethel_classify._coerce_to_result("simulation", allowed, "chat")
    assert (word["intent"], word["confidence"], reason) == ("simulation", 1.0, "ok_word")


async def test_classifier_is_ethels_and_uses_reasoning_effort(
    scripted, monkeypatch
) -> None:
    stub = scripted([intent_payload("simulation", 0.9)])
    seen = {}
    original = stub.client().chat.completions.create

    async def spy(**kwargs):
        seen.update(kwargs)
        return await original(**kwargs)

    from types import SimpleNamespace
    from simchat.agents import llm
    spy_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=spy)))
    monkeypatch.setattr(llm, "get_client", lambda: spy_client)

    result = await intent_agent.classify([{"role": "user", "content": "show me a ramp"}])

    assert result.intent == "simulation" and result.confidence == 0.9
    assert seen["reasoning_effort"] == "low"
    assert seen["max_completion_tokens"] == 1024
    assert seen["messages"][0]["role"] == "system"



# ── falling back to the js generator ──────────────────────────────────

_PAGE = "```html\n<!doctype html><html><body><canvas></canvas></body></html>\n```"


async def test_the_chat_falls_back_to_javascript_when_json_builds_nothing(scripted) -> None:
    """A reviewer's crate pulled by a constant force was declined: the schema
    had no applied force. In the chat the request is then written as a page,
    marked as built without the theory checks."""
    broken = copy.deepcopy(load_example_json("inclined_plane"))
    broken["scene"]["bodies"][1]["mass_kg"] = -5.0
    scripted([
        intent_payload("simulation", 0.95, topic="forces"),
        broken, broken, broken,
        _PAGE,
    ])
    state = await sim_intent_chat.run(
        [{"role": "user", "content": "a crate pulled by a constant force"}],
        strategy="json", fallback_to_js=True,
    )
    assert state["answer_kind"] == "simulation"
    assert state["fell_back"] is True
    assert state["simulation_html"].startswith("<!doctype html>")
    assert state["declined_trace_id"] and state["declined_trace_id"] != state["trace_id"]
    assert "without the theory checks" in state["assistant_answer"]
    assert state["strategy"] == "json", "the strategy asked for is what the request records"


async def test_without_the_fallback_a_decline_stays_a_decline(scripted) -> None:
    """The evaluation page runs both strategies itself: a json decline there
    must stay one, or a JavaScript page would be graded as a structured one."""
    broken = copy.deepcopy(load_example_json("inclined_plane"))
    broken["scene"]["bodies"][1]["mass_kg"] = -5.0
    scripted([
        intent_payload("simulation", 0.95, topic="forces"),
        broken, broken, broken,
        "A crate pulled by a force accelerates at (F - f)/m...",
    ])
    state = await sim_intent_chat.run(
        [{"role": "user", "content": "a crate pulled by a constant force"}], strategy="json",
    )
    assert state["answer_kind"] == "text"
    assert not state.get("fell_back")
    assert not state.get("simulation_html")
