"""2D diagrams: the `visualization` intent's handler.

Prompted by a reviewer's request for a top-down diagram of a hiker walking
300 m east then 400 m north, with the displacement and its angle north of
east. It was classified as a visualization, answered in chat, and came back as
raw HTML; asked for as a simulation, it was declined, since nothing moves.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from simchat.agents.vizgen import fidelity, generate_diagram
from simchat.flows import sim_intent_chat
from simchat.physics import vectors
from simchat.schema.diagram import DiagramSpec, resolve_diagram_path, set_diagram_path
from simchat.schema.diagram_validators import validate_diagram
from simchat.schema.spec import strict_schema

EXAMPLES = Path(generate_diagram.PROMPTS_DIR) / "examples"


def example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))


def codes(payload: dict) -> set[str]:
    return {i.code for i in validate_diagram(payload).issues}


def intent_payload(name: str, confidence: float) -> dict:
    return {"intent": name, "confidence": confidence, "topic": "test", "language": "en", "reason": "test"}


# ── schema, formulas, validation ───────────────────────────────────────


def test_the_schema_is_accepted_by_strict_output() -> None:
    schema = strict_schema(DiagramSpec)
    assert set(schema["required"]) == set(schema["properties"])


@pytest.mark.parametrize("name", generate_diagram.FEWSHOT)
def test_every_worked_example_validates(name: str) -> None:
    report = validate_diagram(example(name))
    assert report.ok, [str(i) for i in report.issues]


def test_the_hiker_reads_what_the_reviewer_expected() -> None:
    spec = DiagramSpec.model_validate(example("hiker"))
    g = vectors.resolve(spec)
    read = {r.label: vectors.readout_value(spec, g, r) for r in spec.readouts}
    assert read["Distance walked"] == pytest.approx(700)
    assert read["Displacement"] == pytest.approx(500)
    assert read["Angle north of east"] == pytest.approx(math.degrees(math.atan2(400, 300)))
    assert g.head("north") == pytest.approx((300, 400)), "the north leg starts where the east leg ends"


def test_a_slider_moves_the_route_and_its_resultant() -> None:
    spec = DiagramSpec.model_validate(example("hiker"))
    assert resolve_diagram_path(spec, "vectors.east.dx") == 300
    moved = set_diagram_path(spec, "vectors.east.dx", 600)
    g = vectors.resolve(moved)
    assert g.head("north") == pytest.approx((600, 400))
    assert vectors.magnitude(g.vectors["displacement"]) == pytest.approx(math.hypot(600, 400))


def test_a_wrong_claim_is_caught_with_the_formulas_value() -> None:
    d = example("hiker")
    d["expected_math"][0]["claimed"][2]["value"] = 36.87  # the angle from north, not from east
    report = validate_diagram(d)
    [issue] = [i for i in report.issues if i.code == "claim_contradicts_formula"]
    assert "53.13" in issue.message


def test_references_that_do_not_resolve_are_refused() -> None:
    loop = example("hiker")
    loop["vectors"][0]["tail"] = "head:north"
    assert "diagram_reference" in codes(loop)
    ghost = example("hiker")
    ghost["vectors"][2]["of"] = ["east", "west"]
    assert "diagram_reference" in codes(ghost)
    angle = example("hiker")
    angle["angles"][0]["between"] = ["axis:x", "nowhere"]
    assert "angle_reference" in codes(angle)


def test_a_drawing_a_slider_pushes_off_the_axes_is_refused() -> None:
    d = example("hiker")
    d["axes"]["x"]["max"] = 500
    assert "content_outside_axes" in codes(d)
    d["axes"]["x"]["max"] = None
    d["axes"]["x"]["min"] = None
    assert "content_outside_axes" not in codes(d), "a null range fits the content"


def test_a_claim_the_relation_does_not_give_is_refused() -> None:
    d = example("hiker")
    d["expected_math"][0]["claimed"].append({"name": "speed", "value": 1.0})
    assert "claim_unknown" in codes(d)


def test_a_braking_car_stays_stopped_and_a_thrown_ball_turns_back() -> None:
    spec = DiagramSpec.model_validate(example("braking_graph"))
    car = spec.curves[0]
    assert vectors.curve_value(car, 4.0) == pytest.approx(4.0)
    assert vectors.curve_value(car, 8.0) == 0.0, "stopped at 5 s, not reversing"
    ball = car.model_copy(update={"stops_at_rest": False})
    assert vectors.curve_value(ball, 8.0) == pytest.approx(-12.0)
    values = vectors.predict(spec, vectors.resolve(spec), spec.expected_math[0])
    assert values["stop_time"] == pytest.approx(5.0) and values["stop_distance"] == pytest.approx(50.0)


def test_components_of_a_force_on_a_slope() -> None:
    spec = DiagramSpec.model_validate(example("slope_components"))
    values = vectors.predict(spec, vectors.resolve(spec), spec.expected_math[0])
    assert values["x"] == pytest.approx(98.1 * math.sin(math.radians(30)), rel=1e-9)
    assert values["y"] == pytest.approx(-98.1 * math.cos(math.radians(30)), rel=1e-9)


def test_the_judge_reads_what_is_drawn_and_measured() -> None:
    text = fidelity.describe(DiagramSpec.model_validate(example("hiker")))
    assert "length 500 at 53.13°" in text
    assert "Distance walked': path_length of east, north = 700 m" in text


# ── the flow ───────────────────────────────────────────────────────────


async def test_a_visualization_request_produces_a_diagram(scripted) -> None:
    scripted([intent_payload("visualization", 0.99), example("hiker")])
    state = await sim_intent_chat.run([{"role": "user", "content": "a top-down diagram of a hiker walking east then north"}])
    assert state["answer_kind"] == "diagram"
    assert state["diagram_spec"]["title"]
    assert state["assistant_answer"].startswith("The hiker walks")
    assert state["simulation_spec"] is None


async def test_a_diagram_that_never_validates_is_answered_in_plain_chat(scripted) -> None:
    """Not with "cannot simulate": a picture nobody can draw from the request
    is answered in words, as a question would be."""
    broken = example("hiker")
    broken["vectors"][2]["of"] = ["ghost"]
    scripted([intent_payload("visualization", 0.95), broken, broken, broken,
              "The displacement is the straight arrow from start to finish."])
    state = await sim_intent_chat.run([{"role": "user", "content": "draw the displacement"}])
    assert state["answer_kind"] == "text"
    assert state["assistant_answer"].startswith("The displacement")


async def test_a_forced_request_can_be_a_diagram(scripted) -> None:
    """On the evaluation page nothing goes to chat, but a diagram request is
    still a diagram."""
    scripted([intent_payload("visualization", 0.6), example("hiker")])
    state = await sim_intent_chat.run([{"role": "user", "content": "hiker diagram"}], force_simulation=True)
    assert state["answer_kind"] == "diagram"
    assert state["intent"] == "visualization" and state["intent_confidence"] == 1.0
