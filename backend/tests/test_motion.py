"""Motion without forces: kinematic bodies following a motion given in advance.

Prompted by a reviewer's hiker, walking 300 m east then 400 m north: the
schema could only move a body by forces, so the request was declined.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from simchat.physics import analytic, motion
from simchat.schema.spec import SimulationSpec, canonical_path, resolve_path, set_path
from simchat.schema.validators import _motion_prediction, validate

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def errors(payload: dict) -> set[str]:
    return {i.code for i in validate(payload).issues if i.severity == "error"}


def test_the_walking_hiker_and_the_braking_car_validate() -> None:
    for name in ("hiker_walk", "braking_car"):
        report = validate(fixture(name))
        assert report.ok, (name, [str(i) for i in report.issues])


def test_a_path_is_walked_leg_by_leg() -> None:
    spec = SimulationSpec.model_validate(fixture("hiker_walk"))
    hiker = spec.scene.bodies[0]
    m, start, v0 = hiker.motion, hiker.position, hiker.linear_velocity
    assert motion.path_duration(m) == pytest.approx(5.0)
    p, v = motion.motion_at(m, start, v0, 1.0)
    assert p == pytest.approx((140.0, 8.0, 0.0)) and v == pytest.approx((140.0, 0.0, 0.0))
    p, v = motion.motion_at(m, start, v0, 3.0)  # 420 m walked: 120 m into the north leg
    assert p == pytest.approx((300.0, 8.0, -120.0)) and v == pytest.approx((0.0, 0.0, -140.0))
    p, v = motion.motion_at(m, start, v0, 9.0)
    assert p == pytest.approx((300.0, 8.0, -400.0)) and v == (0.0, 0.0, 0.0)


def test_the_hiker_predicts_what_the_reviewer_expected() -> None:
    spec = validate(fixture("hiker_walk")).spec
    _, prediction = _motion_prediction(spec, spec.expected_physics, "expected_physics")
    assert prediction.values["path_length"] == pytest.approx(700)
    assert prediction.values["displacement"] == pytest.approx(500)
    assert prediction.values["heading"] == pytest.approx(math.degrees(math.atan2(400, 300)))
    assert "north of east" in prediction.statement


def test_a_braking_car_stops_and_stays_stopped() -> None:
    spec = SimulationSpec.model_validate(fixture("braking_car"))
    car = spec.scene.bodies[0]
    values = motion.uniform_values(car.motion, car.linear_velocity)
    assert values["stop_time"] == pytest.approx(5.0) and values["stop_distance"] == pytest.approx(50.0)
    p, v = motion.motion_at(car.motion, car.position, car.linear_velocity, 8.0)
    assert p[0] == pytest.approx(50.0) and v == (0.0, 0.0, 0.0)
    thrown = car.motion.model_copy(update={"stop_at_rest": False})
    p, _ = motion.motion_at(thrown, car.position, car.linear_velocity, 8.0)
    assert p[0] == pytest.approx(20 * 8 - 0.5 * 4 * 64), "without stop_at_rest it turns back"


def test_a_leg_is_read_and_set_by_compass_direction() -> None:
    spec = SimulationSpec.model_validate(fixture("hiker_walk"))
    assert resolve_path(spec.scene, "bodies.hiker.motion.legs.1.north") == 400
    assert resolve_path(spec.scene, "bodies.hiker.motion.legs.0.east") == 300
    moved = set_path(spec, "bodies.hiker.motion.legs.1.north", 650)
    assert moved.scene.bodies[0].motion.legs[1].z == -650
    assert canonical_path("bodies.hiker.motion.legs.1.north") == "bodies.hiker.motion.legs.1.z"


def test_the_opposite_directions_read_the_same_fields_turned() -> None:
    # Both models reached for `legs.1.west` on a route walked westward.
    spec = SimulationSpec.model_validate(fixture("hiker_walk"))
    assert resolve_path(spec.scene, "bodies.hiker.motion.legs.0.west") == -300
    assert resolve_path(spec.scene, "bodies.hiker.motion.legs.1.south") == -400
    assert resolve_path(spec.scene, "bodies.hiker.motion.legs.1.down") == 0
    moved = set_path(spec, "bodies.hiker.motion.legs.0.west", 200)
    assert moved.scene.bodies[0].motion.legs[0].x == -200
    assert canonical_path("bodies.hiker.motion.legs.1.south") == "bodies.hiker.motion.legs.1.z"


def test_a_body_on_a_given_route_may_start_far_out() -> None:
    # A 2 km run placed at (750, 35, 1000) m was refused at the +/-500 m bound,
    # which is there for the solver; nothing integrates a kinematic body.
    def codes(payload: dict) -> set[str]:
        return {i.code for i in validate(payload).issues}

    far = fixture("hiker_walk")
    far["scene"]["bodies"][0]["position"].update(x=750, z=1000)
    assert "position_out_of_bounds" not in codes(far)
    beyond = fixture("hiker_walk")
    beyond["scene"]["bodies"][0]["position"].update(x=6000)
    assert "position_out_of_bounds" in codes(beyond)


def test_a_motion_needs_a_kinematic_body_and_what_its_kind_uses() -> None:
    dynamic = fixture("hiker_walk")
    dynamic["scene"]["bodies"][0].update(type="dynamic", mass_kg=70)
    assert "motion_needs_kinematic" in errors(dynamic)
    still = fixture("hiker_walk")
    still["scene"]["bodies"][0]["motion"]["speed"] = 0
    assert "path_without_speed" in errors(still)
    nowhere = fixture("hiker_walk")
    nowhere["scene"]["bodies"][0]["motion"]["legs"] = []
    assert "path_without_legs" in errors(nowhere)
    sideways = fixture("braking_car")
    sideways["scene"]["bodies"][0]["motion"]["acceleration"] = {"x": 0, "y": 0, "z": -4}
    assert "stop_needs_opposed_acceleration" in errors(sideways)


def test_a_motion_law_names_the_body_that_moves_that_way() -> None:
    d = fixture("hiker_walk")
    d["expected_physics"]["law"] = "uniform_acceleration"
    assert "law_motion_missing" in errors(d), "the hiker walks a path, it does not accelerate"
    d = fixture("hiker_walk")
    d["expected_physics"]["bodies"] = []
    assert "law_motion_missing" in errors(d)


def test_a_two_body_readout_needs_its_other_body() -> None:
    d = fixture("hiker_walk")
    d["readouts"].append({"label": "Gap", "quantity": "separation", "body": "hiker", "unit": "m",
                          "at": "live", "other": "friend", "plane": "xz"})
    assert "readout_needs_other" in errors(d)


def test_the_motion_laws_are_predicted_from_values() -> None:
    p = analytic.predict("uniform_acceleration", {"v0": 20, "a": 4, "stop_time": 5, "stop_distance": 50})
    assert "stops after t = v₀/a = 5.00 s" in p.statement
    p = analytic.predict("path_motion", {"path_length": 7, "displacement": 5, "heading": 90, "duration": 1, "ground": 0})
    assert "above the +x direction" in p.statement, "a route in a vertical plane"
