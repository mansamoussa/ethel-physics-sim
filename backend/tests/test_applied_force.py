"""A constant applied force on a body: Newton's second law with friction.

Prompted by a reviewer's crate, pulled to the right with 40 N while it slides
at 2 m/s on a floor with kinetic friction 0.20: the structured strategy had no
way to push a body, said so, and declined after a rebuild that faked the pull
with a motion given in advance.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from simchat.physics import analytic
from simchat.schema.spec import SimulationSpec, resolve_path, set_path, strict_schema
from simchat.schema.validators import _stated_accelerations, validate

FIXTURES = Path(__file__).parent / "fixtures"


def crate() -> dict:
    return json.loads((FIXTURES / "pulled_crate.json").read_text(encoding="utf-8"))


def codes(payload: dict) -> set[str]:
    return {i.code for i in validate(payload).issues}


def test_the_reviewers_crate_validates() -> None:
    report = validate(crate())
    assert report.ok, report.as_prompt_feedback()
    assert not report.issues


def test_a_pull_stronger_than_friction_speeds_the_crate_up() -> None:
    p = analytic.predict("applied_force", {"fx": 40, "mass": 10, "mu_k": 0.2, "v0": 2})
    assert p.values["acceleration"] == pytest.approx((40 - 0.2 * 10 * 9.81) / 10)
    assert p.booleans == {"moves": True, "stops": False}
    assert "stop_time" not in p.values


def test_a_weaker_pull_lets_friction_stop_it() -> None:
    p = analytic.predict("applied_force", {"fx": 0, "mass": 10, "mu_k": 0.2, "mu_s": 0.5, "v0": 2})
    a = 0.2 * 9.81
    assert p.values["acceleration"] == pytest.approx(-a)
    assert p.values["stop_time"] == pytest.approx(2 / a)
    assert p.values["stop_distance"] == pytest.approx(4 / (2 * a))
    assert p.booleans["stays_stopped"] is True


def test_from_rest_it_starts_only_past_static_friction() -> None:
    held = analytic.predict("applied_force", {"fx": 25, "mass": 10, "mu_k": 0.2, "mu_s": 0.3})
    assert held.booleans["moves"] is False and held.values["acceleration"] == 0
    starts = analytic.predict("applied_force", {"fx": 35, "mass": 10, "mu_k": 0.2, "mu_s": 0.3})
    assert starts.booleans["moves"] is True
    assert starts.values["acceleration"] == pytest.approx((35 - 0.2 * 98.1) / 10)


def test_a_pull_at_an_angle_lightens_the_normal_force() -> None:
    fx, fy = 40 * math.cos(math.radians(30)), 40 * math.sin(math.radians(30))
    p = analytic.predict("applied_force", {"fx": fx, "fy": fy, "mass": 10, "mu_k": 0.2, "v0": 1})
    assert p.values["normal_force"] == pytest.approx(98.1 - 20)


def test_a_pull_reads_and_writes_as_magnitude_and_angle() -> None:
    spec = SimulationSpec.model_validate(crate())
    assert resolve_path(spec.scene, "bodies.crate.applied_force.magnitude") == pytest.approx(40)
    angled = set_path(spec, "bodies.crate.applied_force.angle_deg", 30)
    assert angled.scene.bodies[0].applied_force.y == pytest.approx(20)
    assert "applied_force" in json.dumps(strict_schema(SimulationSpec))


def test_a_wrong_acceleration_in_the_explanation_is_caught() -> None:
    wrong = crate()
    wrong["explanation"] = wrong["explanation"].replace("2.04", "3.50")
    assert "stated_number_contradicts_law" in codes(wrong)


def test_numbers_written_in_latex_are_read() -> None:
    text = r"so $a = 2.04\,\mathrm{m/s^2}$, and $1.5\ \text{m}/\text{s}^{2}$, g = 9.81 m/s^2"
    assert _stated_accelerations(text) == [2.04, 1.5]


def test_friction_is_the_contact_with_the_floor() -> None:
    # A crate of 0.2 on a floor of 0.4 slides at their mean, as on a ramp.
    rough = crate()
    rough["scene"]["ground_material"].update(mu_s=0.6, mu_k=0.4)
    rough["explanation"] = "The pull is 40 N against friction."
    report = validate(rough)
    assert report.ok
    p = analytic.predict("applied_force", {"fx": 40, "mass": 10, "mu_k": 0.3, "mu_s": 0.6, "v0": 2})
    assert p.values["acceleration"] == pytest.approx((40 - 0.3 * 98.1) / 10)


def test_a_force_on_a_body_that_cannot_move_is_refused() -> None:
    fixed = crate()
    fixed["scene"]["bodies"][0].update(type="kinematic")
    assert "applied_force_needs_dynamic" in codes(fixed)


def test_a_pushed_body_conserves_neither_energy_nor_momentum() -> None:
    for law in ("energy_conservation", "momentum_total"):
        claim = crate()
        claim["expected_physics"] = {"law": law, "params": [], "tolerance": 0.05,
                                     "prediction": None, "bodies": ["crate"]}
        assert "conservation_cannot_hold" in codes(claim)


def test_the_slope_law_does_not_hide_a_push() -> None:
    ramp = json.loads((Path(__file__).parents[1] / "simchat" / "agents" / "simgen" / "prompts"
                       / "examples" / "inclined_plane.json").read_text(encoding="utf-8"))
    pushed = copy.deepcopy(ramp)
    box = next(b for b in pushed["scene"]["bodies"] if b["type"] == "dynamic")
    box["applied_force"] = {"x": 10, "y": 0, "z": 0}
    assert "law_ignores_applied_force" not in codes(ramp)
    assert "law_ignores_applied_force" in codes(pushed)
