"""Readouts held at a moment, and a projectile prediction right for a raised launch.

Prompted by a reviewer's request, "measure the range and the time in the air
until it hits the ground", which the schema could not express: every readout
was live, so the model built a second ball as a stopwatch and the request
ended in prose. And a stone thrown from a roof was predicted with the
equal-height range, beside an explanation that gave the right one.
"""

from __future__ import annotations

import copy
import math

from simchat.agents.simgen import fidelity
from simchat.agents.simgen.prompt_text import system_prompt
from simchat.physics import analytic
from simchat.schema.examples import load_example_json
from simchat.schema.spec import SimulationSpec
from simchat.schema.validators import launch_drop, validate

G = 9.81


def projectile(**readout_overrides) -> dict:
    spec = copy.deepcopy(load_example_json("projectile"))
    if readout_overrides:
        spec["readouts"].append({"label": "held", "unit": None, "body": "projectile",
                                 "quantity": "time", **readout_overrides})
    return spec


def codes(payload: dict) -> set[str]:
    return {i.code for i in validate(payload).issues}


def rooftop() -> SimulationSpec:
    """A reviewer's scene: a 0.25 m stone launched at (5, 3) m/s from an 8 m roof."""
    spec = projectile()
    stone = spec["scene"]["bodies"][0]
    stone["shape"] = {"kind": "sphere", "radius": 0.25}
    stone["position"] = {"x": 0, "y": 8.25, "z": 0}
    stone["linear_velocity"] = {"x": 5.0, "y": 3.0, "z": 0}
    return SimulationSpec.model_validate(spec)


def test_a_readout_is_live_unless_it_says_otherwise() -> None:
    spec = SimulationSpec.model_validate(projectile())
    assert all(r.at == "live" for r in spec.readouts)
    held = SimulationSpec.model_validate(projectile(at="impact"))
    assert held.readouts[-1].at == "impact"


def test_a_moment_that_can_be_taken_passes() -> None:
    assert not codes(projectile(at="impact")) & {"readout_needs_body", "readout_moment_never",
                                                 "readout_time_extreme"}
    assert "readout_peak_never" not in codes(projectile(quantity="height", at="peak"))


def test_moments_that_never_come_are_reported() -> None:
    assert "readout_time_extreme" in codes(projectile(at="max")), "the maximum of time is now"
    assert "readout_needs_body" in codes(projectile(at="impact", body=None))
    assert "readout_needs_body" in codes(projectile(quantity="distance", at="rest", body=None))

    downward = projectile(quantity="height", at="peak")
    downward["scene"]["bodies"][0]["linear_velocity"]["y"] = -1.0
    assert "readout_peak_never" in codes(downward), "a body thrown down has no top"


def test_the_drop_is_read_off_the_scene() -> None:
    assert launch_drop(SimulationSpec.model_validate(projectile()),
                       "bodies.projectile.linear_velocity.x") == 0.0, "launched from the floor"
    assert math.isclose(launch_drop(rooftop(), "bodies.projectile.linear_velocity.x"), 8.0)


def test_a_raised_launch_is_predicted_to_the_ground() -> None:
    p = analytic.predict("projectile_range", {"vx": 5.0, "vy": 3.0, "g": G, "h0": 8.0})
    t = (3 + math.sqrt(9 + 2 * G * 8)) / G
    assert math.isclose(p.values["flight_time"], t, rel_tol=1e-9)
    assert math.isclose(p.values["range"], 5 * t, rel_tol=1e-9)
    assert abs(p.values["range"] - 8.10) < 0.01, "the number the reviewer's explanation gave"
    assert "above where it lands" in p.statement

    level = analytic.predict("projectile_range", {"vx": 5.0, "vy": 3.0, "g": G})
    assert math.isclose(level.values["range"], 2 * 5 * 3 / G, rel_tol=1e-9), "unchanged on the floor"


def test_the_prompt_and_the_judge_know_about_held_readouts() -> None:
    prompt = system_prompt()
    assert "## Readouts" in prompt and "`impact`" in prompt
    assert "stands in for" in prompt, "no stopwatch bodies"
    assert "held at a moment" in fidelity.CAPABILITIES
    assert "rebuilding the scene cannot add it" in fidelity._SYSTEM


def test_the_harness_scores_only_live_readouts() -> None:
    from eval.score_render import Labels

    defs = [
        {"label": "Range at landing", "quantity": "position_x", "body": "ball", "at": "impact"},
        {"label": "x", "quantity": "position_x", "body": "ball", "at": "live"},
    ]
    labels = Labels(defs, {"Range at landing": 8.1, "x": 3.0})
    assert labels.by_quantity("position_x", body="ball") == "x"


def pool_scene(vx: float) -> dict:
    """A stone launched from a 6 m roof towards a pool whose near edge is at
    x = -3; it starts over the building, not over the water."""
    spec = projectile()
    stone = spec["scene"]["bodies"][0]
    stone.update(shape={"kind": "sphere", "radius": 0.12}, mass_kg=0.02,
                 position={"x": -5.8, "y": 6.3, "z": 0},
                 linear_velocity={"x": vx, "y": 2.5, "z": 0})
    spec["scene"]["fluid_regions"] = [{
        "id": "pool_water", "density": 1000.0, "linear_drag": 1.5,
        "center": {"x": 2.0, "y": 0.8, "z": 0.0},
        "half_extents": {"x": 5.0, "y": 0.8, "z": 2.5},
    }]
    return spec


def test_a_stone_thrown_into_a_pool_reaches_it() -> None:
    scene = SimulationSpec.model_validate(pool_scene(vx=4.5)).scene
    assert scene.fluid_at("projectile") is None, "fixture: it starts over the roof"
    assert scene.fluid_reached("projectile") is scene.fluid_regions[0]
    assert "fluid_region_holds_nothing" not in codes(pool_scene(vx=4.5))


def test_a_stone_that_falls_short_of_the_pool_does_not() -> None:
    scene = SimulationSpec.model_validate(pool_scene(vx=0.5)).scene
    assert scene.fluid_reached("projectile") is None
    assert "fluid_region_holds_nothing" in codes(pool_scene(vx=0.5))


async def test_generation_calls_are_cut_and_retried_rather_than_left_hanging(monkeypatch) -> None:
    """A hung call once cost 11 minutes: the client's 10-minute default plus a
    retry. Generation now passes its own cap; other calls keep the default."""
    from simchat.agents import llm
    from simchat.agents.simgen import generate_js, generate_json
    from simchat.settings import get_settings

    seen: dict[str, float | None] = {}

    async def structured(messages, **kwargs):
        seen["json"] = kwargs.get("timeout")
        raise RuntimeError("stop here")

    async def plain(messages, **kwargs):
        seen["js"] = kwargs.get("timeout")
        raise RuntimeError("stop here")

    monkeypatch.setattr(llm, "complete_structured", structured)
    monkeypatch.setattr(llm, "complete", plain)
    await generate_json.generate("a stone thrown off a building")
    await generate_js.generate("a stone thrown off a building")

    settings = get_settings()
    assert seen["json"] == settings.structured_timeout_s == 180.0
    assert seen["js"] == settings.javascript_timeout_s == 360.0

    client = llm._client_for(30.0) if llm.profile_configured() else None
    if client is not None:
        assert client.timeout == 30.0 and client.max_retries == 1


def test_a_stone_thrown_into_a_pool_is_predicted_to_the_water() -> None:
    spec = SimulationSpec.model_validate(pool_scene(vx=4.5))
    drop = launch_drop(spec, "bodies.projectile.linear_velocity.x")
    assert math.isclose(drop, 6.3 - 0.12 - 1.6), "from its lowest point down to the surface"


def building_with_height_control(bind: str, lo: float, hi: float) -> dict:
    spec = projectile()
    spec["scene"]["bodies"].append({
        "id": "building", "type": "fixed", "mass_kg": None,
        "shape": {"kind": "box", "half_extents": {"x": 2.0, "y": 3.0, "z": 2.0}},
        "position": {"x": -4.0, "y": 3.0, "z": 0.0},
    })
    spec["controls"].append({"bind": bind, "label": "Building height", "unit": "m",
                             "min": lo, "max": hi, "step": 0.5, "options": None})
    return spec


def test_a_box_dimension_reads_and_writes_as_its_full_size() -> None:
    from simchat.schema.spec import canonical_path, resolve_path, set_path, size_alias

    spec = SimulationSpec.model_validate(building_with_height_control(
        "bodies.building.shape.size.y", 2, 12))
    path = "bodies.building.shape.size.y"
    assert size_alias(path) == "bodies.building.shape.half_extents.y"
    assert canonical_path("bodies.ramp.rotation_deg.z") == "bodies.ramp.rotation_deg.z"
    assert resolve_path(spec.scene, path) == 6.0, "a 6 m building reads 6, not 3"

    taller = set_path(spec, path, 8.0)
    assert taller.scene.body("building").shape.half_extents.y == 4.0, "stored as half"
    assert resolve_path(taller.scene, path) == 8.0


def test_the_validator_takes_a_full_size_control_in_full_units() -> None:
    assert not codes(building_with_height_control("bodies.building.shape.size.y", 2, 12)) & {
        "bind_unresolved", "bind_not_numeric", "bind_to_derived_field", "control_value_outside_range"}
    # 6 m does not fit a range written in half-extents.
    assert "control_value_outside_range" in codes(
        building_with_height_control("bodies.building.shape.size.y", 1, 5))
    # A sphere has no half-extents, so it has no full-size path either.
    sphere = building_with_height_control("bodies.projectile.shape.size.y", 0.1, 1)
    assert "bind_unresolved" in codes(sphere)


def test_a_law_never_reads_a_full_size() -> None:
    spec = building_with_height_control("bodies.building.shape.size.y", 2, 12)
    spec["expected_physics"]["params"][0]["path"] = "bodies.building.shape.size.y"
    assert "law_param_full_size" in codes(spec)


def test_the_scorer_counts_a_full_size_control_as_the_field_it_moves() -> None:
    from simchat.schema.spec import canonical_path

    assert "half_extents.y" in canonical_path("bodies.arm.shape.size.y"), \
        "the pendulum's expected length control matches on half_extents.y"


def test_a_launch_reads_and_writes_as_speed_and_angle() -> None:
    from simchat.schema.spec import resolve_path, set_path

    spec = SimulationSpec.model_validate(projectile())  # (8.485, 8.485): 12 m/s at 45°
    angle, speed = "bodies.projectile.linear_velocity.angle_deg", "bodies.projectile.linear_velocity.speed"
    assert math.isclose(resolve_path(spec.scene, angle), 45.0, abs_tol=0.01)
    assert math.isclose(resolve_path(spec.scene, speed), 12.0, abs_tol=0.01)

    steeper = set_path(spec, angle, 60.0)
    v = steeper.scene.body("projectile").linear_velocity
    assert math.isclose(v.x, 12 * math.cos(math.radians(60)), abs_tol=0.01)
    assert math.isclose(v.y, 12 * math.sin(math.radians(60)), abs_tol=0.01), "the speed is kept"

    faster = set_path(spec, speed, 20.0)
    assert math.isclose(resolve_path(faster.scene, angle), 45.0, abs_tol=0.01), "the angle is kept"


def test_an_angle_control_validates_and_a_law_never_reads_one() -> None:
    spec = projectile()
    spec["controls"].append({"bind": "bodies.projectile.linear_velocity.angle_deg",
                             "label": "Launch angle", "unit": "°", "min": 10, "max": 80,
                             "step": 1, "options": None})
    assert not codes(spec) & {"bind_unresolved", "bind_not_numeric", "control_value_outside_range"}

    spec["expected_physics"]["params"][0]["path"] = "bodies.projectile.linear_velocity.speed"
    assert "law_param_launch_alias" in codes(spec)


def test_the_harness_measures_with_the_new_readouts() -> None:
    """The fourth run's springs used live `displacement_x` and its projectiles
    a range held at impact; the harness knew neither and left nine
    specifications unscored rather than scoring them."""
    from eval.score_render import Labels

    spring = Labels([{"label": "dx", "quantity": "displacement_x", "body": "block", "at": "live"}],
                    {"dx": 0.1})
    assert spring.oscillating() == "dx"
    assert spring.displacement("block") == "dx"

    landed = Labels([{"label": "Range", "quantity": "displacement_x", "body": "ball", "at": "impact"},
                     {"label": "v", "quantity": "speed", "body": "ball", "at": "live"}],
                    {"Range": 14.6, "v": 3.0})
    assert landed.displacement("ball") is None, "a held value is not a series"
    assert landed.held("displacement_x", "impact", "ball") == "Range"


def test_the_judge_checks_the_declared_law_against_the_request() -> None:
    """A car's bounce declared as momentum conservation passed the judge twice:
    it judged the scene and never the law the scene is checked against."""
    from simchat.schema.examples import load_example

    shown = fidelity.describe(load_example("collision"))
    assert "momentum conservation: the velocities of bodies after a collision" in shown
    assert "What the check predicts:" in shown
    rule = fidelity._SYSTEM.replace("\n", " ")
    assert "so judge them too" in rule
    assert "that one must be among the declared laws" in rule, "several laws, one asked about"


def test_the_prompt_places_the_moon_where_the_validator_accepts_it() -> None:
    from simchat.schema import validators

    prompt = system_prompt()
    assert f"{validators._HILL_STABLE_FRACTION}\\,a" in prompt, "prompt and validator disagree"


def test_a_launch_rounded_by_the_model_fits_its_speed_slider() -> None:
    """(9.6593, 2.5882) m/s is 10.00004 m/s: inside a slider ending at 10."""
    spec = projectile()
    spec["scene"]["bodies"][0]["linear_velocity"] = {"x": 9.6593, "y": 2.5882, "z": 0}
    spec["controls"].append({"bind": "bodies.projectile.linear_velocity.speed", "label": "Launch speed",
                             "unit": "m/s", "min": 7.0, "max": 10.0, "step": 0.1, "options": None})
    assert "control_value_outside_range" not in codes(spec)
    spec["controls"][-1]["max"] = 9.9
    assert "control_value_outside_range" in codes(spec), "a real overshoot is still refused"
