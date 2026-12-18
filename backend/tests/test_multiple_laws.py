"""Several laws per simulation, and the two conservation laws.

A specification used to declare one law, so the rest of a scene went
unchecked: the flight of a stone thrown into a pool when buoyancy was
declared, the second crate of a comparison, the spacecraft of a gravity
assist. `more_physics` holds the others, each validated and predicted like the
main one; `energy_conservation` and `momentum_total` cover a system of bodies,
and are refused where the scene's own physics, or the engine's, cannot keep
the total.
"""

from __future__ import annotations

import copy
import math

from simchat.agents.simgen import fidelity
from simchat.physics import energy
from simchat.schema.examples import load_example_json
from simchat.schema.spec import SimulationSpec
from simchat.schema.validators import law_entries, validate

G = 9.81


def law(name: str, params: dict[str, str] | None = None, bodies: list[str] | None = None) -> dict:
    return {
        "law": name,
        "tolerance": 0.05,
        "prediction": None,
        "bodies": bodies or [],
        "params": [{"name": k, "path": v} for k, v in (params or {}).items()],
    }


def issues(payload: dict) -> dict[str, list[str]]:
    """Issue code -> the paths it was reported at."""
    out: dict[str, list[str]] = {}
    for i in validate(payload).issues:
        out.setdefault(i.code, []).append(i.path)
    return out


def errors(payload: dict) -> set[str]:
    return {i.code for i in validate(payload).issues if i.severity == "error"}


def stone_into_pool() -> dict:
    """A reviewer's request: a stone thrown from a roof lands in a pool and sinks."""
    spec = copy.deepcopy(load_example_json("projectile"))
    stone = spec["scene"]["bodies"][0]
    stone.update(id="stone", shape={"kind": "sphere", "radius": 0.15}, mass_kg=36.8,
                 position={"x": -5.8, "y": 6.3, "z": 0}, linear_velocity={"x": 4.5, "y": 2.5, "z": 0})
    stone["material"]["restitution"] = 0.0
    spec["scene"]["fluid_regions"] = [{
        "id": "water", "density": 1000.0, "linear_drag": 1.5,
        "center": {"x": 2.0, "y": 0.8, "z": 0.0}, "half_extents": {"x": 5.0, "y": 0.8, "z": 2.5},
    }]
    spec["controls"] = [c for c in spec["controls"] if "gravity" in c["bind"]]
    spec["readouts"] = [{"label": "Height", "quantity": "height", "body": "stone", "unit": "m", "at": "live"}]
    spec["expected_physics"] = law("projectile_range", {
        "vx": "bodies.stone.linear_velocity.x", "vy": "bodies.stone.linear_velocity.y"})
    spec["more_physics"] = [law("archimedes", {
        "fluid_density": "fluid_regions.water.density", "mass": "bodies.stone.mass_kg"})]
    spec["explanation"] = "The stone flies off the roof, lands in the water and sinks to the bottom."
    return spec


def elastic_balls() -> dict:
    """The collision reference, every surface elastic, claiming its energy."""
    spec = copy.deepcopy(load_example_json("collision"))
    spec["scene"]["ground_material"]["restitution"] = 1.0
    spec["more_physics"] = [law("energy_conservation", bodies=["ball1", "ball2"])]
    return spec


# ── several laws ──────────────────────────────────────────────────────────


def test_a_spec_without_more_physics_has_its_one_law() -> None:
    spec = SimulationSpec.model_validate(load_example_json("projectile"))
    assert spec.more_physics == []
    assert [ep.law for ep in spec.laws()] == ["projectile_range"]


def test_every_declared_law_is_listed_with_its_place() -> None:
    spec = validate(stone_into_pool()).spec
    assert spec is not None
    assert [(where, ep.law) for where, ep in law_entries(spec)] == [
        ("expected_physics", "projectile_range"),
        ("more_physics[0]", "archimedes"),
    ]


def test_a_stone_into_a_pool_validates_and_predicts_both_laws() -> None:
    report = validate(stone_into_pool())
    assert report.spec is not None, [str(i) for i in report.issues]
    assert not errors(stone_into_pool())


def test_an_issue_in_a_second_law_names_that_law() -> None:
    spec = stone_into_pool()
    spec["more_physics"][0]["params"][0]["path"] = "fluid_regions.lake.density"
    found = issues(spec)
    assert any(p.startswith("more_physics[0]") for p in found.get("law_param_unresolved", [])), found


def test_a_law_declared_twice_is_a_warning() -> None:
    spec = stone_into_pool()
    spec["more_physics"].append(copy.deepcopy(spec["expected_physics"]))
    report = validate(spec)
    dup = [i for i in report.issues if i.code == "law_duplicated"]
    assert dup and all(i.severity == "warning" for i in dup)


def test_the_judge_reads_every_declared_law() -> None:
    spec = validate(stone_into_pool()).spec
    assert spec is not None
    text = fidelity.describe(spec)
    assert "Declared laws" in text
    assert "projectile_range" in text or fidelity.LAW_IN_WORDS["projectile_range"] in text
    assert "archimedes" in text or fidelity.LAW_IN_WORDS["archimedes"] in text


def test_the_strict_schema_carries_more_physics() -> None:
    from simchat.schema.spec import strict_schema

    schema = strict_schema()
    assert "more_physics" in schema["properties"]
    assert "more_physics" in schema["required"], "strict output requires every field"


# ── conservation laws ─────────────────────────────────────────────────────


def test_elastic_balls_may_claim_their_energy() -> None:
    assert not errors(elastic_balls())


def test_the_stated_energy_is_the_starting_energy() -> None:
    spec = validate(elastic_balls()).spec
    assert spec is not None
    expected = 0.0
    for b in spec.scene.bodies:
        v = b.linear_velocity
        expected += 0.5 * b.mass_kg * (v.x ** 2 + v.y ** 2 + v.z ** 2) + b.mass_kg * G * b.position.y
    assert math.isclose(energy.mechanical_energy(spec, ["ball1", "ball2"]), expected, rel_tol=1e-9)


def test_the_stated_momentum_is_the_starting_momentum() -> None:
    spec = validate(elastic_balls()).spec
    assert spec is not None
    expected = sum(b.mass_kg * b.linear_velocity.x for b in spec.scene.bodies)
    assert math.isclose(energy.momentum_x(spec, ["ball1", "ball2"]), expected, rel_tol=1e-9)


def test_a_system_law_needs_its_bodies() -> None:
    spec = elastic_balls()
    spec["more_physics"][0]["bodies"] = []
    assert "law_bodies_missing" in errors(spec)
    spec["more_physics"][0]["bodies"] = ["ball1", "ghost"]
    assert "law_body_unknown" in errors(spec)


def test_energy_is_refused_below_restitution_one() -> None:
    spec = elastic_balls()
    for b in spec["scene"]["bodies"]:
        b["material"]["restitution"] = 0.8
    assert "conservation_cannot_hold" in errors(spec), "measured: 74 % lost in nine seconds"


def test_an_elastic_ball_keeps_its_energy_on_a_lossy_ground() -> None:
    """Against a fixed surface the bouncier restitution counts, as in the renderer."""
    spec = elastic_balls()
    spec["scene"]["ground_material"]["restitution"] = 0.0
    report = validate(spec)
    assert not {i.code for i in report.issues} & {"conservation_cannot_hold", "conservation_may_fail"}


def test_a_collision_is_predicted_with_the_lower_restitution() -> None:
    """A restitution slider moved one ball to 0.5 and the balls bounced at
    0.75: the engine averaged the pair while the theory read one ball. The
    renderer now takes the lower of two moving bodies, and so does the theory,
    whichever ball `e` points at."""
    from simchat.schema.validators import _predict_for, effective_restitution

    spec = copy.deepcopy(load_example_json("collision"))
    spec["scene"]["bodies"][1]["material"]["restitution"] = 0.5
    parsed = SimulationSpec.model_validate(spec)
    ep = parsed.expected_physics
    assert ep.params_map()["e"].startswith("bodies.ball1."), "e reads the elastic ball"
    assert effective_restitution(parsed, ep.params_map()) == 0.5
    _, prediction = _predict_for(parsed, ep, "expected_physics")
    assert prediction is not None and prediction.values["restitution"] == 0.5


def test_energy_is_refused_for_a_body_in_a_fluid() -> None:
    spec = stone_into_pool()
    spec["scene"]["bodies"][0]["material"]["restitution"] = 1.0
    spec["more_physics"].append(law("energy_conservation", bodies=["stone"]))
    assert "conservation_cannot_hold" in errors(spec)


def test_energy_is_refused_for_sliding_friction() -> None:
    spec = copy.deepcopy(load_example_json("inclined_plane"))
    spec["more_physics"] = [law("energy_conservation", bodies=["box"])]
    assert "conservation_cannot_hold" in errors(spec)


def test_energy_is_refused_for_jointed_bodies() -> None:
    """Measured: an undamped spring lost 20 % of its moving energy in 12 s."""
    for name, body in (("spring", "bob"), ("pendulum", "arm")):
        spec = copy.deepcopy(load_example_json(name))
        spec["more_physics"] = [law("energy_conservation", bodies=[body])]
        assert "conservation_cannot_hold" in errors(spec), name


def test_an_orbit_may_claim_its_energy() -> None:
    spec = copy.deepcopy(load_example_json("orbit"))
    spec["more_physics"] = [law("energy_conservation", bodies=["planet"])]
    assert "conservation_cannot_hold" not in errors(spec)


def test_momentum_is_refused_under_an_external_force() -> None:
    spec = elastic_balls()
    spec["more_physics"] = [law("momentum_total", bodies=["ball1", "ball2"])]
    assert "conservation_cannot_hold" not in errors(spec)

    sideways = copy.deepcopy(spec)
    sideways["scene"]["gravity"]["x"] = 1.0
    assert "conservation_cannot_hold" in errors(sideways)

    orbit = copy.deepcopy(load_example_json("orbit"))
    orbit["more_physics"] = [law("momentum_total", bodies=["planet"])]
    assert "conservation_cannot_hold" in errors(orbit), "the star's field pulls the planet"

    spring = copy.deepcopy(load_example_json("spring"))
    spring["more_physics"] = [law("momentum_total", bodies=["bob"])]
    assert "conservation_cannot_hold" in errors(spring), "the spring ties the bob to its anchor"


def test_a_stone_that_would_cross_the_pool_is_refused() -> None:
    """The reviewer's stone entered the water 0.9 m from the far edge at 9.7 m/s; the
    drag needed 4.8 m to stop it, and it rolled out across the lawn."""
    assert "body_leaves_the_fluid" not in errors(stone_into_pool()), "enters 7 m from the edge, stops in 3 m"
    short = stone_into_pool()
    short["scene"]["fluid_regions"][0]["center"]["x"] = 0.5  # 2.1 m of water ahead of the entry
    short["scene"]["fluid_regions"][0]["half_extents"]["x"] = 1.5
    assert "body_leaves_the_fluid" in errors(short)
    still = stone_into_pool()
    still["scene"]["fluid_regions"][0]["linear_drag"] = 0.0
    assert "body_leaves_the_fluid" in errors(still), "with no drag nothing stops it"
