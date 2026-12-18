"""Central-force motion, and the validator rules that keep it honest.

These exist because of one trace. Asked in French to simulate the Earth's orbit
around the Sun, the generator's first attempt set gravity to zero and placed a
sun and an earth — the right instinct. The validator answered with
`gravity_zero` ("unless the scenario is explicitly in free space, use
y = -9.81") and two pendulum complaints, and the second attempt duly came back
as a physical pendulum: a weight on a hinged arm under surface gravity, with
`pendulum_period` declared and a predicted period of 5.65 s. It passed every
check and was recorded as a success.

So the tests below fall into two groups. The first pins the capability that
made an orbit expressible at all; the second pins the validator rules that
stopped pushing scenes away from it.
"""

from __future__ import annotations

import copy
import math

import pytest

from simchat.physics import analytic
from simchat.schema.examples import load_example_json
from simchat.schema.spec import SimulationSpec, resolve_path
from simchat.schema.validators import _orbit_state, validate, validate_plausibility


def orbit_spec(**overrides) -> dict:
    spec = copy.deepcopy(load_example_json("orbit"))
    spec.update(overrides)
    return spec


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def spec_codes(payload: dict) -> list[str]:
    return [i.code for i in validate(payload).issues]


# ── the closed form ───────────────────────────────────────────────────


def test_circular_launch_gives_a_circular_orbit() -> None:
    """At exactly sqrt(mu/r) the eccentricity is zero and a = r."""
    mu, r0 = 24.0, 8.0
    p = analytic.orbit(mu, r0, math.sqrt(mu / r0))

    assert p.values["eccentricity"] == pytest.approx(0.0, abs=1e-9)
    assert p.values["semi_major_axis"] == pytest.approx(r0)
    assert p.values["period"] == pytest.approx(2 * math.pi * math.sqrt(r0**3 / mu))
    assert p.booleans["circular"]


def test_faster_than_circular_launches_from_periapsis() -> None:
    """Above the circular speed the starting radius is the *near* point."""
    p = analytic.orbit(24.0, 8.0, math.sqrt(24.0 / 8.0) * 1.15)

    assert p.values["periapsis"] == pytest.approx(8.0, rel=1e-9)
    assert p.values["apoapsis"] > 8.0


def test_slower_than_circular_launches_from_apoapsis() -> None:
    """Below it the body falls inward, so the start is the *far* point.

    The sign of that asymmetry is the thing a student is meant to discover from
    the launch-speed slider, and it is easy to get backwards in the formula."""
    p = analytic.orbit(24.0, 8.0, math.sqrt(24.0 / 8.0) * 0.85)

    assert p.values["apoapsis"] == pytest.approx(8.0, rel=1e-9)
    assert p.values["periapsis"] < 8.0


def test_escape_velocity_has_no_period() -> None:
    """A hyperbolic trajectory is a real demonstration but not a periodic one,
    so predicting a period for it would be inventing a number."""
    with pytest.raises(ValueError, match="escapes"):
        analytic.orbit(24.0, 8.0, math.sqrt(2 * 24.0 / 8.0) + 0.1)


def test_kepler_third_law_holds_across_radii() -> None:
    """T^2 proportional to a^3 — the check that the period is not just a
    plausible-looking number."""
    mu = 24.0
    ratios = [
        analytic.orbit(mu, r, math.sqrt(mu / r)).values["period"] ** 2 / r**3
        for r in (5.0, 8.0, 12.0, 20.0)
    ]
    assert all(x == pytest.approx(ratios[0], rel=1e-9) for x in ratios)


# ── the reference spec ────────────────────────────────────────────────


def test_the_reference_orbit_validates() -> None:
    report = validate(orbit_spec())
    assert report.ok, [str(i) for i in report.issues]


def test_a_force_field_is_addressable_by_dotted_path() -> None:
    """Controls bind to `force_fields.<id>.mu`, so the path grammar has to
    reach a field by id the way it reaches a body."""
    spec = SimulationSpec.model_validate(orbit_spec())
    assert resolve_path(spec.scene, "force_fields.star_gravity.mu") == 24.0


def test_the_orbit_prediction_is_measured_off_the_scene() -> None:
    """`r0` binds to `position.x`, which is the radius only while the primary
    sits at the origin. Move the whole system and the prediction must follow —
    otherwise the panel quotes a period for an orbit that is not on screen."""
    spec = orbit_spec()
    for body in spec["scene"]["bodies"]:
        body["position"]["y"] += 6.0
    spec["scene"]["camera"]["position"]["y"] += 6.0
    spec["scene"]["camera"]["target"]["y"] += 6.0

    report = validate(spec)
    assert report.ok, [str(i) for i in report.issues]


# ── the rules that keep it a force field ──────────────────────────────


def test_uniform_gravity_alongside_a_field_is_rejected() -> None:
    """Superposing the two is neither an orbit nor a fall, and it renders
    without complaint — the exact shape of failure this whole path exists to
    stop."""
    spec = orbit_spec()
    spec["scene"]["gravity"]["y"] = -9.81
    assert "gravity_competes_with_force_field" in spec_codes(spec)


def test_a_dynamic_primary_is_not_rejected_for_being_dynamic() -> None:
    """This used to be `force_field_source_not_fixed`, and it was wrong.

    The rule was written for the one-planet case, where the closed form does
    assume a stationary centre. Applied generally it rejected every nested
    system — see the moon tests at the bottom of this file — so what remains is
    the check that actually matters: the satellite must be light enough for a
    one-way force to be a fair approximation."""
    spec = orbit_spec()
    spec["scene"]["bodies"][0]["type"] = "dynamic"
    spec["scene"]["bodies"][0]["mass_kg"] = 500.0
    assert "force_field_source_not_fixed" not in spec_codes(spec)


def test_a_body_released_from_rest_is_rejected() -> None:
    """Zero tangential velocity is a straight fall into the primary, which is
    the one arrangement that looks least like an orbit."""
    spec = orbit_spec()
    spec["scene"]["bodies"][1]["linear_velocity"] = {"x": 0.0, "y": 0.0, "z": 0.0}
    assert "orbit_has_no_launch_velocity" in spec_codes(spec)


def test_a_non_perpendicular_launch_is_warned_about() -> None:
    """A warning, not an error: the scene still runs, but `r0` is no longer an
    apsis so the closed form stops describing it."""
    spec = orbit_spec()
    spec["scene"]["bodies"][1]["linear_velocity"] = {"x": 1.4, "y": 0.0, "z": 1.4}
    issues = [i for i in validate(spec).issues if i.code == "orbit_launch_not_perpendicular"]
    assert issues and issues[0].severity == "warning"


def test_a_field_pointing_at_no_body_is_rejected() -> None:
    spec = orbit_spec()
    spec["scene"]["force_fields"][0]["source"] = "nonexistent"
    assert "force_field_source_unknown" in spec_codes(spec)


def test_starting_inside_the_primary_is_rejected() -> None:
    spec = orbit_spec()
    spec["scene"]["bodies"][1]["position"]["x"] = 0.8
    spec["controls"][1]["min"] = 0.5
    assert "orbit_starts_inside_the_primary" in spec_codes(spec)


def test_an_escape_trajectory_is_caught_by_the_law() -> None:
    spec = orbit_spec()
    spec["scene"]["bodies"][1]["linear_velocity"]["z"] = 4.0
    spec["controls"][0]["max"] = 5.0
    assert "law_uncomputable" in spec_codes(spec)


# ── the heuristics that used to fire on orbits ────────────────────────


def test_zero_gravity_is_not_flagged_when_a_field_drives_the_scene() -> None:
    """The regression this file exists for.

    `gravity_zero` told the model that zero gravity was a mistake "unless the
    scenario is explicitly in free space" — advice that is correct for a ramp
    and exactly backwards for an orbit, which is what turned attempt 0's
    correct instinct into attempt 1's pendulum."""
    spec = SimulationSpec.model_validate(orbit_spec())
    assert "gravity_zero" not in codes(validate_plausibility(spec))


def test_zero_gravity_is_still_flagged_when_nothing_drives_the_scene() -> None:
    """The warning keeps doing its original job: no gravity and no field means
    nothing accelerates, and the scene is inert."""
    spec = SimulationSpec.model_validate(load_example_json("projectile"))
    spec.scene.gravity.y = 0.0
    issues = [i for i in validate_plausibility(spec) if i.code == "gravity_zero"]
    assert issues and issues[0].severity == "warning"


def test_pendulum_heuristics_do_not_fire_on_a_scene_with_a_force_field() -> None:
    """A hinge in an orbital scene is a rotating assembly, not a pendulum.

    Handed pendulum advice — move the support clear of the swing, raise the
    pivot above the floor — a model rebuilds the scene as a pendulum, because
    that is what the advice describes."""
    spec = orbit_spec()
    spec["scene"]["bodies"].append({
        "id": "axle", "type": "fixed",
        "shape": {"kind": "box", "half_extents": {"x": 0.1, "y": 0.1, "z": 0.4},
                  "radius": None, "height": None},
        "position": {"x": 0.0, "y": 0.0, "z": -0.4},
        "rotation_deg": {"x": 0.0, "y": 0.0, "z": 0.0},
        "linear_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
        "mass_kg": None,
        "material": {"name": "steel", "mu_s": 0.3, "mu_k": 0.2, "restitution": 0.0},
        "color": "#888888", "rests_on": None, "pivot": None, "attachments": [],
    })
    found = spec_codes(spec)
    assert not [c for c in found if c.startswith("pendulum_")], found


def low_pendulum(ground: bool) -> SimulationSpec:
    """An arm hinged 1 m up and 3 m long: it reaches well below y = 0."""
    return SimulationSpec.model_validate({
        "version": 1,
        "title": "Low pendulum",
        "explanation": "An arm swinging from a bracket.",
        "scene": {
            "gravity": {"x": 0.0, "y": -9.81, "z": 0.0},
            "ground": ground,
            "ground_material": {"name": "wood", "mu_s": 0.5, "mu_k": 0.4,
                                "restitution": 0.0},
            "camera": {"position": {"x": 0.0, "y": 2.0, "z": 8.0},
                       "target": {"x": 0.0, "y": 0.0, "z": 0.0}, "fov": 60.0},
            "force_fields": [],
            "bodies": [
                {"id": "bracket", "type": "fixed",
                 "shape": {"kind": "box",
                           "half_extents": {"x": 0.1, "y": 0.1, "z": 0.3},
                           "radius": None, "height": None},
                 "position": {"x": 0.0, "y": 1.0, "z": -0.3},
                 "rotation_deg": {"x": 0.0, "y": 0.0, "z": 0.0},
                 "linear_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                 "mass_kg": None,
                 "material": {"name": "steel", "mu_s": 0.3, "mu_k": 0.2,
                              "restitution": 0.0},
                 "color": "#888888", "rests_on": None, "pivot": None,
                 "attachments": []},
                {"id": "arm", "type": "dynamic",
                 "shape": {"kind": "box",
                           "half_extents": {"x": 0.05, "y": 1.5, "z": 0.05},
                           "radius": None, "height": None},
                 "position": {"x": 0.0, "y": -0.5, "z": 0.0},
                 "rotation_deg": {"x": 0.0, "y": 0.0, "z": 0.0},
                 "linear_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                 "mass_kg": 0.5,
                 "material": {"name": "steel", "mu_s": 0.3, "mu_k": 0.2,
                              "restitution": 0.0},
                 "color": "#aaaaaa", "rests_on": None, "pivot": None,
                 "attachments": []},
            ],
            "joints": [
                {"id": "hinge", "kind": "revolute", "body_a": "bracket",
                 "body_b": "arm", "axis": "z", "stiffness": None,
                 "rest_length": None, "damping": None,
                 "anchor_a": {"x": 0.0, "y": 0.0, "z": 0.3},
                 "anchor_b": {"x": 0.0, "y": 1.5, "z": 0.0}},
            ],
        },
        "controls": [{"bind": "bodies.arm.shape.half_extents.y",
                      "label": "Arm half-length", "unit": "m",
                      "min": 0.5, "max": 1.5, "step": 0.1, "options": None}],
        "readouts": [],
        "expected_physics": None,
        "duration_s": 10.0,
    })


def test_a_pendulum_that_reaches_below_a_real_floor_is_still_rejected() -> None:
    """The rule keeps doing its original job — this is the control for the test
    below, so that one cannot pass by the check having been disabled."""
    assert "pendulum_hits_the_floor" in codes(validate_plausibility(low_pendulum(ground=True)))


def test_a_pendulum_in_a_floorless_scene_is_not_told_it_hits_the_ground() -> None:
    """`ground: false` means there is no floor. Reporting a collision with one
    sends the model rebuilding geometry to clear an obstacle that is not there —
    and that is the complaint the orbit trace was repairing when it grew a 10 m
    support post and an axle to hang the "Earth" from."""
    assert "pendulum_hits_the_floor" not in codes(validate_plausibility(low_pendulum(ground=False)))


# ── the sliders, not just the authored values ─────────────────────────


def test_sliders_that_drive_the_planet_into_the_star_are_rejected() -> None:
    """A scene is authored at one point in its own control space and explored
    everywhere else.

    This is the defect a reviewer hit on a generated Earth-Sun scene: at the
    high end of the star-mass slider and the low end of the launch-speed
    slider, the ellipse narrows until its near point is inside the sun. The
    primary is a sensor, so nothing stops the planet — it passes through the
    middle of the star. The authored combination was a clean circle, so
    nothing that looked only at that would ever have seen it."""
    spec = orbit_spec()
    # mu up, launch speed down — the corner that closes the orbit.
    spec["controls"][2]["max"] = 60.0
    spec["controls"][0]["min"] = 1.2
    assert "orbit_controls_reach_the_primary" in spec_codes(spec)


def test_sliders_that_reach_escape_velocity_are_warned_about() -> None:
    """A warning, not an error. Escape is a real thing to show — but there is no
    period to predict once the body leaves, so the readout has nothing left to
    agree with."""
    spec = orbit_spec()
    spec["controls"][0]["max"] = 3.0
    issues = [i for i in validate(spec).issues if i.code == "orbit_controls_reach_escape"]
    assert issues and issues[0].severity == "warning"


def test_the_authored_orbit_alone_is_not_enough_to_pass() -> None:
    """Guards the guard: the rule must be reading the control ranges, not the
    authored values, or it would be satisfied by any scene whose starting point
    happens to be sound."""
    spec = orbit_spec()
    spec["controls"][2]["max"] = 60.0
    spec["controls"][0]["min"] = 1.2

    # The authored configuration is untouched and perfectly circular.
    from simchat.schema.spec import SimulationSpec as _Spec
    authored = _Spec.model_validate(spec)
    planet = authored.scene.body("planet")
    field = authored.scene.force_field("star_gravity")
    r0 = planet.position.x
    v0 = planet.linear_velocity.z
    assert analytic.orbit(field.mu, r0, v0).values["periapsis"] > 1.25

    assert "orbit_controls_reach_the_primary" in spec_codes(spec)


def test_a_scene_with_no_orbit_controls_is_left_alone() -> None:
    """No sliders on mu, r0 or v0 means one reachable configuration, and the
    ordinary checks already cover it."""
    spec = orbit_spec()
    spec["controls"] = [{"bind": "bodies.planet.mass_kg", "label": "Planet mass",
                         "unit": "kg", "min": 0.5, "max": 5.0, "step": 0.5,
                         "options": None}]
    found = spec_codes(spec)
    assert not [c for c in found if c.startswith("orbit_controls_")], found


# ── nested systems: a moon around a planet around a star ──────────────
#
# The follow-up that broke the first version of this capability. Asked to add
# the Moon to a working Earth-Sun scene, the generator produced a *correct*
# spec — both orbits circular to four figures — and the validator rejected it,
# because a rule written for the one-planet case insisted the centre of an
# attraction be `fixed`. Told to repair, the model pinned the Earth and dropped
# the solar orbit, and the fidelity judge then correctly reported that the scene
# no longer answered the question. Same shape as the original pendulum trace: a
# rule for the simple case driving the model off the right answer.


def nested_spec(**overrides) -> dict:
    spec = copy.deepcopy(load_example_json("nested_orbit"))
    spec.update(overrides)
    return spec


def test_the_nested_reference_validates() -> None:
    report = validate(nested_spec())
    assert report.ok, [str(i) for i in report.issues]


def test_a_moving_source_is_allowed() -> None:
    """The renderer reads the source's position every step, so a moon tracks a
    planet that is itself in orbit. Demanding a `fixed` centre rejected that
    outright."""
    assert "force_field_source_not_fixed" not in spec_codes(nested_spec())


def test_a_body_can_be_pulled_by_two_fields_at_once() -> None:
    """Superposition. The moon is pulled by the star *and* by its planet, and
    counting only the first match made the planet's field look unused —
    `force_field_affects_nothing` on a field doing half the work in the scene."""
    spec = SimulationSpec.model_validate(nested_spec())
    assert [f.id for f in spec.scene.fields_for("moon")] == ["star_gravity", "planet_gravity"]
    assert "force_field_affects_nothing" not in spec_codes(nested_spec())


def test_the_moons_orbit_is_attributed_to_the_nearer_body() -> None:
    """Which orbit a body is *in* is decided by the strongest pull at t = 0, not
    by which field is listed first. Both fields name the moon explicitly, so
    ordering and `affects` membership are both useless as tie-breaks."""
    spec = SimulationSpec.model_validate(nested_spec())
    assert spec.scene.field_for("moon").id == "planet_gravity"
    assert spec.scene.field_for("planet").id == "star_gravity"


def test_orbital_quantities_are_measured_relative_to_the_source() -> None:
    """A moon's absolute speed is dominated by the planet carrying it round the
    star. Read absolutely, the closed form gets a number from an orbit nobody is
    in and predicts a period out by a factor of three."""
    spec = SimulationSpec.model_validate(nested_spec())
    field = spec.scene.force_field("planet_gravity")
    body, r, v, angle = _orbit_state(spec, field)

    planet = spec.scene.body("planet")
    moon = spec.scene.body("moon")
    expected_r = moon.position.x - planet.position.x
    expected_v = moon.linear_velocity.z - planet.linear_velocity.z

    assert body.id == "moon"
    assert r == pytest.approx(expected_r, abs=1e-6), "distance from the planet, not the star"
    assert v == pytest.approx(expected_v, abs=1e-3), (
        f"speed relative to the planet ({expected_v:.3f}), not its absolute "
        f"{moon.linear_velocity.z:.3f}"
    )
    assert angle == pytest.approx(90.0, abs=1e-6)
    assert moon.linear_velocity.z > 2 * expected_v, (
        "fixture assumption: the absolute speed is dominated by the planet's motion, "
        "which is what makes the relative frame matter"
    )

    # And the closed form built on those is the moon's own period, not one
    # three times too short. The circular period is the comparison; the spec's
    # launch speed is rounded to four decimals, which leaves an eccentricity of
    # ~5e-5 and moves the period by ~1e-4 — hence the loose tolerance. What is
    # being checked is the factor of three, not the fifth decimal.
    circular_period = 2 * math.pi * math.sqrt(expected_r**3 / field.mu)
    assert analytic.orbit(field.mu, r, v).values["period"] == pytest.approx(
        circular_period, rel=1e-3
    )
    # The failure this guards against, stated as what it would actually do:
    # fed the moon's absolute speed, the two-body solution does not merely
    # report a wrong period — it concludes the moon is on an escape trajectory,
    # because 3.54 m/s is well past the 2.17 m/s escape speed at this radius.
    # The scene would then be rejected as unphysical while being perfectly fine.
    with pytest.raises(ValueError, match="escapes"):
        analytic.orbit(field.mu, r, moon.linear_velocity.z)


def test_a_moon_outside_what_the_planet_can_hold_is_rejected() -> None:
    """Beyond about half the Hill radius the star wins the tug of war and the
    moon is stripped away — measured, and it happens at every timestep, so it is
    dynamics rather than a resolution problem."""
    spec = nested_spec()
    moon = next(b for b in spec["scene"]["bodies"] if b["id"] == "moon")
    moon["position"]["x"] = 9.0 + 1.2          # 0.71 Hill radii out
    moon["linear_velocity"]["z"] = 2.0 + (0.72 / 1.2) ** 0.5
    spec["controls"] = [c for c in spec["controls"] if "linear_velocity" not in c["bind"]]
    assert "satellite_outside_the_hill_sphere" in spec_codes(spec)


def test_sliders_that_stretch_the_moon_past_the_hill_sphere_are_rejected() -> None:
    """The corners again, one level up: a launch-speed slider whose top end
    swells the orbit past what the planet holds loses the moon at that setting,
    even though the authored orbit is safely inside."""
    spec = nested_spec()
    # A launch speed 20% above circular, which swells the far point of the
    # orbit past what the planet holds while staying well under escape — so it
    # is the Hill bound this exercises and not the escape check. Derived from
    # the spec so retuning the reference does not silently turn this into a
    # test of something else.
    planet = next(b for b in spec["scene"]["bodies"] if b["id"] == "planet")
    moon = next(b for b in spec["scene"]["bodies"] if b["id"] == "moon")
    v_rel = moon["linear_velocity"]["z"] - planet["linear_velocity"]["z"]
    speed = next(c for c in spec["controls"] if "linear_velocity" in c["bind"])
    speed["max"] = round(planet["linear_velocity"]["z"] + v_rel * 1.2, 4)
    assert "orbit_controls_leave_the_hill_sphere" in spec_codes(spec)


def test_a_satellite_comparable_in_mass_to_its_source_is_warned_about() -> None:
    """The field pulls the satellite without pulling back on the source, which
    is the restricted approximation and only holds for a light satellite."""
    spec = nested_spec()
    moon = next(b for b in spec["scene"]["bodies"] if b["id"] == "moon")
    moon["mass_kg"] = 4.0                       # planet is 5 kg
    spec["controls"] = [c for c in spec["controls"] if "mass_kg" not in c["bind"]]
    issues = [i for i in validate(spec).issues if i.code == "force_field_back_reaction_ignored"]
    assert issues and issues[0].severity == "warning"
