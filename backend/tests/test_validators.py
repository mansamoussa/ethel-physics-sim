"""Validator tiers A/B/C.

The contract these tests defend: a correct spec produces no errors, and every
failure mode the professor's feedback named (mass, force, friction, boundary
values) produces a *specific, actionable* issue rather than a generic one —
because the issue list is what the repair loop feeds back to the model.
"""

from __future__ import annotations

import pytest

from simchat.schema.examples import REFERENCE_SCENARIOS, load_example
from simchat.schema.spec import Joint, Shape, Vec3
from simchat.schema.validators import validate, validate_agreement, validate_plausibility


def codes(report_or_issues) -> set[str]:
    issues = getattr(report_or_issues, "issues", report_or_issues)
    return {i.code for i in issues}


# ── Tier A ────────────────────────────────────────────────────────────


def test_missing_required_field_is_a_tier_a_issue() -> None:
    report = validate({"version": 1, "title": "no scene"})
    assert not report.ok
    assert report.spec is None
    assert all(i.tier == "A" for i in report.errors)
    assert any("explanation" in i.path or "scene" in i.path for i in report.errors)


def test_wrong_type_is_a_tier_a_issue() -> None:
    payload = load_example("inclined_plane").model_dump()
    payload["scene"]["bodies"][1]["mass_kg"] = "two kilos"
    report = validate(payload)
    assert not report.ok
    assert all(i.tier == "A" for i in report.errors)


# ── Reference specs must pass cleanly ─────────────────────────────────


@pytest.mark.parametrize("name", sorted(REFERENCE_SCENARIOS))
def test_reference_specs_validate_without_errors(name: str) -> None:
    report = validate(load_example(name))
    assert report.ok, f"{name} produced errors:\n{report.as_prompt_feedback()}"


@pytest.mark.parametrize("name", sorted(REFERENCE_SCENARIOS))
def test_reference_specs_declare_a_checkable_law(name: str) -> None:
    spec = load_example(name)
    assert spec.expected_physics is not None
    assert spec.expected_physics.law == REFERENCE_SCENARIOS[name]


# ── Tier B: mass, friction, restitution, gravity ──────────────────────


def test_negative_mass_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").mass_kg = -5.0
    assert "mass_nonpositive" in codes(validate_plausibility(spec))


def test_absurd_mass_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").mass_kg = 5e6
    assert "mass_implausible" in codes(validate_plausibility(spec))


def test_dynamic_body_without_mass_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").mass_kg = None
    assert "mass_missing" in codes(validate_plausibility(spec))


def test_kinetic_friction_above_static_is_rejected() -> None:
    """mu_k > mu_s is physically impossible and silently produces a body that
    sticks once moving — exactly the class of error tier B exists to catch."""
    spec = load_example("inclined_plane")
    spec.scene.body("box").material.mu_k = 0.9
    spec.scene.body("box").material.mu_s = 0.3
    assert "friction_inverted" in codes(validate_plausibility(spec))


def test_out_of_range_friction_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").material.mu_s = 7.5
    assert "friction_out_of_range" in codes(validate_plausibility(spec))


def test_restitution_above_one_is_rejected() -> None:
    """e > 1 creates energy from nothing; the ball climbs higher every bounce."""
    spec = load_example("collision")
    spec.scene.body("ball1").material.restitution = 1.4
    assert "restitution_out_of_range" in codes(validate_plausibility(spec))


def test_implausible_gravity_is_rejected() -> None:
    spec = load_example("projectile")
    spec.scene.gravity.y = -500.0
    assert "gravity_implausible" in codes(validate_plausibility(spec))


def test_zero_gravity_is_only_a_warning() -> None:
    spec = load_example("projectile")
    spec.scene.gravity.y = 0.0
    issues = validate_plausibility(spec)
    gravity_issues = [i for i in issues if i.code == "gravity_zero"]
    assert gravity_issues and gravity_issues[0].severity == "warning"


# ── Tier B: boundaries and geometry ───────────────────────────────────


def test_interpenetrating_bodies_are_rejected() -> None:
    """Overlapping bodies are ejected violently on the first physics step."""
    spec = load_example("collision")
    spec.scene.body("ball2").position.x = spec.scene.body("ball1").position.x
    assert "bodies_interpenetrate" in codes(validate_plausibility(spec))


def test_body_below_the_ground_plane_is_rejected() -> None:
    spec = load_example("collision")
    spec.scene.body("ball1").position.y = -12.0
    assert "body_below_ground" in codes(validate_plausibility(spec))


def test_far_away_body_is_rejected() -> None:
    spec = load_example("collision")
    spec.scene.body("ball1").position.x = 9000.0
    assert "position_out_of_bounds" in codes(validate_plausibility(spec))


def test_box_without_dimensions_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").shape.half_extents = None
    assert "shape_missing_dims" in codes(validate_plausibility(spec))


def test_scene_with_no_dynamic_body_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").type = "fixed"
    assert "no_dynamic_body" in codes(validate_plausibility(spec))


def test_duplicate_body_ids_are_rejected() -> None:
    spec = load_example("collision")
    spec.scene.body("ball2").id = "ball1"
    assert "duplicate_body_id" in codes(validate_plausibility(spec))


def test_joint_referencing_unknown_body_is_rejected() -> None:
    spec = load_example("spring")
    spec.scene.joints[0].body_b = "ghost"
    assert "joint_dangling" in codes(validate_plausibility(spec))


def test_joint_kind_the_renderer_cannot_draw_is_rejected() -> None:
    """The schema accepts three joint kinds; the renderer draws two.

    Asked for a pendulum, the model reached for a revolute joint back when none
    was implemented: it validated, rendered, and dropped the constraint, so the
    rod and bob fell apart on screen. A simulation that is confidently wrong is
    worse than a refusal, so this must be an error and reach the repair loop —
    not a warning. `fixed` is the kind still unimplemented.
    """
    spec = load_example("spring")
    spec.scene.joints[0].kind = "fixed"
    issues = validate_plausibility(spec)
    unsupported = [i for i in issues if i.code == "joint_kind_unsupported"]
    assert unsupported, "'fixed' joint passed validation"
    assert unsupported[0].severity == "error"
    # The hint is the model's only instruction on the retry, so it has to name
    # the kinds that do work rather than only refusing the one that does not.
    assert "revolute" in unsupported[0].hint and "spring" in unsupported[0].hint


@pytest.mark.parametrize("kind", ["spring", "revolute"])
def test_implemented_joint_kinds_are_accepted(kind: str) -> None:
    """Guards the obvious way to break the rule above: rejecting every joint."""
    spec = load_example("spring")
    spec.scene.joints[0].kind = kind
    spec.scene.joints[0].axis = "z" if kind == "revolute" else spec.scene.joints[0].axis
    assert "joint_kind_unsupported" not in codes(validate_plausibility(spec))


def _pendulum(post_z: float = -0.4, post_half_y: float = 2.5, bob: bool = False):
    """A pendulum: fixed post, hinged arm, optionally a bob and no arm at all.

    Geometry taken from real generations — the working one put the post behind
    the swing plane at z = -0.4 and reached forward with the anchor.
    """
    from simchat.schema.spec import SimulationSpec

    spec = load_example("spring").model_dump()
    spec["scene"]["joints"] = [{
        "id": "hinge", "kind": "revolute", "body_a": "post", "body_b": "arm",
        "axis": "z", "anchor_a": {"x": 0.0, "y": post_half_y, "z": -post_z},
        "anchor_b": {"x": 0.0, "y": 1.0, "z": 0.0},
        "stiffness": None, "rest_length": None, "damping": None,
    }]
    material = {"name": "steel", "mu_s": 0.4, "mu_k": 0.3, "restitution": 0.0}
    common = {"rotation_deg": {"x": 0, "y": 0, "z": 0},
              "linear_velocity": {"x": 0, "y": 0, "z": 0},
              "material": material, "color": "#888888", "rests_on": None, "pivot": None}
    spec["scene"]["bodies"] = [
        {"id": "post", "type": "fixed", "mass_kg": None,
         "shape": {"kind": "box", "half_extents": {"x": 0.3, "y": post_half_y, "z": 0.2},
                   "radius": None, "height": None},
         "position": {"x": 0.0, "y": post_half_y, "z": post_z}, **common},
        {"id": "arm", "type": "dynamic", "mass_kg": 2.0,
         "shape": ({"kind": "sphere", "radius": 0.3, "half_extents": None, "height": None}
                   if bob else
                   {"kind": "box", "half_extents": {"x": 0.1, "y": 1.0, "z": 0.1},
                    "radius": None, "height": None}),
         "position": {"x": 0.0, "y": post_half_y - 1.0, "z": 0.0}, **common},
    ]
    return SimulationSpec.model_validate(spec)


def test_a_support_behind_the_swing_plane_is_not_an_obstruction() -> None:
    """The correct design, and the one the model produced unprompted: the post
    sits at z = -0.4 while the arm swings at z = 0, so they cannot touch."""
    assert "pendulum_path_obstructed" not in codes(validate_plausibility(_pendulum(post_z=-0.4)))


def test_a_support_in_the_swing_plane_is_rejected() -> None:
    """Hand-testing found this before the benchmark could: a post running from
    the pivot to the floor at z = 0 is struck by the bob twice per period."""
    issues = [i for i in validate_plausibility(_pendulum(post_z=0.0))
              if i.code == "pendulum_path_obstructed"]
    assert issues and issues[0].severity == "error"


def test_a_double_pendulum_may_not_declare_a_period() -> None:
    """Asked for a double pendulum the model built one correctly — two hinged
    arms, each with a bob — and then declared `pendulum_period` for it.

    A double pendulum is chaotic and has no closed-form period, so the number
    beside it would describe nothing. The scene is worth keeping; only the claim
    has to go, which is what the hint asks for.
    """
    spec = _pendulum(post_z=-0.6)
    arm = spec.scene.body("arm")
    lower = arm.model_copy(deep=True)
    lower.id = "lower_arm"
    lower.position = Vec3(x=0.0, y=arm.position.y - 2.0, z=0.0)
    spec.scene.bodies.append(lower)
    spec.scene.joints.append(Joint(
        id="middle", kind="revolute", body_a="arm", body_b="lower_arm", axis="z",
        anchor_a=Vec3(x=0.0, y=-1.0, z=0.0), anchor_b=Vec3(x=0.0, y=1.0, z=0.0),
    ))
    spec.expected_physics = load_example("spring").expected_physics
    spec.expected_physics.law = "pendulum_period"
    spec.expected_physics.params = [
        p for p in spec.expected_physics.params if p.name == "length"
    ] or spec.expected_physics.params[:1]
    spec.expected_physics.params[0].name = "length"
    spec.expected_physics.params[0].path = "bodies.arm.shape.half_extents.y"

    assert "pendulum_is_chaotic" in codes(validate_agreement(spec))

    # Dropping the claim keeps the scene: the demonstration is the chaos.
    spec.expected_physics = None
    assert "pendulum_is_chaotic" not in codes(validate_agreement(spec))


def test_a_ball_wider_than_its_arm_is_measured_against_the_post() -> None:
    """A thin arm clears a post the ball on its end does not.

    Measuring depth against the hinged body alone passed a real generation
    whose bob struck the post twice a period; the impacts threw the arm over
    the top and it came to rest horizontal. The swept volume is the whole
    assembly, not the one body the joint names.
    """
    spec = _pendulum(post_z=-0.35)
    spec.scene.body("post").shape.half_extents = Vec3(x=0.18, y=2.5, z=0.18)
    arm = spec.scene.body("arm")
    arm.shape.half_extents = Vec3(x=0.07, y=2.0, z=0.07)
    ball = arm.model_copy(deep=True)
    ball.id = "ball"
    ball.shape = Shape(kind="sphere", radius=0.3)
    ball.position = Vec3(x=0.0, y=arm.position.y - 2.0, z=0.0)
    spec.scene.bodies.append(ball)
    spec.scene.joints.append(Joint(
        id="ball_hinge", kind="revolute", body_a="arm", body_b="ball", axis="z",
        anchor_a=Vec3(x=0.0, y=-2.0, z=0.0), anchor_b=Vec3(x=0.0, y=0.3, z=0.0),
    ))

    # The arm alone clears the post in z; the ball does not.
    assert "pendulum_path_obstructed" in codes(validate_plausibility(spec))


def test_a_support_that_never_reaches_the_swing_plane_is_rejected() -> None:
    """Pushing the post fully behind the arm keeps it clear of the arc but
    leaves the hinge spanning an empty gap, and a joint draws nothing — so the
    arm reads as swinging in front of the post rather than on it. Observed on a
    real generation once the prompt started asking for the z offset."""
    issues = [i for i in validate_plausibility(_pendulum(post_z=-0.4))
              if i.code == "pendulum_pivot_bare"]
    assert issues and issues[0].severity == "error"


def test_an_axle_at_the_pivot_satisfies_every_pendulum_rule() -> None:
    """The design the prompt asks for, and the only one that can satisfy rules
    pulling in opposite directions: the support must clear the swept arc yet
    still meet the arm at the pivot. A tall post behind the plane plus a
    compact axle reaching into it does both, and hinging to the axle makes it
    the jointed pair — so axle and arm may overlap, as a real bearing does."""
    spec = _pendulum(post_z=-0.6)
    post = spec.scene.body("post")
    post.shape.half_extents = Vec3(x=0.15, y=2.5, z=0.15)
    axle = post.model_copy(deep=True)
    axle.id = "axle"
    axle.shape = Shape(kind="cylinder", radius=0.09, height=0.7)
    axle.position = Vec3(x=0.0, y=2.5, z=-0.3)
    axle.rotation_deg = Vec3(x=90.0, y=0.0, z=0.0)
    spec.scene.bodies.append(axle)
    spec.scene.joints = [Joint(
        id="hinge", kind="revolute", body_a="axle", body_b="arm", axis="z",
        anchor_a=Vec3(x=0.0, y=0.0, z=0.3), anchor_b=Vec3(x=0.0, y=1.0, z=0.0),
    )]

    found = {i.code for i in validate_plausibility(spec) if i.code.startswith("pendulum_")}
    assert not found, f"the recommended design was rejected: {found}"


def test_a_bob_hinged_in_mid_air_with_no_arm_is_rejected() -> None:
    """Physically a valid pendulum; on screen a ball orbiting nothing, because
    a joint draws no mesh of its own."""
    assert "pendulum_arm_missing" in codes(validate_plausibility(_pendulum(bob=True)))


def test_revolute_joint_must_say_which_axis_it_hinges_about() -> None:
    """A hinge with no axis is not a hinge. The renderer falls back to z, but
    guessing on the model's behalf is how a pendulum ends up spinning flat."""
    spec = load_example("spring")
    spec.scene.joints[0].kind = "revolute"
    spec.scene.joints[0].axis = "free"
    assert "revolute_axis_missing" in codes(validate_plausibility(spec))


# ── Tier B: bindings — the payoff of the dotted-path design ───────────


def test_hallucinated_control_binding_is_caught() -> None:
    """The failure this design exists to prevent: a slider wired to a field
    that does not exist would otherwise ship as a control that does nothing."""
    spec = load_example("inclined_plane")
    spec.controls[0].bind = "bodies.ramp.angle_of_inclination"
    issues = validate_plausibility(spec)
    assert "bind_unresolved" in codes(issues)


def test_control_bound_to_a_non_numeric_field_is_caught() -> None:
    spec = load_example("inclined_plane")
    spec.controls[0].bind = "bodies.box.color"
    assert "bind_not_numeric" in codes(validate_plausibility(spec))


def test_control_whose_range_excludes_its_value_is_caught() -> None:
    spec = load_example("inclined_plane")
    spec.controls[1].min = 100.0
    spec.controls[1].max = 200.0  # mass is 2.0, outside the slider
    assert "control_value_outside_range" in codes(validate_plausibility(spec))


def test_inverted_control_range_is_caught() -> None:
    spec = load_example("inclined_plane")
    spec.controls[1].min, spec.controls[1].max = 50.0, 0.5
    assert "control_range_invalid" in codes(validate_plausibility(spec))


def test_spec_without_controls_is_rejected() -> None:
    spec = load_example("inclined_plane")
    spec.controls = []
    assert "no_controls" in codes(validate_plausibility(spec))


def test_unresolvable_law_parameter_is_caught() -> None:
    spec = load_example("inclined_plane")
    for param in spec.expected_physics.params:
        if param.name == "mu_s":
            param.path = "bodies.box.friction"
    assert "law_param_unresolved" in codes(validate_plausibility(spec))


def test_missing_law_parameter_is_caught() -> None:
    spec = load_example("inclined_plane")
    spec.expected_physics.params = [
        p for p in spec.expected_physics.params if p.name != "mu_k"
    ]
    assert "law_param_missing" in codes(validate_plausibility(spec))


def test_readout_referencing_unknown_body_is_caught() -> None:
    spec = load_example("inclined_plane")
    spec.readouts[0].body = "crate"
    assert "readout_unknown_body" in codes(validate_plausibility(spec))


# ── Tier C: does the prose match the arithmetic? ──────────────────────


def test_explanation_promising_sliding_on_a_static_setup_is_caught() -> None:
    """The most dangerous hallucination: everything renders, nothing errors,
    and the simulation quietly teaches the opposite of what the text claims."""
    spec = load_example("inclined_plane")
    spec.scene.body("box").material.mu_s = 1.1  # tan(20 deg) = 0.36 < 1.1
    spec.scene.body("box").material.mu_k = 1.0
    report = validate(spec)
    assert "narrative_contradicts_law" in codes(report)


def test_consistent_static_setup_passes() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").material.mu_s = 1.1
    spec.scene.body("box").material.mu_k = 1.0
    spec.explanation = "With such a high static friction the box remains at rest on the slope."
    spec.expected_physics.prediction = "The box does not slide."
    report = validate(spec)
    assert "narrative_contradicts_law" not in codes(report)


def test_projectile_that_barely_moves_is_caught() -> None:
    spec = load_example("projectile")
    spec.scene.body("projectile").linear_velocity.x = 0.05
    spec.scene.body("projectile").linear_velocity.y = 0.05
    report = validate(spec)
    assert "outcome_degenerate" in codes(report)


def test_spring_slower_than_the_scenario_runs_is_flagged() -> None:
    spec = load_example("spring")
    spec.scene.body("bob").mass_kg = 18.0
    spec.scene.joints[0].stiffness = 6.0  # T ~ 10.9 s
    spec.duration_s = 4.0
    report = validate(spec)
    slow = [i for i in report.issues if i.code == "outcome_too_slow"]
    assert slow and slow[0].severity == "warning"


# ── Repair feedback ───────────────────────────────────────────────────


def test_issues_render_as_actionable_repair_feedback() -> None:
    spec = load_example("inclined_plane")
    spec.scene.body("box").mass_kg = -5.0
    spec.controls[0].bind = "bodies.ramp.tilt"
    feedback = validate(spec).as_prompt_feedback()

    assert "mass" in feedback.lower()
    assert "bodies.ramp.tilt" in feedback
    # every line must tell the model what to do, not merely what is wrong
    for line in feedback.splitlines():
        assert "—" in line, f"issue without a hint: {line}"


def test_later_tiers_are_skipped_once_a_tier_fails() -> None:
    """Tier C findings built on a spec that already failed tier B would be
    noise in the repair prompt."""
    spec = load_example("inclined_plane")
    spec.scene.body("box").mass_kg = -5.0
    report = validate(spec)
    assert not report.ok
    assert not any(i.tier == "C" for i in report.issues)


# ── Tier C: the contact, not one body in it ───────────────────────────


def test_friction_is_averaged_across_the_pair_in_contact() -> None:
    """Rapier gives each collider its own coefficient and averages the pair, so
    a box of 0.2 on a ramp of 0.4 decelerates at 0.3. Reading the box alone
    over-predicts its acceleration by a third, and the panel then reports a
    number the scene will not produce."""
    spec = load_example("inclined_plane")
    box = spec.scene.body("box")
    ramp = spec.scene.body("ramp")
    box.material.mu_s, box.material.mu_k = 0.3, 0.2
    ramp.material.mu_s, ramp.material.mu_k = 0.5, 0.4

    issues = validate_agreement(spec)
    codes = [i.code for i in issues]
    assert "stated_number_contradicts_law" in codes, codes


def test_a_number_in_the_prose_is_checked_against_the_law() -> None:
    """The qualitative checks catch a story that contradicts its parameters;
    this catches one that agrees in kind and disagrees in size. A ramp scene
    claimed 3.21 m/s² while its surfaces averaged to 2.36 — right that it
    slides, wrong by a third about how fast, and passing every check because
    "slides" was true."""
    spec = load_example("inclined_plane")
    # Both fields, because a model that gets the arithmetic wrong writes the
    # same wrong number in each — which is what the recorded failure did. A
    # single stray figure beside a correct one is not treated as a
    # contradiction: an explanation may legitimately compare two cases.
    spec.explanation = "The box slides down with an acceleration of 99.0 m/s²."
    spec.expected_physics.prediction = "a = 99.0 m/s²."
    codes = [i.code for i in validate_agreement(spec)]
    assert "stated_number_contradicts_law" in codes, codes


def test_one_stray_figure_beside_a_correct_one_is_not_flagged() -> None:
    """An explanation may contrast two cases — "on ice it would be 3.4, here it
    is 1.51" — so a disagreeing number is only a contradiction when nothing
    stated agrees."""
    spec = load_example("inclined_plane")
    spec.explanation = "On ice this would reach 3.4 m/s²; here it is 1.51 m/s²."
    codes = [i.code for i in validate_agreement(spec)]
    assert "stated_number_contradicts_law" not in codes, codes


def test_quoting_gravity_is_not_a_contradiction() -> None:
    """An explanation legitimately mentions g = 9.81 m/s² while predicting a
    different acceleration for the body."""
    spec = load_example("inclined_plane")
    spec.explanation = (
        "With g = 9.81 m/s², the box slides once tan(theta) exceeds mu_s."
    )
    codes = [i.code for i in validate_agreement(spec)]
    assert "stated_number_contradicts_law" not in codes, codes


def test_a_french_explanation_is_checked_too() -> None:
    """The explanation is written in the student's language, so a French one
    says "3,21 m/s²"."""
    spec = load_example("inclined_plane")
    spec.explanation = "La caisse glisse avec une accélération de 99,0 m/s²."
    spec.expected_physics.prediction = "a = 99,0 m/s²."
    codes = [i.code for i in validate_agreement(spec)]
    assert "stated_number_contradicts_law" in codes, codes
