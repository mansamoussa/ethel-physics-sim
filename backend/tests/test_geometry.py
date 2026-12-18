"""Derived placement — `rests_on`, `pivot`, and `seat_bodies`.

The failure these exist to prevent is specific and was observed twice: a box
seated on a ramp by hand-computed world coordinates is correct at exactly one
angle, and the ramp angle is the scenario's headline control. So the tests that
matter here are the ones that sweep the angle rather than check a single pose.
"""

from __future__ import annotations

import math

import pytest

from simchat.schema import validators
from simchat.schema.examples import load_example
from simchat.schema.geometry import (
    half_extents,
    local_coordinates,
    rotation_matrix,
    seat_bodies,
    spring_endpoints,
    support_order,
)
from simchat.schema.spec import (
    Body,
    Joint,
    Material,
    Pivot,
    Shape,
    SimulationSpec,
    Support,
    Vec3,
    set_path,
)

RAMP_ANGLES = [0.0, -5.0, -12.5, -20.0, -30.0, -45.0, -60.0]


def _ramp_and_box() -> SimulationSpec:
    return load_example("inclined_plane")


# ── the rotation convention ───────────────────────────────────────────


def test_rotation_matrix_is_orthonormal():
    m = rotation_matrix(Vec3(x=17.0, y=-40.0, z=63.0))
    for i in range(3):
        assert math.isclose(sum(c * c for c in m[i]), 1.0, abs_tol=1e-12)
        for j in range(i + 1, 3):
            assert math.isclose(sum(m[i][k] * m[j][k] for k in range(3)), 0.0, abs_tol=1e-12)


def test_rotation_about_z_matches_the_hand_computation():
    """-20 deg about z sends +x down and to the right, as the ramp specs assume."""
    m = rotation_matrix(Vec3(z=-20.0))
    x = tuple(m[i][0] for i in range(3))
    assert x[0] == pytest.approx(math.cos(math.radians(-20)))
    assert x[1] == pytest.approx(math.sin(math.radians(-20)))
    assert x[1] < 0


def test_half_extents_matches_the_collider_for_each_shape():
    assert half_extents(Shape(kind="box", half_extents=Vec3(x=5, y=0.2, z=3))) == (5, 0.2, 3)
    assert half_extents(Shape(kind="sphere", radius=0.4)) == (0.4, 0.4, 0.4)
    assert half_extents(Shape(kind="cylinder", radius=0.3, height=2.0)) == (0.3, 1.0, 0.3)


# ── seating ───────────────────────────────────────────────────────────


def test_seating_is_a_no_op_without_relationships():
    spec = load_example("projectile")
    assert seat_bodies(spec).model_dump() == spec.model_dump()


def test_reference_spec_is_already_seated():
    """The authored coordinates and the derived ones agree.

    The inclined-plane spec passed renderer parity in the browser before
    `rests_on` existed. If seating moved it, the new placement would not be the
    geometry that was verified.
    """
    spec = _ramp_and_box()
    seated = seat_bodies(spec)
    for before, after in zip(spec.scene.bodies, seated.scene.bodies):
        for a, b in zip(before.position.as_tuple(), after.position.as_tuple()):
            assert a == pytest.approx(b, abs=1e-3)


def test_seating_is_idempotent():
    spec = seat_bodies(_ramp_and_box())
    assert seat_bodies(spec).model_dump() == spec.model_dump()


@pytest.mark.parametrize("angle", RAMP_ANGLES)
def test_box_stays_in_contact_at_every_ramp_angle(angle):
    """The bug, stated as a test: turn the slider, the box stays on the surface."""
    spec = seat_bodies(set_path(_ramp_and_box(), "bodies.ramp.rotation_deg.z", angle))
    ramp, box = spec.scene.body("ramp"), spec.scene.body("box")

    _, normal_offset, _ = local_coordinates(box, ramp)
    contact = half_extents(ramp.shape)[1] + half_extents(box.shape)[1]
    assert normal_offset == pytest.approx(contact, abs=1e-9)
    assert box.rotation_deg.z == pytest.approx(angle)


@pytest.mark.parametrize("angle", RAMP_ANGLES)
def test_box_keeps_its_position_along_the_slope(angle):
    spec = seat_bodies(set_path(_ramp_and_box(), "bodies.ramp.rotation_deg.z", angle))
    along, _, _ = local_coordinates(spec.scene.body("box"), spec.scene.body("ramp"))
    assert along == pytest.approx(spec.scene.body("box").rests_on.along, abs=1e-9)


@pytest.mark.parametrize("angle", RAMP_ANGLES)
def test_pivoted_ramp_keeps_its_foot_on_the_ground(angle):
    spec = seat_bodies(set_path(_ramp_and_box(), "bodies.ramp.rotation_deg.z", angle))
    ramp = spec.scene.body("ramp")
    hx, hy, _ = half_extents(ramp.shape)
    r = math.radians(angle)
    foot_y = ramp.position.y + hx * math.sin(r) - hy * math.cos(r)
    assert foot_y == pytest.approx(ramp.pivot.at.y, abs=1e-9)


def test_seating_leaves_a_dangling_support_alone():
    """Unresolvable relationships stay as authored, for the validator to report."""
    spec = _ramp_and_box()
    spec.scene.body("box").rests_on = Support(body="nonexistent")
    authored = spec.scene.body("box").position.as_tuple()
    assert seat_bodies(spec).scene.body("box").position.as_tuple() == authored


def test_support_order_places_supports_before_dependants():
    def box(body_id: str, rests_on: str | None) -> Body:
        return Body(
            id=body_id,
            type="dynamic",
            shape=Shape(kind="box", half_extents=Vec3(x=0.5, y=0.5, z=0.5)),
            mass_kg=1.0,
            rests_on=Support(body=rests_on) if rests_on else None,
        )

    # Declared child-first, so a naive single pass would place `top` too early.
    bodies = [box("top", "middle"), box("middle", "base"), box("base", None)]
    ordered, unresolvable = support_order(bodies)
    assert [b.id for b in ordered] == ["middle", "top"]
    assert unresolvable == []


def test_support_order_reports_a_cycle_instead_of_looping():
    def box(body_id: str, rests_on: str) -> Body:
        return Body(
            id=body_id,
            type="dynamic",
            shape=Shape(kind="box", half_extents=Vec3(x=0.5, y=0.5, z=0.5)),
            mass_kg=1.0,
            rests_on=Support(body=rests_on),
        )

    ordered, unresolvable = support_order([box("a", "b"), box("b", "a")])
    assert ordered == []
    assert {b.id for b in unresolvable} == {"a", "b"}


def test_stacking_seats_each_level_on_the_one_below():
    spec = _ramp_and_box()
    box = spec.scene.body("box")
    lid = box.model_copy(deep=True)
    lid.id = "lid"
    lid.rests_on = Support(body="box", along=0.0)
    spec.scene.bodies.append(lid)

    seated = seat_bodies(set_path(spec, "bodies.ramp.rotation_deg.z", -35.0))
    _, offset, _ = local_coordinates(seated.scene.body("lid"), seated.scene.body("box"))
    assert offset == pytest.approx(1.0, abs=1e-9)  # two 0.5 m half-heights


# ── validation ────────────────────────────────────────────────────────


def test_reference_spec_still_validates():
    assert validators.validate(_ramp_and_box()).ok


def _displace_along_normal(spec: SimulationSpec, body_id: str, support_id: str, metres: float):
    """Move a body off its seat, the way a hand-computed placement misses it."""
    body, support = spec.scene.body(body_id), spec.scene.body(support_id)
    body.rests_on = None
    normal = [rotation_matrix(support.rotation_deg)[i][1] for i in range(3)]
    body.position = Vec3(
        x=body.position.x + normal[0] * metres,
        y=body.position.y + normal[1] * metres,
        z=body.position.z + normal[2] * metres,
    )
    return spec


def test_unseated_body_inside_a_tilted_ramp_is_rejected():
    """The generated-spec failure: the model's own trigonometry, off by 0.4 m.

    -0.401 m is the largest under-shoot in the recorded inclined-plane
    generations; it puts the box inside the slab, and Rapier resolves the
    overlap by throwing it out through the underside.
    """
    spec = _displace_along_normal(seat_bodies(_ramp_and_box()), "box", "ramp", -0.401)

    issue = next(i for i in validators.validate_plausibility(spec) if i.code == "unseated_body")
    assert "inside the surface" in issue.message


def test_unseated_body_floating_above_a_tilted_ramp_is_rejected():
    """+0.517 m — the largest over-shoot in the same recorded generations."""
    spec = _displace_along_normal(seat_bodies(_ramp_and_box()), "box", "ramp", 0.517)

    issue = next(i for i in validators.validate_plausibility(spec) if i.code == "unseated_body")
    assert "floats above" in issue.message
    assert '"rests_on"' in issue.hint


def test_correctly_hand_seated_body_is_accepted():
    """The rule is about the geometry being wrong, not about the field being absent."""
    spec = seat_bodies(_ramp_and_box())
    spec.scene.body("box").rests_on = None
    codes = [i.code for i in validators.validate_plausibility(spec)]
    assert "unseated_body" not in codes


def test_unknown_support_is_reported():
    spec = _ramp_and_box()
    spec.scene.body("box").rests_on = Support(body="ramps")
    codes = [i.code for i in validators.validate_plausibility(spec)]
    assert "rests_on_unknown" in codes


def test_self_support_is_reported():
    spec = _ramp_and_box()
    spec.scene.body("box").rests_on = Support(body="box")
    codes = [i.code for i in validators.validate_plausibility(spec)]
    assert "rests_on_self" in codes


def test_overhanging_the_end_of_the_support_is_reported():
    spec = _ramp_and_box()
    spec.scene.body("box").rests_on = Support(body="ramp", along=4.8)  # ramp half-length 5.0
    codes = [i.code for i in validators.validate_plausibility(spec)]
    assert "rests_on_overhang" in codes


def test_pivot_corner_outside_half_extent_units_is_reported():
    spec = _ramp_and_box()
    spec.scene.body("ramp").pivot = Pivot(corner=Vec3(x=5.0, y=-0.2), at=Vec3(x=9.4))
    codes = [i.code for i in validators.validate_plausibility(spec)]
    assert "pivot_corner_out_of_range" in codes


def test_control_bound_to_a_derived_field_is_reported():
    """A slider wired to a seated body's position renders, moves, and does nothing."""
    spec = _ramp_and_box()
    spec.controls[0].bind = "bodies.box.position.x"

    issue = next(
        i for i in validators.validate_plausibility(spec) if i.code == "bind_to_derived_field"
    )
    assert "ramp" in issue.message


# ── spring alignment ──────────────────────────────────────────────────


def _horizontal_spring() -> SimulationSpec:
    """A wall and a block at different heights — the generated arrangement that
    produced a spring hanging at 23.5 degrees."""
    spec = load_example("spring")
    scene = spec.scene
    wall, block = scene.bodies[0], scene.bodies[1]
    wall.shape = Shape(kind="box", half_extents=Vec3(x=0.2, y=1.9, z=1.0))
    wall.position = Vec3(x=-5.8, y=1.9, z=0.0)
    block.shape = Shape(kind="box", half_extents=Vec3(x=0.5, y=0.5, z=0.5))
    block.position = Vec3(x=-2.8, y=0.9, z=0.0)
    joint = scene.joints[0]
    joint.axis = "x"
    joint.anchor_a = Vec3(x=0.2, y=0.0, z=0.0)
    joint.anchor_b = Vec3(x=-0.5, y=0.0, z=0.0)
    return spec


def _spring_delta(spec: SimulationSpec) -> tuple[float, float, float]:
    by_id = {b.id: b for b in spec.scene.bodies}
    a, b = spring_endpoints(spec.scene.joints[0], by_id)
    return (b[0] - a[0], b[1] - a[1], b[2] - a[2])


def test_horizontal_spring_is_levelled():
    """The bug: a wall anchor 1 m above the block it pulls on."""
    assert _spring_delta(_horizontal_spring())[1] == pytest.approx(-1.0)

    delta = _spring_delta(seat_bodies(_horizontal_spring()))
    assert delta[1] == pytest.approx(0.0, abs=1e-9)
    assert delta[2] == pytest.approx(0.0, abs=1e-9)
    assert delta[0] == pytest.approx(2.3)  # separation along the axis is kept


def test_levelling_moves_the_wall_anchor_not_the_mass():
    """Where a spring is bolted is free; where the mass sits is physics."""
    before = _horizontal_spring()
    after = seat_bodies(before)
    assert after.scene.body("bob").position.as_tuple() == before.scene.body("bob").position.as_tuple()
    assert after.scene.joints[0].anchor_a.y == pytest.approx(-1.0)


def test_vertical_spring_is_already_aligned():
    spec = load_example("spring")
    assert spec.scene.joints[0].axis == "y"
    assert seat_bodies(spec).model_dump() == seat_bodies(seat_bodies(spec)).model_dump()
    delta = _spring_delta(seat_bodies(spec))
    assert (delta[0], delta[2]) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_free_axis_is_left_alone():
    """An inclined spring somebody asked for stays inclined."""
    spec = _horizontal_spring()
    spec.scene.joints[0].axis = "free"
    assert _spring_delta(seat_bodies(spec))[1] == pytest.approx(-1.0)
    assert not [i for i in validators.validate_plausibility(spec) if i.code.startswith("spring_")]


def test_spring_without_an_axis_is_rejected():
    spec = _horizontal_spring()
    spec.scene.joints[0].axis = None
    issue = next(
        i for i in validators.validate_plausibility(spec) if i.code == "spring_axis_missing"
    )
    assert "'free'" in issue.hint


def test_anchor_landing_outside_its_body_is_a_warning():
    """A short wall cannot reach down to the block's height — the spring would
    be bolted to thin air."""
    spec = _horizontal_spring()
    spec.scene.body("anchor").shape = Shape(kind="box", half_extents=Vec3(x=0.2, y=0.3, z=1.0))

    issues = validators.validate_plausibility(seat_bodies(spec))
    issue = next(i for i in issues if i.code == "spring_anchor_outside_body")
    assert issue.severity == "warning"


def test_validate_returns_the_seated_spec():
    """Downstream gets coordinates the renderer agrees with, not authored ones."""
    spec = _ramp_and_box()
    spec.scene.body("box").position = Vec3(x=0.0, y=99.0, z=0.0)

    report = validators.validate(spec)
    assert report.spec is not None
    assert report.spec.scene.body("box").position.y == pytest.approx(3.58, abs=0.05)


# ── Hinges follow their body's dimensions ─────────────────────────────


def _pendulum(half_len: float = 2.0, anchor_y: float | None = None):
    """A post with an arm hinged at its upper end, swinging at 15 deg."""
    material = Material(name="steel", mu_s=0.4, mu_k=0.3, restitution=0.0)
    post = Body(
        id="post", type="fixed",
        shape=Shape(kind="box", half_extents=Vec3(x=0.3, y=2.5, z=0.2)),
        position=Vec3(x=0.0, y=2.5, z=-0.4), material=material,
    )
    arm = Body(
        id="arm", type="dynamic", mass_kg=2.0,
        shape=Shape(kind="box", half_extents=Vec3(x=0.1, y=half_len, z=0.1)),
        position=Vec3(x=0.0, y=0.0, z=0.0), rotation_deg=Vec3(x=0, y=0, z=15),
        material=material,
    )
    joint = Joint(
        id="hinge", kind="revolute", body_a="post", body_b="arm", axis="z",
        anchor_a=Vec3(x=0.0, y=2.5, z=0.4),
        anchor_b=Vec3(x=0.0, y=anchor_y if anchor_y is not None else half_len, z=0.0),
    )
    spec = _ramp_and_box()
    spec.scene.bodies = [post, arm]
    spec.scene.joints = [joint]
    return spec


def _hinge_lands_on_pivot(spec) -> bool:
    arm, post = spec.scene.body("arm"), spec.scene.body("post")
    j = spec.scene.joints[0]
    theta = math.radians(arm.rotation_deg.z)
    hinge = (
        arm.position.x - j.anchor_b.y * math.sin(theta),
        arm.position.y + j.anchor_b.y * math.cos(theta),
    )
    pivot = (post.position.x + j.anchor_a.x, post.position.y + j.anchor_a.y)
    return abs(hinge[0] - pivot[0]) < 1e-6 and abs(hinge[1] - pivot[1]) < 1e-6


@pytest.mark.parametrize("new_length", [1.0, 2.0, 3.0])
def test_a_length_slider_keeps_the_arm_on_its_hinge(new_length: float):
    """The control a pendulum most needs. Written once, `anchor_b` goes stale
    the moment the arm is resized: a 2 m arm shortened to 1 m hung from a point
    a metre past its own end, while the prediction — reading the same field —
    kept updating correctly. A right number on a visibly broken scene.
    """
    spec = _pendulum(half_len=2.0)
    spec.scene.body("arm").shape.half_extents.y = new_length

    seated = seat_bodies(spec)
    assert seated.scene.joints[0].anchor_b.y == pytest.approx(new_length)
    assert _hinge_lands_on_pivot(seated)


def test_an_interior_hinge_is_left_where_it_was_authored():
    """A seesaw on an off-centre fulcrum is a deliberate choice, not a stale
    anchor, so pinning it to the plank's end would change the physics."""
    spec = _pendulum(half_len=2.0, anchor_y=0.4)  # 20% along, well inside
    seated = seat_bodies(spec)
    assert seated.scene.joints[0].anchor_b.y == pytest.approx(0.4)


def test_seating_a_hinge_is_idempotent():
    spec = _pendulum()
    once = seat_bodies(spec)
    twice = seat_bodies(once)
    assert twice.scene.body("arm").position.y == pytest.approx(once.scene.body("arm").position.y)
    assert twice.scene.joints[0].anchor_b.y == pytest.approx(once.scene.joints[0].anchor_b.y)
