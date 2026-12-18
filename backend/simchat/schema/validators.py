"""Validation tiers A/B/C — the "validate before rendering" half of the
validation-and-repair loop.

Tier A  schema        Pydantic parse.
Tier B  plausibility  mass, friction, restitution, gravity, bounds, bindings.
Tier C  agreement     the declared law is self-consistent with the scene.

Every failure is a structured `SpecIssue` rather than a raised exception,
because the issue list is fed straight back to the model as repair
instructions. `hint` is written for that audience: it says what to do, not just
what is wrong.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import ValidationError

from simchat.physics import analytic, energy
from simchat.physics import motion as motion_physics
from simchat.schema.geometry import (
    half_extents,
    shape_volume,
    rotation_matrix,
    local_coordinates,
    seat_bodies,
    spring_endpoints,
    support_order,
)
from simchat.schema.spec import (
    Body,
    Vec3,
    PathError,
    SimulationSpec,
    resolve_path,
    size_alias,
    velocity_alias,
)

Severity = Literal["error", "warning"]

# ── Plausibility bounds ───────────────────────────────────────────────
MAX_MASS_KG = 1e4
MAX_MU = 2.0
MAX_GRAVITY = 30.0
MAX_COORD = 500.0
#: The bound for a body that follows a given motion. Nothing integrates its
#: position, so the solver's precision far from the origin does not matter,
#: and a 2 km run is a route a student may ask for.
MAX_MOTION_COORD = 5000.0
MAX_SPEED = 300.0
#: The longest run a request may fix, seconds of physics time.
MAX_STOP_S = 600.0
#: An applied force, newtons: a car's engine is a few thousand.
MAX_FORCE = 1e5
#: Share of a body's half-extent past which a part counts as at its end,
#: matching `_END_HINGE_SHARE` in `schema/geometry.py`.
_END_SHARE = 0.5


@dataclass
class SpecIssue:
    tier: Literal["A", "B", "C"]
    code: str
    path: str
    message: str
    hint: str = ""
    severity: Severity = "error"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return f"[{self.tier}/{self.code}] {self.path}: {self.message}" + (
            f" — {self.hint}" if self.hint else ""
        )


@dataclass
class ValidationReport:
    issues: list[SpecIssue]
    spec: SimulationSpec | None = None

    @property
    def errors(self) -> list[SpecIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[SpecIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_prompt_feedback(self) -> str:
        """The issue list rendered for the repair re-prompt."""
        lines = [str(i) for i in self.errors]
        lines += [f"(warning) {i}" for i in self.warnings]
        return "\n".join(f"- {line}" for line in lines)


# ──────────────────────────────────────────────────────────────────────
# Tier A — schema
# ──────────────────────────────────────────────────────────────────────


def validate_schema(payload: dict[str, Any]) -> tuple[SimulationSpec | None, list[SpecIssue]]:
    try:
        return SimulationSpec.model_validate(payload), []
    except ValidationError as exc:
        issues = []
        for err in exc.errors():
            path = ".".join(str(p) for p in err["loc"])
            issues.append(
                SpecIssue(
                    tier="A",
                    code=err["type"],
                    path=path or "<root>",
                    message=err["msg"],
                    hint="Emit a value of the type the schema declares for this field.",
                )
            )
        return None, issues


# ──────────────────────────────────────────────────────────────────────
# Tier B — physical plausibility
# ──────────────────────────────────────────────────────────────────────


def _aabb(body: Body) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Axis-aligned half-extents of a body, ignoring rotation.

    Deliberately conservative: rotation is not applied, so the box is the
    body's bounding sphere-ish envelope. Good enough to catch a body spawned
    inside the ramp, which is the failure this exists for.
    """
    s = body.shape
    if s.kind == "box" and s.half_extents:
        h = (abs(s.half_extents.x), abs(s.half_extents.y), abs(s.half_extents.z))
    elif s.kind == "sphere" and s.radius:
        r = abs(s.radius)
        h = (r, r, r)
    elif s.kind == "cylinder" and s.radius:
        r = abs(s.radius)
        h = (r, abs(s.height or r * 2) / 2, r)
    else:
        h = (0.0, 0.0, 0.0)
    c = body.position.as_tuple()
    return c, h


def _overlaps(a: Body, b: Body) -> bool:
    (ca, ha), (cb, hb) = _aabb(a), _aabb(b)
    # Shrink by 1% so bodies resting exactly in contact are not flagged.
    return all(abs(ca[i] - cb[i]) < (ha[i] + hb[i]) * 0.99 for i in range(3))


def _check_shape(body: Body, issues: list[SpecIssue]) -> None:
    s, p = body.shape, f"bodies.{body.id}.shape"
    if s.kind == "box":
        if s.half_extents is None:
            issues.append(SpecIssue("B", "shape_missing_dims", p,
                "box shape has no half_extents.",
                "Set half_extents to the box's half-size in metres on each axis."))
        elif min(s.half_extents.as_tuple()) <= 0:
            issues.append(SpecIssue("B", "shape_nonpositive", p,
                f"half_extents {s.half_extents.as_tuple()} must all be > 0.",
                "Half-extents are half-widths in metres; use positive values."))
    elif s.kind in ("sphere", "cylinder"):
        if not s.radius or s.radius <= 0:
            issues.append(SpecIssue("B", "shape_missing_dims", p,
                f"{s.kind} shape needs a positive radius.",
                "Set radius in metres."))
        if s.kind == "cylinder" and (not s.height or s.height <= 0):
            issues.append(SpecIssue("B", "shape_missing_dims", p,
                "cylinder shape needs a positive height.",
                "Set height in metres."))


def _check_body(body: Body, issues: list[SpecIssue]) -> None:
    p = f"bodies.{body.id}"

    if body.type == "dynamic":
        if body.mass_kg is None:
            issues.append(SpecIssue("B", "mass_missing", f"{p}.mass_kg",
                "dynamic body has no mass.",
                "Give every dynamic body a mass in kg."))
        elif body.mass_kg <= 0:
            issues.append(SpecIssue("B", "mass_nonpositive", f"{p}.mass_kg",
                f"mass {body.mass_kg} kg must be > 0.",
                "Use a realistic positive mass, e.g. 1-100 kg."))
        elif body.mass_kg > MAX_MASS_KG:
            issues.append(SpecIssue("B", "mass_implausible", f"{p}.mass_kg",
                f"mass {body.mass_kg} kg exceeds {MAX_MASS_KG:g} kg.",
                "Keep masses in a range a student can reason about."))

    m = body.material
    mp = f"{p}.material"
    if not 0 <= m.mu_s <= MAX_MU:
        issues.append(SpecIssue("B", "friction_out_of_range", f"{mp}.mu_s",
            f"mu_s = {m.mu_s} outside [0, {MAX_MU}].",
            "Static friction coefficients are typically 0.05-1.2."))
    if not 0 <= m.mu_k <= MAX_MU:
        issues.append(SpecIssue("B", "friction_out_of_range", f"{mp}.mu_k",
            f"mu_k = {m.mu_k} outside [0, {MAX_MU}].",
            "Kinetic friction coefficients are typically 0.05-1.0."))
    if m.mu_k > m.mu_s:
        issues.append(SpecIssue("B", "friction_inverted", f"{mp}.mu_k",
            f"mu_k ({m.mu_k}) > mu_s ({m.mu_s}).",
            "Kinetic friction is always <= static friction; lower mu_k."))
    if not 0 <= m.restitution <= 1:
        issues.append(SpecIssue("B", "restitution_out_of_range", f"{mp}.restitution",
            f"restitution = {m.restitution} outside [0, 1].",
            "0 is perfectly inelastic, 1 perfectly elastic; > 1 creates energy."))

    bound = MAX_MOTION_COORD if body.type == "kinematic" and body.motion is not None else MAX_COORD
    if max(abs(v) for v in body.position.as_tuple()) > bound:
        issues.append(SpecIssue("B", "position_out_of_bounds", f"{p}.position",
            f"position {body.position.as_tuple()} is beyond +/-{bound:g} m.",
            "Keep the scene within a few tens of metres of the origin."))

    if body.applied_force is not None:
        fp = f"{p}.applied_force"
        if body.type != "dynamic":
            issues.append(SpecIssue("B", "applied_force_needs_dynamic", fp,
                f"{body.id!r} is {body.type}; only a dynamic body is moved by a force.",
                "Make the body dynamic, or set applied_force to null."))
        size = math.dist((0, 0, 0), body.applied_force.as_tuple())
        if size > MAX_FORCE:
            issues.append(SpecIssue("B", "force_implausible", fp,
                f"applied force of {size:.0f} N exceeds {MAX_FORCE:g} N.",
                "Use forces a student meets in a lab or a textbook problem, e.g. 1-500 N."))

    speed = math.dist((0, 0, 0), body.linear_velocity.as_tuple())
    if speed > MAX_SPEED:
        issues.append(SpecIssue("B", "velocity_implausible", f"{p}.linear_velocity",
            f"initial speed {speed:.1f} m/s exceeds {MAX_SPEED:g} m/s.",
            "Use speeds a student can follow on screen, e.g. 1-40 m/s."))

    _check_shape(body, issues)


def validate_plausibility(spec: SimulationSpec) -> list[SpecIssue]:
    issues: list[SpecIssue] = []
    scene = spec.scene

    ids = [b.id for b in scene.bodies]
    duplicates = {i for i in ids if ids.count(i) > 1}
    for dup in sorted(duplicates):
        issues.append(SpecIssue("B", "duplicate_body_id", f"bodies.{dup}",
            f"body id {dup!r} is used more than once.",
            "Body ids must be unique; controls and readouts address bodies by id."))

    if not scene.bodies:
        issues.append(SpecIssue("B", "no_bodies", "bodies",
            "the scene has no bodies.",
            "Add at least the objects the explanation talks about."))
    if not any(_moves(b) for b in scene.bodies):
        issues.append(SpecIssue("B", "no_dynamic_body", "bodies",
            "no dynamic body — nothing will move.",
            "At least one body must be dynamic, or kinematic with a `motion`."))

    g = math.dist((0, 0, 0), scene.gravity.as_tuple())
    if g > MAX_GRAVITY:
        issues.append(SpecIssue("B", "gravity_implausible", "gravity",
            f"|g| = {g:.2f} m/s^2 exceeds {MAX_GRAVITY:g}.",
            "Earth gravity is 9.81 m/s^2 downward: {x: 0, y: -9.81, z: 0}."))
    elif (
        g < 1e-6
        and any(b.type == "dynamic" for b in scene.bodies)
        and not scene.force_fields
        and not scene.fluid_regions
    ):
        # Only when nothing else is driving the scene. A scene with a force
        # field is *supposed* to have zero uniform gravity — the attraction is
        # the field — and warning here told the model to add surface gravity to
        # an orbit, which is how an orbit request came back as a pendulum. The
        # warning survives for the case it was written for: a scene with no
        # force at all, where nothing moves.
        issues.append(SpecIssue("B", "gravity_zero", "gravity",
            "gravity is zero and no force field acts.",
            "Nothing accelerates this scene. Use y = -9.81 for surface gravity, "
            "or declare a force_field for an orbit.",
            severity="warning"))

    for body in scene.bodies:
        _check_body(body, issues)

    # Bodies spawned inside each other explode on the first physics step.
    #
    # Jointed pairs are exempt. A joint states that the two bodies are attached,
    # and a hinge in particular puts them in contact by construction: an arm
    # pivoted at a bracket meets it at the pivot. Flagging that sends a correct
    # pendulum back for repair, and the only way to satisfy the complaint is to
    # move the arm off the hinge it swings on.
    jointed = {frozenset((j.body_a, j.body_b)) for j in scene.joints}
    for i, a in enumerate(scene.bodies):
        for b in scene.bodies[i + 1:]:
            if a.type == "fixed" and b.type == "fixed":
                continue
            if frozenset((a.id, b.id)) in jointed:
                continue
            if _overlaps(a, b):
                issues.append(SpecIssue("B", "bodies_interpenetrate", f"bodies.{a.id}",
                    f"{a.id!r} and {b.id!r} overlap at t=0.",
                    f"Move {b.id!r} clear of {a.id!r}; overlapping bodies are "
                    "ejected violently on the first step."))

    if scene.ground:
        for body in scene.bodies:
            _, half = _aabb(body)
            if body.position.y + half[1] < -0.01:
                issues.append(SpecIssue("B", "body_below_ground", f"bodies.{body.id}.position",
                    f"{body.id!r} starts entirely below the ground plane (y = 0).",
                    "Raise its y so the body sits on or above the floor."))

    for joint in scene.joints:
        for side, ref in (("body_a", joint.body_a), ("body_b", joint.body_b)):
            if scene.body(ref) is None:
                issues.append(SpecIssue("B", "joint_dangling", f"joints.{side}",
                    f"joint references unknown body {ref!r}.",
                    f"Use one of the declared body ids: {ids}."))
        if joint.kind == "spring":
            if not joint.stiffness or joint.stiffness <= 0:
                issues.append(SpecIssue("B", "spring_stiffness_invalid", "joints.stiffness",
                    "spring joint needs a positive stiffness k (N/m).",
                    "Typical classroom values are 10-500 N/m."))
            if joint.rest_length is None or joint.rest_length < 0:
                issues.append(SpecIssue("B", "spring_rest_length_invalid", "joints.rest_length",
                    "spring joint needs a non-negative rest_length (m).",
                    "Set the spring's natural length in metres."))
            issues.extend(_check_spring_axis(spec, joint))
        elif joint.kind == "revolute":
            if joint.axis in ("free", None):
                issues.append(SpecIssue("B", "revolute_axis_missing",
                    f"joints.{joint.id}.axis",
                    "a revolute joint needs the axis it hinges about.",
                    "Use 'z' for a hinge that swings in the plane facing the "
                    "camera, which is what a pendulum or lever needs. A hinge "
                    "on 'y' spins flat and looks motionless."))
        else:
            # The schema accepts three joint kinds and the renderer implements
            # two. A `fixed` joint is still dropped without complaint, and a
            # scene relying on one validates, renders, and then falls apart —
            # its bodies unconstrained, in free fall. Silent wrongness is worse
            # than a refusal: rejecting here sends the scene back for repair,
            # and an exhausted repair budget answers in prose rather than with
            # physics that is simply false.
            issues.append(SpecIssue("B", "joint_kind_unsupported",
                f"joints.{joint.id}.kind",
                f"joint kind {joint.kind!r} is declared but not simulated.",
                "Only 'spring' and 'revolute' joints are rendered. A 'fixed' "
                "joint is ignored, leaving both bodies to fall freely. Use a "
                "'revolute' joint for a hinged connection, a 'spring' joint for "
                "an elastic one, or merge the two bodies into one."))

    issues.extend(_validate_force_fields(spec))
    issues.extend(_validate_orbit_controls(spec))
    issues.extend(_validate_fluid_regions(spec))
    issues.extend(_validate_swing_paths(spec))
    issues.extend(_validate_placements(spec))
    issues.extend(_validate_bindings(spec))
    return issues


# Tilt below this is treated as a horizontal surface, where seating is easy to
# get right by hand and the derived-placement rules need not apply.
_TILT_EPSILON_DEG = 1.0
#: How far above a tilted surface a body may sit before it looks like a
#: hand-computed placement that should have been a `rests_on` instead.
_SEATING_BAND_M = 1.0


def _check_spring_axis(spec: SimulationSpec, joint) -> list[SpecIssue]:
    """A spring must act along one direction, and say which.

    Left to itself the model bolts the spring to the middle of a wall and the
    middle of a block at a different height, producing a spring hanging at an
    angle. It stretches and swings rather than only stretching, so the motion
    is not the one-dimensional SHM the scene claims to show and the period
    departs from 2*pi*sqrt(m/k).

    Declaring `axis` makes `seat_bodies` align the anchors, so the geometry is
    right by construction. The check here is that the declaration was made at
    all — `free` is available for a genuinely inclined spring, but it has to be
    chosen deliberately.
    """
    issues: list[SpecIssue] = []
    p = f"joints.{joint.id}"

    if joint.axis is None:
        issues.append(SpecIssue("B", "spring_axis_missing", f"{p}.axis",
            "spring joint does not declare which axis it acts along.",
            "Set axis to 'x' or 'z' for a horizontal spring, 'y' for a vertical "
            "one, and the anchors are aligned for you. Use 'free' only if an "
            "inclined spring is what the student asked for."))
        return issues

    if joint.axis == "free":
        return issues

    by_id = {b.id: b for b in spec.scene.bodies}
    ends = spring_endpoints(joint, by_id)
    if ends is None:
        return issues  # dangling body, already reported

    # Anchors are aligned by `seat_bodies`, so a residual here means the joint
    # was never seated — worth catching, since it would render crooked.
    index = {"x": 0, "y": 1, "z": 2}[joint.axis]
    off_axis = math.dist(
        [0.0, 0.0],
        [ends[1][i] - ends[0][i] for i in range(3) if i != index],
    )
    if off_axis > 1e-6:
        issues.append(SpecIssue("B", "spring_off_axis", p,
            f"spring declares axis {joint.axis!r} but its endpoints are "
            f"{off_axis:.3f} m apart across it.",
            "Align the two attachment points on the other two axes so the "
            "spring can only stretch and compress."))

    # A derived anchor that lands outside its body is a spring bolted to air.
    for side, body_id, anchor in (
        ("anchor_a", joint.body_a, joint.anchor_a),
        ("anchor_b", joint.body_b, joint.anchor_b),
    ):
        body = by_id.get(body_id)
        if body is None or anchor is None:
            continue
        half = half_extents(body.shape)
        if any(abs(v) > h + 0.01 for v, h in zip(anchor.as_tuple(), half)):
            issues.append(SpecIssue("B", "spring_anchor_outside_body", f"{p}.{side}",
                f"the attachment point is outside {body_id!r} "
                f"(offset {anchor.as_tuple()}, half-extents {half}).",
                f"Make {body_id!r} big enough to reach the attachment point, or "
                "move the bodies so the spring lines up within them.",
                severity="warning"))

    return issues


def _validate_placements(spec: SimulationSpec) -> list[SpecIssue]:
    """The `rests_on` / `pivot` relationships, and the placements that skipped them.

    Two distinct failures live here. One is a malformed relationship — a support
    that does not exist, or a cycle. The other, and the more common by far, is a
    body seated on a tilted surface by world coordinates the model worked out
    itself; that is arithmetic it gets wrong, and it goes wrong again the moment
    a slider changes the angle. Both are reported so the repair loop can act.
    """
    issues: list[SpecIssue] = []
    scene = spec.scene
    ids = [b.id for b in scene.bodies]

    for body in scene.bodies:
        p = f"bodies.{body.id}"

        if body.pivot is not None:
            if max(abs(v) for v in body.pivot.corner.as_tuple()) > 1.0:
                issues.append(SpecIssue("B", "pivot_corner_out_of_range", f"{p}.pivot.corner",
                    f"corner {body.pivot.corner.as_tuple()} is outside [-1, 1].",
                    "The corner is in half-extent units, so every component is "
                    "between -1 and 1; {x: 1, y: -1, z: 0} is the +x end underside."))
            if body.shape.kind != "box":
                issues.append(SpecIssue("B", "pivot_on_non_box", f"{p}.pivot",
                    f"pivot declared on a {body.shape.kind}, which has no corners.",
                    "Pivots are for slab-shaped supports such as ramps; drop it here."))

        support_ref = body.rests_on
        if support_ref is None:
            continue

        if support_ref.body == body.id:
            issues.append(SpecIssue("B", "rests_on_self", f"{p}.rests_on.body",
                f"{body.id!r} rests on itself.",
                "Point rests_on at the surface underneath, not at this body."))
            continue

        support = scene.body(support_ref.body)
        if support is None:
            issues.append(SpecIssue("B", "rests_on_unknown", f"{p}.rests_on.body",
                f"rests_on names unknown body {support_ref.body!r}.",
                f"Use one of the declared body ids: {ids}."))
            continue

        if support.shape.kind == "plane":
            issues.append(SpecIssue("B", "rests_on_plane", f"{p}.rests_on.body",
                f"{support.id!r} is a plane, which has no thickness to seat against.",
                "Model a supporting surface as a thin box so its top face is "
                "well defined."))
            continue

        support_hx, _, support_hz = half_extents(support.shape)
        body_hx, _, body_hz = half_extents(body.shape)
        if abs(support_ref.along) + body_hx > support_hx + 0.01:
            issues.append(SpecIssue("B", "rests_on_overhang", f"{p}.rests_on.along",
                f"along = {support_ref.along} m puts {body.id!r} over the end of "
                f"{support.id!r} (half-length {support_hx} m).",
                f"Keep |along| below {max(support_hx - body_hx, 0.0):.2f} m so the "
                "body starts fully supported."))
        if abs(support_ref.lateral) + body_hz > support_hz + 0.01:
            issues.append(SpecIssue("B", "rests_on_overhang", f"{p}.rests_on.lateral",
                f"lateral = {support_ref.lateral} m puts {body.id!r} over the side "
                f"of {support.id!r} (half-width {support_hz} m).",
                "Reduce lateral, or widen the support."))
        if support_ref.gap < 0:
            issues.append(SpecIssue("B", "rests_on_negative_gap", f"{p}.rests_on.gap",
                f"gap = {support_ref.gap} m places the body inside the surface.",
                "gap is clearance above the surface; use 0 for resting contact."))

    _, unresolvable = support_order(scene.bodies)
    cyclic = sorted(b.id for b in unresolvable if scene.body(b.rests_on.body) is not None)  # type: ignore[union-attr]
    if cyclic:
        issues.append(SpecIssue("B", "rests_on_cycle", f"bodies.{cyclic[0]}.rests_on",
            f"rests_on forms a cycle among {cyclic}.",
            "Something has to be standing on the ground; break the loop by giving "
            "one of these an absolute position instead."))

    issues.extend(_check_unseated(spec))
    return issues


def _check_unseated(spec: SimulationSpec) -> list[SpecIssue]:
    """Catch a body placed on a tilted surface without declaring `rests_on`.

    The signature is a body whose centre projects inside a tilted support's
    footprint at roughly surface height, but not at exactly the height contact
    requires. Below it, the body is inside the slab and gets ejected through the
    underside on the first step — which is what a student sees as the box
    falling out from under the ramp. Above it, the body drops onto the surface
    from wherever the arithmetic landed.
    """
    issues: list[SpecIssue] = []
    scene = spec.scene

    supports = [
        b for b in scene.bodies
        if b.type in ("fixed", "kinematic")
        and b.shape.kind == "box"
        and max(abs(v) for v in b.rotation_deg.as_tuple()) > _TILT_EPSILON_DEG
    ]
    if not supports:
        return issues

    for body in scene.bodies:
        if body.type != "dynamic" or body.rests_on is not None:
            continue
        for support in supports:
            lx, ly, lz = local_coordinates(body, support)
            support_hx, support_hy, support_hz = half_extents(support.shape)
            body_hx, body_hy, body_hz = half_extents(body.shape)

            if abs(lx) > support_hx + body_hx or abs(lz) > support_hz + body_hz:
                continue
            seated = support_hy + body_hy
            if not -support_hy < ly < seated + _SEATING_BAND_M:
                continue
            if abs(ly - seated) <= 0.02:
                continue  # correctly seated by hand; the arithmetic happens to work

            verb = (
                "is inside the surface and will be ejected through the underside"
                if ly < seated
                else "floats above the surface"
            )
            issues.append(SpecIssue("B", "unseated_body", f"bodies.{body.id}.position",
                f"{body.id!r} {verb} of {support.id!r} — its centre is "
                f"{ly:.3f} m along the surface normal, and resting contact is at "
                f"{seated:.3f} m.",
                f"Do not compute this position. Set "
                f'"rests_on": {{"body": "{support.id}", "along": {lx:.2f}, '
                f'"lateral": {lz:.2f}, "gap": 0}} and the renderer seats the body '
                f"on the surface at whatever angle {support.id!r} is turned to."))
            break

    return issues


def _derived_field(spec: SimulationSpec, bind: str) -> str | None:
    """Name the relationship that overwrites `bind`, or None if nothing does.

    A slider wired to a field `seat_bodies` recomputes is the quietest possible
    failure: it renders, it moves, and nothing happens. Tier B is the only place
    it can be caught, because by render time the write has already been undone.
    """
    parts = [p for p in bind.split(".") if p]
    if len(parts) < 3 or parts[0] != "bodies":
        return None
    body = spec.scene.body(parts[1])
    if body is None:
        return None
    if body.rests_on is not None and parts[2] in ("position", "rotation_deg"):
        return f"{body.id!r} rests on {body.rests_on.body!r}"
    if body.pivot is not None and parts[2] == "position":
        return f"{body.id!r} is positioned by its pivot"
    return None


def law_entries(spec: SimulationSpec) -> list[tuple[str, Any]]:
    """Every declared law with the path its issues are reported under:
    `expected_physics` for the main one, `more_physics[i]` for the others."""
    out: list[tuple[str, Any]] = []
    if spec.expected_physics is not None:
        out.append(("expected_physics", spec.expected_physics))
    out.extend((f"more_physics[{i}]", ep) for i, ep in enumerate(spec.more_physics))
    return out


#: Laws about a system of bodies rather than parameters: they take `bodies`.
SYSTEM_LAWS = ("energy_conservation", "momentum_total")
#: Laws about a motion given in advance (`Body.motion`): they name one body.
MOTION_LAWS = {"path_motion": "path", "uniform_acceleration": "uniform"}


def _law_param_issues(spec: SimulationSpec, ep, where: str) -> list[SpecIssue]:
    """Tier B for one declared law: its parameters and bodies resolve."""
    issues: list[SpecIssue] = []
    scene = spec.scene
    params = ep.params_map()
    required = analytic.REQUIRED_PARAMS.get(ep.law, ())
    for name in required:
        if name not in params:
            issues.append(SpecIssue("B", "law_param_missing", f"{where}.params.{name}",
                f"law {ep.law!r} requires parameter {name!r}.",
                f"Map every one of {list(required)} to a dotted path."))
    for body_id in ep.bodies:
        body = scene.body(body_id)
        if body is None:
            issues.append(SpecIssue("B", "law_body_unknown", f"{where}.bodies",
                f"{ep.law!r} names unknown body {body_id!r}.",
                f"Use one of: {[b.id for b in scene.bodies]}."))
    if ep.law in MOTION_LAWS:
        kind = MOTION_LAWS[ep.law]
        matching = [b for b in (scene.body(i) for i in ep.bodies)
                    if b is not None and b.motion is not None and b.motion.kind == kind]
        if len(ep.bodies) != 1 or len(matching) != 1:
            issues.append(SpecIssue("B", "law_motion_missing", f"{where}.bodies",
                f"{ep.law!r} is about one body moving with a `{kind}` motion; "
                f"`bodies` lists {ep.bodies}.",
                f"Name the one kinematic body whose `motion.kind` is {kind!r}."))
    if ep.law in SYSTEM_LAWS and not any(
        (b := scene.body(i)) is not None and b.type == "dynamic" for i in ep.bodies
    ):
        issues.append(SpecIssue("B", "law_bodies_missing", f"{where}.bodies",
            f"{ep.law!r} is about a system of bodies, and names no moving one.",
            "List the dynamic bodies whose total is conserved."))
    for name, path in params.items():
        stored = size_alias(path)
        if stored is not None:
            # A full size is twice the stored half-extent: a pendulum law
            # reading it would compute with twice the arm's real length.
            issues.append(SpecIssue("B", "law_param_full_size",
                f"{where}.params.{name}",
                f"{path!r} is a full size, made for controls; a law reads the "
                "stored field.",
                f"Point the parameter at {stored!r}."))
            continue
        launch = velocity_alias(path)
        if launch is not None:
            issues.append(SpecIssue("B", "law_param_launch_alias",
                f"{where}.params.{name}",
                f"{path!r} is a launch speed or angle, made for controls; a law "
                "reads the stored velocity components.",
                f"Point the parameter at {launch[0]}.x or {launch[0]}.y."))
            continue
        try:
            value = resolve_path(scene, path)
        except PathError as exc:
            issues.append(SpecIssue("B", "law_param_unresolved",
                f"{where}.params.{name}", str(exc),
                "Point the parameter at a field that exists in the scene."))
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            issues.append(SpecIssue("B", "law_param_not_numeric",
                f"{where}.params.{name}",
                f"{path!r} resolves to {type(value).__name__}, not a number.",
                "Law parameters must resolve to numbers."))
    if not 0 < ep.tolerance <= 0.5:
        issues.append(SpecIssue("B", "tolerance_implausible", f"{where}.tolerance",
            f"tolerance {ep.tolerance} outside (0, 0.5].",
            "Use a relative tolerance such as 0.05 (5%)."))
    return issues


def _validate_bindings(spec: SimulationSpec) -> list[SpecIssue]:
    """Every control and law parameter must address a real numeric field.

    This is the check the dotted-path design exists to make possible: a
    hallucinated binding is caught here instead of shipping as a dead slider.
    """
    issues: list[SpecIssue] = []
    scene = spec.scene

    if not spec.controls:
        issues.append(SpecIssue("B", "no_controls", "controls",
            "the simulation exposes no controls.",
            "Expose the parameters the learner asked about as sliders, e.g. "
            "ramp angle, mass, launch speed."))

    seen: set[str] = set()
    for idx, control in enumerate(spec.controls):
        p = f"controls[{idx}].bind"
        if control.bind in seen:
            issues.append(SpecIssue("B", "duplicate_control", p,
                f"two controls bind to {control.bind!r}.",
                "Bind each control to a different field."))
        seen.add(control.bind)

        derived = _derived_field(spec, control.bind)
        if derived is not None:
            issues.append(SpecIssue("B", "bind_to_derived_field", p,
                f"{control.bind!r} is computed by the renderer, so writing to it "
                f"does nothing ({derived}).",
                "Bind the control to the field the placement is derived *from* — "
                "for a box on a ramp that is the ramp's rotation_deg.z."))

        try:
            value = resolve_path(scene, control.bind)
        except PathError as exc:
            issues.append(SpecIssue("B", "bind_unresolved", p,
                str(exc),
                "Bind to a path that exists in this scene, e.g. "
                "'bodies.<id>.rotation_deg.z' or 'bodies.<id>.mass_kg'."))
            continue

        if control.options:
            if not isinstance(value, str):
                issues.append(SpecIssue("B", "bind_type_mismatch", p,
                    f"{control.bind!r} is {type(value).__name__}, but the control "
                    "declares string options.",
                    "Use options only for string-valued fields such as material.name."))
        elif not isinstance(value, (int, float)) or isinstance(value, bool):
            issues.append(SpecIssue("B", "bind_not_numeric", p,
                f"{control.bind!r} resolves to {type(value).__name__}, not a number.",
                "Sliders must bind to a numeric field."))
        else:
            lo, hi = control.min, control.max
            if lo is not None and hi is not None and lo >= hi:
                issues.append(SpecIssue("B", "control_range_invalid", f"controls[{idx}]",
                    f"min ({lo}) >= max ({hi}).",
                    "Give the slider an increasing range."))
            # Rounding slack, a thousandth of the range: a launch of
            # (9.6593, 2.5882) m/s reads 10.00004 m/s on a speed slider ending
            # at 10, and refusing it cost a repair that broke the scene and a
            # rebuild to restore it.
            elif lo is not None and hi is not None and not (
                lo - 1e-3 * (hi - lo) <= float(value) <= hi + 1e-3 * (hi - lo)
            ):
                issues.append(SpecIssue("B", "control_value_outside_range", f"controls[{idx}]",
                    f"current value {value} is outside [{lo}, {hi}].",
                    "Widen the slider range or move the scene value inside it."))

    for idx, readout in enumerate(spec.readouts):
        if readout.body and scene.body(readout.body) is None:
            issues.append(SpecIssue("B", "readout_unknown_body", f"readouts[{idx}].body",
                f"readout references unknown body {readout.body!r}.",
                f"Use one of: {[b.id for b in scene.bodies]}."))
            continue
        issues.extend(_readout_moment_issues(spec, idx, readout))
        if readout.quantity in ("separation", "relative_speed"):
            if not readout.body or not readout.other or scene.body(readout.other) is None:
                issues.append(SpecIssue("B", "readout_needs_other", f"readouts[{idx}].other",
                    f"{readout.quantity!r} is measured between two bodies; `other` is "
                    f"{readout.other!r}.",
                    "Set `body` and `other` to the two bodies."))
        if readout.quantity in ("path_length", "heading_deg") and not readout.body:
            issues.append(SpecIssue("B", "readout_needs_body", f"readouts[{idx}].body",
                f"{readout.quantity!r} is measured on one body.", "Set `body`."))

    issues.extend(_motion_issues(spec))

    if spec.stop_after_s is not None and not 0 < spec.stop_after_s <= MAX_STOP_S:
        issues.append(SpecIssue("B", "stop_time_invalid", "stop_after_s",
            f"stop_after_s = {spec.stop_after_s:g} s is outside (0, {MAX_STOP_S:g}] s.",
            "Set it to the run time the request names, or null when it names none."))

    if not spec.laws():
        issues.append(SpecIssue("B", "no_expected_physics", "expected_physics",
            "the spec declares no expected_physics block.",
            "State the governing law and its parameters so the result can be "
            "checked against theory.",
            severity="warning"))
    seen: set[str] = set()
    for where, ep in law_entries(spec):
        issues.extend(_law_param_issues(spec, ep, where))
        key = f"{ep.law}|{sorted(ep.params_map().items())}|{sorted(ep.bodies)}"
        if key in seen:
            issues.append(SpecIssue("B", "law_duplicated", where,
                f"{ep.law!r} is declared twice with the same parameters.",
                "Declare each law once; a second copy checks nothing new.",
                severity="warning"))
        seen.add(key)

    return issues


def _moves(body) -> bool:
    """Whether a body moves: a dynamic one under forces, or a kinematic one
    following a given motion."""
    return body.type == "dynamic" or (body.type == "kinematic" and body.motion is not None)


def _motion_issues(spec: SimulationSpec) -> list[SpecIssue]:
    """A motion given in advance must be complete, and on a body that can follow it."""
    issues: list[SpecIssue] = []
    for body in spec.scene.bodies:
        m = body.motion
        where = f"bodies.{body.id}.motion"
        if m is None:
            continue
        if body.type != "kinematic":
            issues.append(SpecIssue("B", "motion_needs_kinematic", where,
                f"{body.id!r} is {body.type}; only a kinematic body follows a given motion.",
                "Make it `type: \"kinematic\"`, or drop `motion` and let forces move it."))
        if body.rests_on is not None or body.pivot is not None:
            issues.append(SpecIssue("B", "motion_with_placement", where,
                f"{body.id!r} has both a motion and a `rests_on`/`pivot` placement.",
                "A body that follows a given motion is placed by `position` alone."))
        if m.kind == "path":
            if not m.legs or all(abs(l.x) + abs(l.y) + abs(l.z) == 0 for l in m.legs):
                issues.append(SpecIssue("B", "path_without_legs", f"{where}.legs",
                    "a path motion has no legs to walk.",
                    "List each leg as a displacement {x, y, z} from where the last one ended."))
            if not m.speed or m.speed <= 0:
                issues.append(SpecIssue("B", "path_without_speed", f"{where}.speed",
                    "a path motion needs a positive speed.",
                    "Set `speed` in m/s; for geometry only, pick one that walks the route in a few seconds."))
        else:
            a = m.acceleration
            if a is None:
                issues.append(SpecIssue("B", "uniform_without_acceleration", f"{where}.acceleration",
                    "a uniform motion needs an acceleration (zero for constant velocity).",
                    "Set `acceleration` to {x, y, z} in m/s²."))
            elif m.stop_at_rest:
                v = body.linear_velocity
                aa = math.sqrt(a.x**2 + a.y**2 + a.z**2)
                vv = math.sqrt(v.x**2 + v.y**2 + v.z**2)
                cos = (a.x * v.x + a.y * v.y + a.z * v.z) / (aa * vv) if aa and vv else 0.0
                if cos > -0.999:
                    issues.append(SpecIssue("B", "stop_needs_opposed_acceleration", where,
                        "`stop_at_rest` is set, but the acceleration does not point against "
                        "the velocity, so the body never comes to rest.",
                        "Point the acceleration straight against `linear_velocity`, or drop `stop_at_rest`."))
    return issues


def _motion_prediction(spec: SimulationSpec, ep, where: str) -> tuple[list[SpecIssue], analytic.Prediction | None]:
    """The prediction of a motion law, from the body's motion (`simchat.physics.motion`)."""
    body = spec.scene.body(ep.bodies[0]) if len(ep.bodies) == 1 else None
    if body is None or body.motion is None:
        return [], None  # tier B reported it
    if ep.law == "path_motion":
        values = motion_physics.path_values(body.motion)
    else:
        values = motion_physics.uniform_values(body.motion, body.linear_velocity)
    return [], analytic.predict(ep.law, values)


# ──────────────────────────────────────────────────────────────────────
# Tier C — analytic agreement
# ──────────────────────────────────────────────────────────────────────


def _spring_damping(spec: SimulationSpec, stiffness_path: str | None) -> float:
    """The damping coefficient of the joint the `shm_period` law reads.

    `expected_physics` binds `stiffness` to `joints.<id>.stiffness`, so the
    joint is named by that path; damping is a sibling field on it and never a
    declared law parameter. Mirrors `jointDamping` in `frontend/src/sim/
    analytic.ts` --- the two predictions must agree or a spec passes validation
    and then fails measurement.
    """
    if not stiffness_path:
        return 0.0
    parts = stiffness_path.split(".")
    if len(parts) < 2 or parts[0] != "joints":
        return 0.0
    joint = next((j for j in spec.scene.joints if j.id == parts[1]), None)
    return float(joint.damping) if joint and joint.damping else 0.0


def _depth_extent(body: Body) -> float:
    """Half-extent along z, with the body's rotation applied.

    `_aabb` ignores rotation on purpose — conservative for the overlap checks it
    was written for — but wrong here. An axle is a cylinder laid along z by a
    90 deg rotation, and measured unrotated it looks short in exactly the
    direction being tested, so a correct bearing reads as a gap.
    """
    h = half_extents(body.shape)
    m = rotation_matrix(body.rotation_deg)
    return sum(abs(m[2][j]) * h[j] for j in range(3))


#: How far from perpendicular a launch may be before the closed-form orbit
#: stops describing it. `orbit()` treats `r0` as an apsis, which is only true
#: for a perpendicular launch.
_ORBIT_PERPENDICULAR_TOL_DEG = 10.0


def _field_targets(spec: SimulationSpec, field) -> list[Body]:
    """Every body this field pulls, whether or not it is their dominant one.

    A field that merely perturbs — the star's pull on a moon — is still doing
    real work, so "affects nothing" has to be judged against superposition and
    not against which orbit a body is counted as being in.
    """
    return [b for b in spec.scene.bodies if field in spec.scene.fields_for(b.id)]


def _orbit_state(spec: SimulationSpec, field) -> tuple[Body, float, float, float] | None:
    """The body orbiting *in* this field, with its radius, speed and launch
    angle measured **relative to the source**.

    Relative, because the source need not be at rest. A moon's absolute speed
    is dominated by the planet carrying it around the star — 2.95 m/s in a
    scene where its orbit about the planet is 0.95 m/s — so an absolute reading
    describes an orbit nobody is in, and the closed form built on it predicts a
    period three times too short.

    Returns `None` when no body counts this field as its dominant one.
    """
    source = spec.scene.body(field.source)
    if source is None:
        return None
    for body in spec.scene.bodies:
        if spec.scene.field_for(body.id) is not field:
            continue
        rx = body.position.x - source.position.x
        ry = body.position.y - source.position.y
        rz = body.position.z - source.position.z
        vx = body.linear_velocity.x - source.linear_velocity.x
        vy = body.linear_velocity.y - source.linear_velocity.y
        vz = body.linear_velocity.z - source.linear_velocity.z
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        v = math.sqrt(vx * vx + vy * vy + vz * vz)
        if r <= 0 or v <= 0:
            return body, r, v, 90.0
        dot = rx * vx + ry * vy + rz * vz
        angle = math.degrees(math.acos(max(-1.0, min(1.0, dot / (r * v)))))
        return body, r, v, angle
    return None


#: Fraction of the Hill radius a prograde satellite actually stays bound within.
#
# The Hill radius is where the two attractions balance, not where orbits
# survive: a prograde satellite is stripped well inside it. Measured over 42
# planet orbits with a double-precision integrator, 0.45 is lost, 0.50 survives
# only as a chaotic wobble of +/-59%, and 0.30 holds steady at +/-6%. The
# boundary sits near 0.40 and is ragged either side of it, as chaotic boundaries
# are, so the bound is set below it rather than on it.
#
# The first version of this constant was 0.5, and a generated scene at 0.464
# passed and then lost its moon after about a minute — which is what sent
# someone back to measure properly.
_HILL_STABLE_FRACTION = 0.35


def _hill_radius(spec: SimulationSpec, field) -> float | None:
    """How far a satellite can orbit a *moving* source before it is stripped.

    A planet that is itself in orbit only holds what is inside its Hill sphere,
    `a * (mu_planet / 3 mu_star)^(1/3)`, and in practice only inside about a third
    of that. Outside it the star wins the tug of war, the moon is pulled away
    within an orbit or two, and the scene stops being the nested system it
    claims to be — while rendering perfectly.

    Returns the *usable* radius, already scaled by `_HILL_STABLE_FRACTION`.
    `None` when the source is not itself orbiting, where nothing competes.
    """
    source = spec.scene.body(field.source)
    if source is None or source.type != "dynamic":
        return None
    outer = spec.scene.field_for(source.id)
    if outer is None or outer.mu <= 0 or field.mu <= 0:
        return None
    outer_source = spec.scene.body(outer.source)
    if outer_source is None:
        return None
    a = math.dist(
        (source.position.x, source.position.y, source.position.z),
        (outer_source.position.x, outer_source.position.y, outer_source.position.z),
    )
    if a <= 0:
        return None
    return _HILL_STABLE_FRACTION * a * (field.mu / (3.0 * outer.mu)) ** (1.0 / 3.0)


#: Densities outside this range are not materials anybody floats things in.
#
# The floor is not the density of the lightest solid but of the lightest
# *object*: the schema models bodies as solid, so a hollow one is given its
# average density, and a hull enclosing air still averages well above this.
# Expanded polystyrene is 15-30 kg/m^3 and air itself is 1.2, so anything under
# 20 is a mass someone wrote without meaning it.
MIN_DENSITY = 20.0
MAX_DENSITY = 25000.0


def _validate_fluid_regions(spec: SimulationSpec) -> list[SpecIssue]:
    """A fluid has to be somewhere, have a density, and have gravity to work
    against.

    The failure worth catching here is a scale error rather than a broken
    reference. Buoyancy is the first thing in the schema that cares about
    *density*, and every other scenario has been free to give a half-metre box
    a mass of 2 kg — an implied 16 kg/m^3, lighter than balsa, and harmless
    until the moment whether it floats depends on it. A block whose density is
    accidental will float or sink for reasons the explanation cannot justify,
    and the scene looks perfectly fine either way.
    """
    issues: list[SpecIssue] = []
    scene = spec.scene
    if not scene.fluid_regions:
        return issues

    ids = [r.id for r in scene.fluid_regions]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        issues.append(SpecIssue("B", "duplicate_fluid_region_id", f"fluid_regions.{dup}",
            f"fluid region id {dup!r} is used more than once.",
            "Region ids must be unique; controls address them by id."))

    g = math.dist((0, 0, 0), scene.gravity.as_tuple())
    if g < 1e-6:
        issues.append(SpecIssue("B", "fluid_without_gravity", "gravity",
            "the scene has a fluid but no gravity, so nothing floats.",
            "Buoyancy is the weight of the displaced fluid: with g = 0 there is "
            "no weight to displace and no upthrust. Use y = -9.81."))

    for region in scene.fluid_regions:
        path = f"fluid_regions.{region.id}"
        if not MIN_DENSITY <= region.density <= MAX_DENSITY:
            issues.append(SpecIssue("B", "fluid_density_implausible", f"{path}.density",
                f"density {region.density:g} kg/m^3 is outside "
                f"[{MIN_DENSITY:g}, {MAX_DENSITY:g}].",
                "Use a real fluid density in kg/m^3: water 1000, seawater 1025, "
                "oil 900, glycerine 1260."))
        for axis in ("x", "y", "z"):
            if getattr(region.half_extents, axis) <= 0:
                issues.append(SpecIssue("B", "fluid_region_empty", f"{path}.half_extents",
                    f"half_extents.{axis} is not positive, so the region holds "
                    "no fluid.",
                    "Give the region a real extent in every axis; its top face "
                    "is the free surface."))

        surface = region.center.y + region.half_extents.y
        floor = region.center.y - region.half_extents.y
        if scene.ground and floor < -0.01:
            issues.append(SpecIssue("B", "fluid_below_the_ground", f"{path}.center",
                f"the region's floor is at y = {floor:.2f}, below the ground "
                "plane at y = 0.",
                "Sit the fluid on the floor: centre it at half its own height, "
                "so `center.y == half_extents.y`.",
                severity="warning"))

        # Over the region at the start, or thrown or dropped into it: a stone
        # launched from a roof into a pool is in the water's footprint only
        # once it lands, and asking for it to start there bent two scenes.
        wet = [
            b for b in scene.bodies
            if b.type == "dynamic" and scene.fluid_reached(b.id) is region
        ]
        if not wet:
            issues.append(SpecIssue("B", "fluid_region_holds_nothing", f"{path}.center",
                f"no dynamic body sits over fluid region {region.id!r} or is "
                "launched into it.",
                "Place the bodies that are meant to float or sink within the "
                "region's x/z footprint, or launch them so they come down into "
                "it — a body that never enters it never touches the fluid."))

        for body in wet:
            issues.extend(_leaves_the_fluid(scene, body, region, path))

        for body in wet:
            volume = shape_volume(body.shape)
            if body.mass_kg is None or volume <= 0:
                continue
            density = body.mass_kg / volume
            if not MIN_DENSITY <= density <= MAX_DENSITY:
                issues.append(SpecIssue("B", "body_density_implausible",
                    f"bodies.{body.id}.mass_kg",
                    f"{body.id!r} is {body.mass_kg:g} kg in {volume:.4g} m^3, an "
                    f"implied density of {density:.1f} kg/m^3.",
                    f"In a fluid scene the mass *is* the physics — it decides "
                    f"whether the body floats. Set it from a real density times "
                    f"the volume: oak 700, ice 917, water 1000, aluminium 2700, "
                    f"steel 7850 kg/m^3. For this shape that is "
                    f"{700 * volume:.1f} kg of oak or {7850 * volume:.1f} kg of steel. "
                    f"A hollow body is modelled as solid, so give it the average "
                    f"density of the whole thing including the air inside."))
            elif body.position.y - half_extents(body.shape)[1] > surface + 0.01:
                issues.append(SpecIssue("B", "body_starts_above_the_fluid",
                    f"bodies.{body.id}.position",
                    f"{body.id!r} starts entirely above the surface at "
                    f"y = {surface:.2f}, so it falls in before anything is shown.",
                    "Start it at or just below the surface. Dropping it in is "
                    "fine if that is the point, but a long fall means the first "
                    "seconds of the scene are not about buoyancy.",
                    severity="warning"))

    return issues


def _validate_force_fields(spec: SimulationSpec) -> list[SpecIssue]:
    """An inverse-square attraction has to be pointed at something real, and
    has to be the only thing pulling on what it moves.

    The failure this exists to catch is not a broken orbit but a *silently
    superposed* one: a scene that declares a central force and leaves surface
    gravity switched on is neither an orbit nor a fall, and it renders without
    complaint. The closed form in `analytic.orbit` describes the central force
    alone, so the readouts would then be compared against a law the scene is
    not obeying.
    """
    issues: list[SpecIssue] = []
    scene = spec.scene
    if not scene.force_fields:
        return issues

    ids = [f.id for f in scene.force_fields]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        issues.append(SpecIssue("B", "duplicate_force_field_id", f"force_fields.{dup}",
            f"force field id {dup!r} is used more than once.",
            "Field ids must be unique; controls address them by id."))

    body_ids = [b.id for b in scene.bodies]
    for field in scene.force_fields:
        path = f"force_fields.{field.id}"
        source = scene.body(field.source)

        if source is None:
            issues.append(SpecIssue("B", "force_field_source_unknown", f"{path}.source",
                f"force field points at unknown body {field.source!r}.",
                f"Use one of the declared body ids: {body_ids}."))
            continue

        # A moving centre is allowed, and is what a nested system needs: the
        # renderer reads the source's position every step, so a moon tracks a
        # planet that is itself in orbit. Requiring `fixed` here rejected a
        # correct Sun-Earth-Moon spec outright and sent the model back with a
        # fixed Earth and no solar orbit at all — the same shape of mistake as
        # telling an orbit to restore surface gravity.
        #
        # What a moving centre does cost is Newton's third law: the force is
        # applied to the satellite and not back onto the source, so the source
        # is a fixed-mass attractor rather than a full n-body participant. That
        # is the standard restricted approximation and it holds while the
        # satellite is much the lighter of the two.
        if source.type == "dynamic" and source.mass_kg is not None:
            for target in _field_targets(spec, field):
                if target.mass_kg and target.mass_kg > 0.2 * source.mass_kg:
                    issues.append(SpecIssue("B", "force_field_back_reaction_ignored",
                        f"{path}.source",
                        f"{target.id!r} ({target.mass_kg:g} kg) is not negligible "
                        f"beside {field.source!r} ({source.mass_kg:g} kg), but the "
                        "field pulls only one way.",
                        "The satellite is pulled by the source and the source is "
                        "not pulled back, so a comparable mass makes the pair "
                        "drift instead of orbiting. Make the satellite much "
                        "lighter — a tenth of the primary or less — or put the "
                        "attraction on a fixed body.",
                        severity="warning"))

        if field.mu <= 0:
            issues.append(SpecIssue("B", "force_field_mu_invalid", f"{path}.mu",
                f"mu = {field.mu} is not positive, so the field pushes instead "
                "of pulling (or does nothing).",
                "mu = G*M is positive. A body at radius r orbits circularly at "
                "sqrt(mu/r), so pick mu to give a speed the scene can show — "
                "10 to 60 m^3/s^2 suits a scene 10 m across."))

        for ref in field.affects:
            if scene.body(ref) is None:
                issues.append(SpecIssue("B", "force_field_target_unknown", f"{path}.affects",
                    f"force field pulls unknown body {ref!r}.",
                    f"Use one of the declared body ids: {body_ids}."))
            elif ref == field.source:
                issues.append(SpecIssue("B", "force_field_pulls_its_source", f"{path}.affects",
                    f"{ref!r} is both the centre of the field and pulled by it.",
                    "A body cannot attract itself. Remove it from 'affects'."))

        if not _field_targets(spec, field):
            issues.append(SpecIssue("B", "force_field_affects_nothing", f"{path}.affects",
                f"force field {field.id!r} acts on no dynamic body.",
                "Name a dynamic body in 'affects', or leave it empty so every "
                "dynamic body except the source is pulled."))
            continue

        state = _orbit_state(spec, field)
        if state is None:
            # Real, but only a perturbation — the star's pull on a moon that
            # counts the planet as its primary. Nothing below describes it.
            continue

        body, r, v, angle = state

        hill = _hill_radius(spec, field)
        if hill is not None and r > hill:
            issues.append(SpecIssue("B", "satellite_outside_the_hill_sphere",
                f"bodies.{body.id}.position",
                f"{body.id!r} orbits {field.source!r} at {r:.2f} m, beyond the {hill:.2f} m "
                "within which a body that is itself in orbit keeps a satellite.",
                f"Past that distance the outer attraction wins and {body.id!r} is "
                f"pulled away within an orbit or two, so the scene stops showing "
                f"the nested system it describes. Move {body.id!r} inside "
                f"{hill:.2f} m of {field.source!r}, or raise "
                f"force_fields.{field.id}.mu."))
        _, source_half = _aabb(source)
        _, body_half = _aabb(body)
        clearance = max(source_half) + max(body_half)
        if r < clearance:
            issues.append(SpecIssue("B", "orbit_starts_inside_the_primary",
                f"bodies.{body.id}.position",
                f"{body.id!r} starts {r:.2f} m from {field.source!r}, inside the "
                f"{clearance:.2f} m the two bodies occupy together.",
                "Start the orbiting body clear of the primary — a few times its "
                "radius out — so the orbit has somewhere to go."))

        if v <= 0:
            issues.append(SpecIssue("B", "orbit_has_no_launch_velocity",
                f"bodies.{body.id}.linear_velocity",
                f"{body.id!r} is released from rest, so it falls straight into "
                f"{field.source!r} instead of orbiting.",
                f"Give it a velocity perpendicular to the radius. The circular "
                f"speed at r = {r:.2f} m is sqrt(mu/r) = "
                f"{math.sqrt(field.mu / r) if field.mu > 0 and r > 0 else 0:.2f} m/s."))
        elif abs(angle - 90.0) > _ORBIT_PERPENDICULAR_TOL_DEG:
            issues.append(SpecIssue("B", "orbit_launch_not_perpendicular",
                f"bodies.{body.id}.linear_velocity",
                f"{body.id!r} is launched {angle:.0f}° from its radius, not 90°.",
                "Place the body on one axis and its velocity on another — at "
                "(r, 0, 0) with velocity (0, 0, v). The predicted orbit treats "
                "the starting radius as an apsis, which only holds for a "
                "perpendicular launch.",
                severity="warning"))

    # Uniform gravity and a central force at the same time is neither physics.
    g = math.dist((0, 0, 0), scene.gravity.as_tuple())
    if g > 1e-6:
        pulled = [
            b.id for b in scene.bodies
            if b.type == "dynamic" and scene.field_for(b.id) is not None
        ]
        if pulled:
            issues.append(SpecIssue("B", "gravity_competes_with_force_field", "gravity",
                f"uniform gravity |g| = {g:.2f} m/s^2 acts on {pulled} at the "
                "same time as an inverse-square field.",
                "Set gravity to {x: 0, y: 0, z: 0}. An orbit is held by the "
                "field alone; leaving surface gravity on drags the orbit "
                "sideways and the predicted period stops matching."))

    return issues


def _control_candidates(spec: SimulationSpec, path: str | None, authored: float) -> list[float]:
    """Values a learner can actually reach for the field at `path`.

    A spec is only ever authored at one point in its own control space, and the
    rest of that space is what a learner spends their time in. `pendulum_period`
    already reasons this way — the floor check runs at the *maximum* of the
    length slider, because a slider that drops the bob through the ground is one
    somebody will move.
    """
    if not path:
        return [authored]
    values = {authored}
    for control in spec.controls:
        if control.bind != path:
            continue
        if control.min is not None:
            values.add(float(control.min))
        if control.max is not None:
            values.add(float(control.max))
    return sorted(values)


def _validate_orbit_controls(spec: SimulationSpec) -> list[SpecIssue]:
    """The orbit must survive every setting of its own sliders.

    Three quantities set an orbit's shape — the field's `mu`, the starting
    radius and the launch speed — and a scene typically puts a slider on all
    three. Checking only the authored combination passes a scene whose corners
    are unphysical, and the corners are reachable in two clicks.

    The failure is not subtle once seen: raise the star's mass while lowering
    the launch speed and the ellipse narrows until its near point is inside the
    star. The primary is a sensor, so nothing stops the planet — it flies
    straight through the middle of the sun, which is the single most obviously
    wrong thing an orbital scene can show.
    """
    issues: list[SpecIssue] = []
    for _, ep in law_entries(spec):
        if ep.law == "orbital_period" and spec.scene.force_fields:
            issues.extend(_orbit_controls_for(spec, ep))
    return issues


def _orbit_controls_for(spec: SimulationSpec, ep) -> list[SpecIssue]:
    """`_validate_orbit_controls` for one declared orbit."""
    issues: list[SpecIssue] = []
    params = ep.params_map()
    field = None
    mu_path = params.get("mu")
    if mu_path:
        parts = [x for x in mu_path.split(".") if x]
        if len(parts) >= 2 and parts[0] == "force_fields":
            field = spec.scene.force_field(parts[1])
    if field is None and len(spec.scene.force_fields) == 1:
        field = spec.scene.force_fields[0]
    if field is None:
        return issues

    state = _orbit_state(spec, field)
    source = spec.scene.body(field.source)
    if state is None or source is None:
        return issues
    body, r_authored, v_authored, _ = state

    # The authored value at each path, so a slider's min/max can be read as an
    # offset from the geometry actually measured off the scene.
    def authored_at(path: str | None, fallback: float) -> float:
        if not path:
            return fallback
        try:
            value = resolve_path(spec.scene, path)
        except PathError:
            return fallback
        return float(value) if isinstance(value, (int, float)) else fallback

    r_path, v_path = params.get("r0"), params.get("v0")
    r_offset = r_authored - authored_at(r_path, r_authored)
    v_offset = v_authored - authored_at(v_path, v_authored)

    _, source_half = _aabb(source)
    _, body_half = _aabb(body)
    clearance = max(source_half) + max(body_half)

    worst_periapsis: tuple[float, float, float, float] | None = None
    unbound: tuple[float, float, float] | None = None
    # A satellite of a moving source is only held inside the Hill sphere, and a
    # slider that stretches its orbit past that boundary strips it away just as
    # surely as authoring it there would.
    hill = _hill_radius(spec, field)
    worst_apoapsis: tuple[float, float, float, float] | None = None

    for mu in _control_candidates(spec, mu_path, field.mu):
        for r_raw in _control_candidates(spec, r_path, authored_at(r_path, r_authored)):
            for v_raw in _control_candidates(spec, v_path, authored_at(v_path, v_authored)):
                r = r_raw + r_offset
                v = abs(v_raw) + v_offset
                if mu <= 0 or r <= 0:
                    continue
                # k = v^2 r / mu is the square of the speed as a fraction of the
                # circular speed. k >= 2 is escape; below it, k < 1 means the
                # start is the far point and the near point is r*k/(2-k).
                k = v * v * r / mu
                if k >= 2:
                    if unbound is None:
                        unbound = (mu, r, v)
                    continue
                periapsis = r * k / (2 - k) if k < 1 else r
                if worst_periapsis is None or periapsis < worst_periapsis[0]:
                    worst_periapsis = (periapsis, mu, r, v)
                apoapsis = r if k < 1 else r * k / (2 - k)
                if worst_apoapsis is None or apoapsis > worst_apoapsis[0]:
                    worst_apoapsis = (apoapsis, mu, r, v)

    if worst_periapsis is not None and worst_periapsis[0] < clearance:
        periapsis, mu, r, v = worst_periapsis
        issues.append(SpecIssue("B", "orbit_controls_reach_the_primary",
            f"bodies.{body.id}.linear_velocity",
            f"at mu = {mu:g}, r0 = {r:.2f} m and v0 = {v:.2f} m/s — all reachable "
            f"on the sliders — the orbit's near point is {periapsis:.2f} m, inside "
            f"the {clearance:.2f} m {body.id!r} and {field.source!r} occupy together.",
            "The planet passes through the star, which is the most visibly wrong "
            "thing an orbit can do. Narrow the ranges so the near point clears the "
            "primary at every combination: raising the lowest launch speed helps "
            "most, since the near point is r*k/(2-k) with k = v0^2*r0/mu."))

    if hill is not None and worst_apoapsis is not None and worst_apoapsis[0] > hill:
        apoapsis, mu, r, v = worst_apoapsis
        issues.append(SpecIssue("B", "orbit_controls_leave_the_hill_sphere",
            f"bodies.{body.id}.linear_velocity",
            f"at mu = {mu:g}, r0 = {r:.2f} m and v0 = {v:.2f} m/s the orbit reaches "
            f"{apoapsis:.2f} m from {field.source!r}, past the {hill:.2f} m it can hold.",
            f"At that setting the outer attraction wins and {body.id!r} is stripped "
            f"away, so the scene stops showing the nested system it describes. "
            f"Narrow the ranges so the far point stays inside {hill:.2f} m."))

    if unbound is not None:
        mu, r, v = unbound
        issues.append(SpecIssue("B", "orbit_controls_reach_escape",
            f"bodies.{body.id}.linear_velocity",
            f"at mu = {mu:g}, r0 = {r:.2f} m and v0 = {v:.2f} m/s the body exceeds "
            f"the escape speed sqrt(2*mu/r0) = {math.sqrt(2 * mu / r) if r > 0 else 0:.2f} m/s "
            "and never returns.",
            "Escape is a real thing to demonstrate, but there is no period to "
            "predict and the scene restarts once the body leaves — so the readouts "
            "stop having anything to agree with. Cap the launch-speed slider below "
            "the escape speed at the *smallest* mu the mass slider reaches.",
            severity="warning"))

    return issues


def _validate_swing_paths(spec: SimulationSpec) -> list[SpecIssue]:
    """Nothing may stand where the pendulum swings, and it must hang from
    something visible.

    Both failures came out of hand-testing rather than the benchmark, and
    neither is a physics error --- the engine is right in both cases, which is
    exactly why validation has to catch them. A support post running from the
    pivot down to the floor is struck by the bob twice a period. A bob hinged
    metres below its bracket with no body between them is a correct pendulum
    that reads on screen as a ball orbiting nothing, because a joint draws no
    mesh of its own.

    The swing radius is measured to the outermost body reachable from the
    pivot, so an arm carrying a sphere at its end is measured to the far side
    of the sphere.
    """
    issues: list[SpecIssue] = []

    # A hinge is only a pendulum if gravity is what swings it. In a scene held
    # together by an inverse-square field, a body turning on an axle is a
    # rotating assembly and none of the reasoning below applies — the "floor"
    # it might strike does not exist and the "support" it might hit is the
    # primary it orbits. Advice written for a pendulum, handed to an orbit, is
    # what turned a solar-system request into a pendulum on the second attempt.
    if spec.scene.force_fields:
        return issues

    for joint in spec.scene.joints:
        if joint.kind != "revolute":
            continue
        anchor_body = spec.scene.body(joint.body_a)
        swinging = spec.scene.body(joint.body_b)
        if anchor_body is None or swinging is None:
            continue  # tier B already reported the dangling reference
        # A pendulum hangs from something fixed. A revolute joint between two
        # dynamic bodies is a sub-assembly — a sphere carried at an arm's end —
        # and reporting it as a second pendulum duplicates the finding.
        if anchor_body.type != "fixed":
            continue

        ax, ay = joint.anchor_a.x if joint.anchor_a else 0.0, joint.anchor_a.y if joint.anchor_a else 0.0
        pivot = (anchor_body.position.x + ax, anchor_body.position.y + ay)

        # Everything that swings: the hinged body plus whatever hangs off it.
        attached = {swinging.id}
        for _ in range(len(spec.scene.joints)):
            for j in spec.scene.joints:
                if j.body_a in attached:
                    attached.add(j.body_b)

        attached_bodies = [b for b in (spec.scene.body(i) for i in attached) if b is not None]
        if not attached_bodies:
            continue

        radius = 0.0
        for b in attached_bodies:
            _, half = _aabb(b)
            reach = math.hypot(b.position.x - pivot[0], b.position.y - pivot[1])
            radius = max(radius, reach + math.hypot(half[0], half[1]))
        if radius <= 0:
            continue

        # Depth occupied by everything that swings, not just the hinged body.
        # A thin arm clears a post the ball on its end does not: measuring the
        # arm alone passed a scene whose bob struck the post twice a period,
        # which threw the arm over the top and left it hanging horizontally.
        swing_near = min(b.position.z - _depth_extent(b) for b in attached_bodies)
        swing_far = max(b.position.z + _depth_extent(b) for b in attached_bodies)

        for other in spec.scene.bodies:
            if other.id in attached:
                continue
            _, half = _aabb(other)
            # Cleared in depth? A support set behind the swing plane cannot be
            # struck however far down it runs, and offsetting z is the right
            # way to build one — the model does it unprompted. Checking only
            # the xy arc calls that correct design a collision.
            near = other.position.z - _depth_extent(other)
            far = other.position.z + _depth_extent(other)
            if far < swing_near or near > swing_far:
                continue
            # Horizontal reach of this body towards the swing, and how far it
            # hangs below the pivot. A compact bracket at the hinge fails the
            # second test and is correctly ignored; a post running to the floor
            # passes both.
            horizontal = abs(other.position.x - pivot[0]) - half[0]
            depth_below = pivot[1] - (other.position.y - half[1])
            if horizontal < radius and depth_below > 0.5 * radius:
                issues.append(SpecIssue("B", "pendulum_path_obstructed",
                    f"bodies.{other.id}.position",
                    f"{other.id!r} stands in the arc swept by {swinging.id!r} "
                    f"(swing radius {radius:.2f} m about the pivot).",
                    "The bob will strike it every swing. Move the support "
                    "clear of the swing — offset it along z, put the pivot on "
                    "an overhanging arm, or widen it beyond the swing radius."))

        # The support has to clear the swing arc but still meet the arm at the
        # pivot. Those pull opposite ways, and an axle is what satisfies both:
        # compact enough to stay out of the arc, deep enough to reach the plane
        # the arm turns in. Pushed fully behind the arm it leaves the hinge
        # spanning an empty gap, and since a joint draws nothing, the arm reads
        # as swinging in front of the post rather than on it.
        depth_gap = (
            abs(anchor_body.position.z - swinging.position.z)
            - _depth_extent(anchor_body) - _depth_extent(swinging)
        )
        if depth_gap > 0.05:
            issues.append(SpecIssue("B", "pendulum_pivot_bare",
                f"bodies.{anchor_body.id}.position",
                f"{anchor_body.id!r} stops {depth_gap:.2f} m short of the plane "
                f"{swinging.id!r} swings in, so nothing meets the arm at the pivot.",
                "Add a short fixed axle at the pivot reaching forward to the "
                "arm's plane and hinge the arm to that instead. The axle and "
                "the arm are then the jointed pair, so they may overlap; the "
                "tall support stays behind, clear of the swing."))

        # Reach at the *longest* the arm can be made, not as authored. A length
        # slider whose maximum drops the bob through the floor turns a working
        # pendulum into a body grinding on the ground at one end of its range —
        # and the range is exactly what a learner will explore.
        longest = half_extents(swinging.shape)[1]
        for control in spec.controls:
            if control.bind == f"bodies.{swinging.id}.shape.half_extents.y" and control.max:
                longest = max(longest, float(control.max))
        # Hinged at its top, the arm's far end is two half-lengths below the
        # pivot; a bob pinned to that end adds its own radius.
        authored = half_extents(swinging.shape)[1]
        deepest = 2 * longest
        for part in swinging.attachments:
            at_end = abs(part.offset.y) >= _END_SHARE * authored
            reach = longest if at_end else abs(part.offset.y)
            deepest = max(deepest, longest + reach + half_extents(part.shape)[1])

        # Only against a floor that is actually rendered. `ground: false` is
        # how a scene says there is no floor, and complaining that a pendulum
        # "strikes the ground" in a scene that has none sends the model
        # rebuilding geometry to clear an obstacle that does not exist.
        if spec.scene.ground and pivot[1] - deepest < 0:
            issues.append(SpecIssue("B", "pendulum_hits_the_floor",
                f"bodies.{swinging.id}",
                f"at its longest the assembly reaches {deepest:.2f} m below a "
                f"pivot {pivot[1]:.2f} m up, so it strikes the ground.",
                "Raise the pivot, or cap the length control so the swing stays "
                "clear of the floor — the support has to be taller than the "
                "pendulum is long."))

        # A bob hinged far from the pivot with nothing spanning the gap.
        _, swing_half = _aabb(swinging)
        gap = math.hypot(swinging.position.x - pivot[0], swinging.position.y - pivot[1])
        gap -= math.hypot(swing_half[0], swing_half[1])
        spans = any(
            b.id in attached and b.id != swinging.id
            for b in spec.scene.bodies
        )
        if gap > 0.5 and not spans:
            issues.append(SpecIssue("B", "pendulum_arm_missing",
                f"joints.{joint.id}.anchor_b",
                f"{swinging.id!r} hangs {gap:.2f} m from the pivot with no body "
                "between them.",
                "A joint draws nothing, so this renders as a body swinging in "
                "mid-air attached to nothing. Add a rod or cord body from the "
                "pivot to the bob, or hinge the bob at its own edge."))

    return issues


def _shape_k2(shape) -> float:
    """Squared radius of gyration of one shape about its own centre, transverse
    to z — the axis a hinge swings about."""
    if shape.kind == "box" and shape.half_extents:
        hx, hy = shape.half_extents.x, shape.half_extents.y
        return (hx * hx + hy * hy) / 3.0
    if shape.kind == "sphere" and shape.radius:
        return 0.4 * shape.radius * shape.radius
    if shape.kind == "cylinder" and shape.radius and shape.height:
        return (3.0 * shape.radius * shape.radius + shape.height * shape.height) / 12.0
    return 0.0


def _readout_moment_issues(spec: SimulationSpec, idx: int, readout) -> list[SpecIssue]:
    """Whether a held readout can ever be taken.

    A value held at a moment that never comes shows a dash for as long as the
    scene runs, which reads as a broken simulation. Each check below is a
    moment the scene makes impossible from the start."""
    out: list[SpecIssue] = []
    where = f"readouts[{idx}]"
    moment = readout.at
    body = spec.scene.body(readout.body) if readout.body else None

    if readout.quantity in ("displacement_x", "displacement_y", "distance") and body is None:
        out.append(SpecIssue("B", "readout_needs_body", where,
            f"{readout.quantity!r} is measured from a body's starting position.",
            "Name the body whose displacement is shown."))

    if moment in ("max", "min") and readout.quantity == "time":
        out.append(SpecIssue("B", "readout_time_extreme", where,
            f"the {moment}imum of 'time' is not a moment.",
            "Hold time at a moment instead: 'peak' for the time to the top, "
            "'impact' for the time in the air, 'rest' for the time to stop."))

    if moment == "end" and spec.stop_after_s is None:
        out.append(SpecIssue("B", "readout_end_needs_stop", where,
            "with no stop_after_s, the run ends only once everything is at rest, "
            "so 'end' may never come.",
            "Set stop_after_s to the run time the request names, or hold the "
            "value at another moment.", severity="warning"))

    if moment not in ("peak", "impact", "rest"):
        return out
    if body is None:
        out.append(SpecIssue("B", "readout_needs_body", where,
            f"the moment {moment!r} belongs to a body.",
            "Name the body whose top, impact or rest the readout waits for."))
        return out
    if not _moves(body):
        out.append(SpecIssue("B", "readout_moment_never", where,
            f"{body.id!r} is {body.type} and never moves, so {moment!r} never comes.",
            "Hold the readout on the body that moves."))
        return out

    if moment == "peak" and body.linear_velocity.y <= 0 and not spec.scene.force_fields:
        out.append(SpecIssue("B", "readout_peak_never", where,
            f"{body.id!r} does not start moving upward, so it may never reach a top.",
            "Give it an upward launch velocity, or hold the value at 'max' instead.",
            severity="warning"))
    return out


#: Launch heights below this count as launching from the ground, metres.
GROUND_LAUNCH_M = 0.05


def _leaves_the_fluid(scene, body, region, path: str) -> list[SpecIssue]:
    """A body thrown into a fluid that carries on out through its side.

    A fluid region is a volume, not a tank: nothing holds a body in it but the
    drag. A reviewer's stone came down into the pool 1 m from its far edge at
    9.7 m/s, crossed it before the drag (2 /s) could stop it, and rolled on
    across the lawn while the scene was meant to show it sinking. Fully under,
    the drag slows a body as e^(-k t), so it travels v/k further; the check
    compares that with the water left ahead of where it enters. A body that
    starts over the fluid is not checked: it is not thrown."""
    if scene.fluid_at(body.id) is not None:
        return []
    g = -scene.gravity.y
    p, v = body.position, body.linear_velocity
    surface = region.center.y + region.half_extents.y
    disc = v.y * v.y + 2 * g * (p.y - surface)
    if g <= 0 or disc < 0:
        return []
    t = (v.y + disc ** 0.5) / g
    drag = region.linear_drag or 0.0
    for axis in ("x", "z"):
        speed = getattr(v, axis)
        if abs(speed) < 1e-6:
            continue
        entry = getattr(p, axis) + speed * t
        edge = getattr(region.center, axis) + math.copysign(getattr(region.half_extents, axis), speed)
        ahead = abs(edge - entry)
        travel = abs(speed) / drag if drag > 0 else float("inf")
        if travel > ahead:
            reach = f"about {travel:.1f} m" if drag > 0 else "on with nothing to stop it"
            return [SpecIssue("B", "body_leaves_the_fluid", f"bodies.{body.id}.linear_velocity",
                f"{body.id!r} enters {region.id!r} {ahead:.1f} m from its far edge "
                f"at {abs(speed):.1f} m/s along {axis}, and travels {reach} before "
                "the drag stops it, so it leaves the fluid through its side.",
                "Aim the throw nearer the middle of the fluid, make the region "
                f"longer along {axis}, or raise its linear_drag (it travels v / linear_drag).")]
    return []


def launch_drop(spec: SimulationSpec, velocity_path: str | None) -> float:
    """How far a projectile falls below its launch point before it lands.

    `projectile_range` binds only the launch velocity, so a stone thrown from a
    roof was predicted with the equal-height range: 3.06 m beside an
    explanation that correctly said 8.10 m. The scene already says where the
    body starts, so the drop is the height of its lowest point above where it
    lands: the ground, or the surface of a pool it is thrown into. A launch within `GROUND_LAUNCH_M` of the ground is a launch from
    the ground, which keeps the equal-height result for every scene that had
    it. Mirrors `launchDrop` in `frontend/src/sim/analytic.ts`.
    """
    if not velocity_path:
        return 0.0
    match = re.match(r"^bodies\.([^.]+)\.", velocity_path)
    body = spec.scene.body(match.group(1)) if match else None
    if body is None:
        return 0.0
    # Where the flight ends: the surface of a pool it is thrown into, else the
    # ground. A body that starts over the water is floating, not flying.
    pool = None if spec.scene.fluid_at(body.id) else spec.scene.fluid_reached(body.id)
    if pool is None and not spec.scene.ground:
        return 0.0
    landing = pool.center.y + pool.half_extents.y if pool else 0.0
    drop = body.position.y - half_extents(body.shape)[1] - landing
    return drop if drop > GROUND_LAUNCH_M else 0.0


def _pendulum_geometry(spec: SimulationSpec, length_path: str | None) -> tuple[float, float]:
    """Pivot-to-centre-of-mass distance and squared radius of gyration, for the
    whole swinging assembly.

    Both are derived rather than declared: asking a model for a moment of
    inertia invites a plausible wrong number that nothing could check.

    A bare arm is the simple case — its centre of mass is its centre, and `d` is
    the declared hinge-to-centre distance. An arm carrying a bob is not: the
    combined centre of mass moves toward the bob, so `d` grows, while the
    parallel-axis sum over both parts sets `k2`. Ignoring the bob would predict
    the arm's own period and score a correct simulation as wrong — and a heavy
    bob on a light rod is exactly how a *simple* pendulum is built, so this is
    the case worth getting right.

    Returns `(0, 0)` when the path does not name a body, which the caller reads
    as "no prediction".

    Mirrors `pendulumGeometry` in `frontend/src/sim/analytic.ts`.
    """
    if not length_path:
        return 0.0, 0.0
    parts = length_path.split(".")
    if len(parts) < 2 or parts[0] != "bodies":
        return 0.0, 0.0
    body = spec.scene.body(parts[1])
    if body is None:
        return 0.0, 0.0

    # Distance from the hinge to the arm's own centre, along the arm.
    hinge_to_arm = 0.0
    for joint in spec.scene.joints:
        if joint.kind == "revolute" and joint.body_b == body.id:
            hinge_to_arm = abs((joint.anchor_b or Vec3()).y)
            break
    if hinge_to_arm <= 0:
        hinge_to_arm = half_extents(body.shape)[1]

    # Masses and positions measured down the arm from the hinge, +ve away from it.
    parts_md = [(body.mass_kg or 0.0, hinge_to_arm, _shape_k2(body.shape))]
    for att in body.attachments:
        parts_md.append((att.mass_kg, hinge_to_arm - att.offset.y, _shape_k2(att.shape)))

    total = sum(m for m, _, _ in parts_md)
    if total <= 0:
        return hinge_to_arm, _shape_k2(body.shape)

    d = sum(m * r for m, r, _ in parts_md) / total
    # Parallel axis about the combined centre of mass.
    k2 = sum(m * (k + (r - d) ** 2) for m, r, k in parts_md) / total
    return d, k2


def _orbit_geometry(spec: SimulationSpec, mu_path: str | None) -> tuple[float, float]:
    """Starting radius and speed of the orbiting body, measured off the scene.

    Derived rather than trusted, for the same reason `_pendulum_geometry` is:
    the declared `r0` path points at one *component* — `position.x` — which
    equals the radius only when the primary sits at the origin on that axis.
    A scene that puts the sun at `y = 10` and reads `r0` off `position.x` hands
    the law a number that is not a radius, and the prediction silently
    describes a different orbit from the one on screen.

    Returns `(0, 0)` when no field can be identified, leaving the declared
    values in place.
    """
    field = None
    if mu_path:
        parts = [part for part in mu_path.split(".") if part]
        if len(parts) >= 2 and parts[0] == "force_fields":
            field = spec.scene.force_field(parts[1])
    if field is None and len(spec.scene.force_fields) == 1:
        field = spec.scene.force_fields[0]
    if field is None:
        return 0.0, 0.0

    state = _orbit_state(spec, field)
    if state is None:
        return 0.0, 0.0
    _, r, v, _ = state
    return r, v


def _body_of_path(path: str | None) -> str | None:
    parts = [p for p in (path or "").split(".") if p]
    return parts[1] if len(parts) > 2 and parts[0] == "bodies" else None


def _contact_mu(
    spec: SimulationSpec, path: str | None, own: float | None, surface_path: str | None
) -> float | None:
    """The friction of the *contact*, not of one body in it.

    Mirrors `contactMu` in `frontend/src/sim/analytic.ts`. The other surface is
    identified from the law's own bindings — `coulomb_friction` names the ramp
    through `theta_deg` and the box through `mu_s` — falling back to `rests_on`
    for a scene that declares no angle. `rests_on` alone is not enough: it is a
    placement relation, and a specification may seat a box by coordinates
    instead and still be in contact.
    """
    if own is None or not path:
        return None
    parts = [p for p in path.split(".") if p]
    if len(parts) < 4 or parts[0] != "bodies" or parts[2] != "material":
        return None
    body_id, field = parts[1], parts[3]

    named = _body_of_path(surface_path)
    surface_id = named if named and named != body_id else None
    if surface_id is None:
        body = spec.scene.body(body_id)
        surface_id = body.rests_on.body if body is not None and body.rests_on else None
    if surface_id is None:
        return None

    surface = spec.scene.body(surface_id)
    if surface is None:
        return None
    other = getattr(surface.material, field, None)
    if not isinstance(other, (int, float)):
        return None
    return (float(own) + float(other)) / 2.0


#: How far a body's underside may sit above a surface and still be on it, metres.
_ON_SURFACE = 0.05


def _applied_force_values(spec: SimulationSpec, ep, where: str) -> tuple[list[SpecIssue], dict[str, float]]:
    """What `applied_force` reads off the scene rather than its bindings.

    The law binds the force and the mass, so a slider on either moves the
    prediction. The rest is the scene's own: the force's vertical part, the
    starting velocity and the friction of the contact, which the engine applies
    whether or not the law names it. A floor's friction is the mean of the two
    surfaces, as for a ramp (see `_contact_mu`), and the body is on the floor
    when its underside touches it. Mirrors `appliedForceValues` in
    `frontend/src/sim/analytic.ts`."""
    issues: list[SpecIssue] = []
    body = spec.scene.body(_body_of_path(ep.params_map().get("fx")) or "")
    if body is None:
        body = spec.scene.body(_body_of_path(ep.params_map().get("mass")) or "")
    if body is None or body.applied_force is None:
        issues.append(SpecIssue("B", "law_force_missing", f"{where}.params.fx",
            "applied_force reads the force on a body, and `fx` names none with an applied_force.",
            "Give the pushed body an applied_force and point `fx` at bodies.<id>.applied_force.x."))
        return issues, {}
    scene = spec.scene
    values: dict[str, float] = {
        "g": abs(scene.gravity.y) or analytic.G,
        "fy": body.applied_force.y,
        "v0": body.linear_velocity.x,
    }
    if abs(body.applied_force.z) > 1e-9 or abs(body.linear_velocity.z) > 1e-9:
        issues.append(SpecIssue("C", "law_off_axis", where,
            f"applied_force predicts motion along x, but {body.id!r} is pushed or moving along z.",
            "Keep the force and the starting velocity in the x-y plane."))

    partner = None
    if body.rests_on is not None:
        support = scene.body(body.rests_on.body)
        if support is not None:
            if abs(support.rotation_deg.x) > 0.5 or abs(support.rotation_deg.z) > 0.5:
                issues.append(SpecIssue("C", "law_needs_level_surface", where,
                    f"applied_force is for a level surface, and {support.id!r} is tilted.",
                    "Put the body on the floor or on a level support."))
            partner = support.material
    else:
        _, hy, _ = half_extents(body.shape)
        if scene.ground and body.position.y - hy <= _ON_SURFACE:
            partner = scene.ground_material
    values["on_ground"] = 1.0 if partner is not None else 0.0
    if partner is not None:
        values["mu_s"] = (body.material.mu_s + partner.mu_s) / 2
        values["mu_k"] = (body.material.mu_k + partner.mu_k) / 2
    return issues, values


def validate_agreement(spec: SimulationSpec) -> list[SpecIssue]:
    """Check the declared law against the scene it is attached to.

    This does not run the physics engine — that happens in the browser, and the
    eval harness scores it there. What it catches is the cheap, common failure:
    a spec whose numbers contradict the story its `explanation` tells, e.g. a
    friction demo that promises sliding with a mu_s that makes the box static.

    Every declared law is checked: the main one and each in `more_physics`.
    """
    issues: list[SpecIssue] = []
    predicted: list[tuple[str, Any, analytic.Prediction]] = []
    for where, ep in law_entries(spec):
        if ep.law in SYSTEM_LAWS:
            issues.extend(_conservation_issues(spec, ep, where))
            continue
        if ep.law in MOTION_LAWS:
            # Computed so a broken motion is caught here; the explanation is
            # left to the fidelity judge, as no narrative rule covers it yet.
            found, _ = _motion_prediction(spec, ep, where)
            issues.extend(found)
            continue
        found, prediction = _predict_for(spec, ep, where)
        issues.extend(found)
        if prediction is not None:
            predicted.append((where, ep, prediction))
    # The explanation describes the whole scene, so a claim in it is checked
    # against every declared law: in a comparison the ice crate slides and the
    # rubber one stays, and the text says both.
    peers = [p for _, _, p in predicted]
    for where, ep, prediction in predicted:
        issues.extend(_check_narrative(spec, prediction, ep, where, peers))
    return issues


def effective_restitution(spec: SimulationSpec, params: dict[str, str]) -> float | None:
    """The restitution a collision between the law's two bodies obeys.

    The renderer combines two moving bodies' restitutions by taking the lower
    (`restitutionRule` in `frontend/src/sim/SceneGraph.tsx`), so the value the
    scene obeys is not always the one `e` points at: a ball of 0.5 hitting one
    of 1 bounces at 0.5, and one of 1 hitting one of 0.5 does too. None when
    the two bodies cannot be read off the masses."""
    ids = [_body_of_path(params.get(name)) for name in ("m1", "m2")]
    bodies = [spec.scene.body(i) for i in ids if i]
    if len(bodies) != 2 or any(b is None for b in bodies):
        return None
    return min(b.material.restitution for b in bodies)


def _predict_for(spec: SimulationSpec, ep, where: str) -> tuple[list[SpecIssue], analytic.Prediction | None]:
    """The prediction of one declared law, with the issues found computing it."""
    issues: list[SpecIssue] = []
    values: dict[str, float] = {}
    for name, path in ep.params_map().items():
        try:
            raw = resolve_path(spec.scene, path)
        except PathError:
            return [], None  # already reported by tier B; nothing to check against
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            values[name] = float(raw)

    if any(name not in values for name in analytic.REQUIRED_PARAMS.get(ep.law, ())):
        return [], None  # tier B reported the gap

    if ep.law in ("coulomb_friction", "projectile_range", "pendulum_period"):
        values.setdefault("g", abs(spec.scene.gravity.y) or analytic.G)

    if ep.law == "projectile_range":
        # A projectile thrown from a roof falls further than it rose; the drop
        # is read off the scene unless the spec declares it. See `launch_drop`.
        values.setdefault("h0", launch_drop(spec, ep.params_map().get("vx")))

    if ep.law == "coulomb_friction":
        # Rapier gives each collider its own friction and averages the pair in
        # contact, so the coefficient the scene obeys is not the one written on
        # the sliding body. A box of 0.2 on a ramp of 0.4 decelerates at 0.3,
        # and reading the box alone over-predicts its acceleration by a third.
        #
        # The renderer has always known this; the validator did not, so a
        # specification whose two surfaces disagreed passed tier C against its
        # own prose and then ran to a different number. Both sides now use the
        # contact value, taken from the pair the law itself names.
        paths = ep.params_map()
        for name in ("mu_s", "mu_k"):
            contact = _contact_mu(spec, paths.get(name), values.get(name), paths.get("theta_deg"))
            if contact is not None:
                values[name] = contact

    if ep.law == "coulomb_friction":
        mover = spec.scene.body(_body_of_path(ep.params_map().get("mu_s") or ep.params_map().get("mu_k")) or "")
        if mover is not None and mover.applied_force is not None and any(
            abs(c) > 1e-12 for c in mover.applied_force.as_tuple()
        ):
            issues.append(SpecIssue("C", "law_ignores_applied_force", where,
                f"coulomb_friction predicts {mover.id!r} under gravity and friction alone, "
                "but it is also pushed by an applied force.",
                "Set applied_force to null, or show the push on a level floor with "
                "applied_force as the law."))

    if ep.law == "applied_force":
        found, extra = _applied_force_values(spec, ep, where)
        issues.extend(found)
        values.update(extra)

    if ep.law == "momentum_conservation":
        contact = effective_restitution(spec, ep.params_map())
        if contact is not None:
            values["e"] = contact

    if ep.law == "pendulum_period":
        # Derived from the assembly, not declared — see `_pendulum_geometry`.
        d, k2 = _pendulum_geometry(spec, ep.params_map().get("length"))
        if d > 0:
            values["length"] = d
        values.setdefault("k2", k2)

    if ep.law == "orbital_period":
        # Measured off the scene, not read off one position component — see
        # `_orbit_geometry`.
        r0, v0 = _orbit_geometry(spec, ep.params_map().get("mu"))
        if r0 > 0:
            values["r0"] = r0
        if v0 > 0:
            values["v0"] = v0

    if ep.law == "archimedes":
        # Volume is derived from the shape, never declared — asking a model for
        # a volume invites a plausible wrong number that nothing could check,
        # while the dimensions are already in the collider.
        mass_path = ep.params_map().get("mass")
        if mass_path:
            parts = [x for x in mass_path.split(".") if x]
            if len(parts) >= 2 and parts[0] == "bodies":
                body = spec.scene.body(parts[1])
                if body is not None:
                    values["volume"] = shape_volume(body.shape)
        values.setdefault("g", abs(spec.scene.gravity.y) or analytic.G)

    if ep.law == "shm_period":
        # Damping is a property of the joint, not a declared law parameter, so
        # it is resolved from the joint whose stiffness the law already reads.
        values.setdefault("damping", _spring_damping(spec, ep.params_map().get("stiffness")))

    try:
        prediction = analytic.predict(ep.law, values)
    except (ValueError, ZeroDivisionError) as exc:
        issues.append(SpecIssue("C", "law_uncomputable", where,
            f"the law cannot be evaluated with these values: {exc}",
            "Choose parameter values for which the law is defined."))
        return issues, None

    return issues, prediction


def _conservation_issues(spec: SimulationSpec, ep, where: str) -> list[SpecIssue]:
    """Tier C for a conservation law: can the total stay constant at all?

    The scene is checked against its own starting value while it runs, so the
    number needs no closed form; what the validator can catch is a scene in
    which the total cannot be conserved by its own physics. Each refusal names
    the reason, and the remedy is either to remove the cause or to drop the
    claim. A cause that may or may not act (a collision that may not happen) is
    a warning: the runtime check settles it."""
    issues: list[SpecIssue] = []
    scene = spec.scene
    bodies = [b for b in (scene.body(i) for i in ep.bodies) if b is not None and b.type == "dynamic"]
    if not bodies:
        return issues  # reported in tier B
    listed = {b.id for b in bodies}

    def refuse(reason: str, hint: str) -> None:
        issues.append(SpecIssue("C", "conservation_cannot_hold", where,
            f"{ep.law!r} cannot hold here: {reason}.", hint))

    def sliding_friction(body) -> bool:
        if body.rests_on is None:
            return False
        support = scene.body(body.rests_on.body)
        return body.material.mu_k > 0 or (support is not None and support.material.mu_k > 0)

    for body in bodies:
        if body.applied_force is not None and any(abs(c) > 1e-12 for c in body.applied_force.as_tuple()):
            refuse(f"{body.id!r} is pushed by an applied force, which does work on it "
                   "and is external to the system",
                   f"Declare applied_force for {body.id!r} instead, or drop {ep.law}.")

    if ep.law == "energy_conservation":
        for body in bodies:
            if scene.fluid_reached(body.id) is not None:
                refuse(f"{body.id!r} moves through a fluid, whose drag removes energy",
                       "Leave the fluid out of the claim, or drop energy_conservation.")
            if sliding_friction(body):
                refuse(f"{body.id!r} slides with friction, which turns energy into heat",
                       "Make the contact frictionless, or drop energy_conservation.")
        for joint in scene.joints:
            if joint.kind == "spring" and {joint.body_a, joint.body_b} & listed and (joint.damping or 0) > 0:
                refuse(f"the spring {joint.id!r} is damped",
                       "Set its damping to 0, or drop energy_conservation.")
        # Measured, not assumed: the engine solves joints as constraints, and
        # each step they remove a little energy. Over 12 s an undamped spring
        # lost 20 % of its moving energy, a double pendulum all of it, while
        # free flight, orbits and elastic collisions held theirs within 0.2 %.
        # A correct scene would fail the check, so the claim is refused.
        jointed = sorted({
            end for j in scene.joints for end in (j.body_a, j.body_b) if end in listed
        })
        if jointed:
            refuse(f"{jointed} are held by joints, and the renderer's joints lose a "
                   "little energy every step, so the check would fail a correct scene",
                   "Declare the joint's own law instead (shm_period for a spring, "
                   "pendulum_period for a single hinge), or drop energy_conservation.")
        # Measured: balls in a box at restitution 0.8 lost 74 % of their
        # energy in nine seconds. Contacts combine as the renderer does (see
        # `effective_restitution`): two moving bodies bounce at the lower of
        # their restitutions, a body and a fixed surface at the higher. So
        # bodies below 1 lose energy whenever they meet each other, and on
        # landing when the ground is below 1 too; an elastic ball keeps its
        # energy against any wall. A body that touches nothing (a planet in
        # orbit) keeps it whatever its restitution.
        lossy = [b.id for b in bodies if b.material.restitution < 1]
        ground_e = scene.ground_material.restitution if scene.ground else 1.0
        lands = scene.ground and abs(scene.gravity.y) > 1e-9 and ground_e < 1
        if lossy and (lands or len(bodies) > 1):
            refuse(f"{lossy} have restitution below 1, so every collision they "
                   "take part in, landing included, loses energy",
                   "Use restitution 1, or drop energy_conservation.")
        elif lossy:
            walls = [b.id for b in scene.bodies if b.type != "dynamic" and b.material.restitution < 1]
            if walls or scene.ground:
                issues.append(SpecIssue("C", "conservation_may_fail", where,
                    f"{lossy} have restitution below 1: if they hit {walls or 'the ground'} "
                    "they lose energy, and the live check will show it.",
                    "Use restitution 1, or keep the claim only if nothing is hit.",
                    severity="warning"))
        initial = energy.mechanical_energy(spec, sorted(listed))
    else:
        if abs(scene.gravity.x) > 1e-9:
            refuse("gravity has a component along x", "Point gravity along y, or drop momentum_total.")
        for body in bodies:
            if scene.fields_for(body.id):
                refuse(f"{body.id!r} is pulled by a force field, an external force",
                       "Include the source among the bodies, or drop momentum_total.")
            if sliding_friction(body):
                refuse(f"{body.id!r} slides with friction, an external force along x",
                       "Make the contact frictionless, or drop momentum_total.")
        for joint in scene.joints:
            ends = {joint.body_a, joint.body_b}
            if ends & listed and not ends <= listed:
                refuse(f"the joint {joint.id!r} ties the system to a body outside it",
                       "List both ends of the joint among the bodies, or drop momentum_total.")
        walls = [b.id for b in scene.bodies if b.type != "dynamic" and b.id not in listed]
        if walls:
            issues.append(SpecIssue("C", "conservation_may_fail", where,
                f"the fixed bodies {walls} push back on anything that hits them, "
                "and the live check will show the change.",
                "Keep the claim only if nothing reaches them.", severity="warning"))
        initial = energy.momentum_x(spec, sorted(listed))

    analytic.predict(ep.law, {"initial": initial})
    return issues


_SLIDE_WORDS = ("slides", "sliding", "slide down", "will slide", "starts to move", "accelerates down")
_STATIC_WORDS = ("stays at rest", "remains static", "does not slide", "will not slide", "stays put", "remains at rest")
_FLOAT_WORDS = ("floats", "floating", "will float", "stays afloat", "bobs", "sits on the surface")
_SINK_WORDS = ("sinks", "sinking", "will sink", "goes to the bottom", "drops to the bottom", "does not float")


#: A number the explanation offers as an acceleration. Both decimal separators,
#: because the explanation is written in the student's language and a French one
#: says "3,21 m/s^2".
_ACCEL_TEXT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:m\s*/\s*s\s*(?:\^?2|²)|m·s−2|m s\^-2)")


def _plain_units(text: str) -> str:
    """LaTeX spacing and unit wrappers removed: `\\,\\mathrm{m/s^{2}}` → ` m/s^2`."""
    text = re.sub(r"\\(?:mathrm|text|rm|operatorname)\s*", "", text)
    text = re.sub(r"\\[,;:! ]|~", " ", text)
    return text.replace("{", "").replace("}", "")


def _stated_accelerations(text: str) -> list[float]:
    """Accelerations the prose claims, excluding gravity itself.

    An explanation legitimately mentions `g = 9.81 m/s^2` while predicting a
    quite different acceleration for the body, so a bare number-versus-number
    comparison would report every correct scene as contradictory.

    The explanation is Markdown with LaTeX, so `2.04\\,\\mathrm{m/s^2}` is
    unwrapped to `2.04 m/s^2` first; matched as written, no number in LaTeX
    was ever checked.
    """
    out: list[float] = []
    for raw in _ACCEL_TEXT.findall(_plain_units(text)):
        try:
            value = float(raw.replace(",", "."))
        except ValueError:
            continue
        if abs(value - analytic.G) < 0.05:
            continue
        out.append(value)
    return out


def _check_narrative(
    spec: SimulationSpec, prediction: analytic.Prediction, ep, where: str = "expected_physics",
    peers: list[analytic.Prediction] | None = None,
) -> list[SpecIssue]:
    """Does the prose agree with the arithmetic?

    A spec can be perfectly well-formed and still teach the wrong thing if the
    explanation claims an outcome the parameters do not produce. That is the
    hallucination mode most likely to reach a student unnoticed, since nothing
    about the render looks broken.
    """
    issues: list[SpecIssue] = []
    text = f"{spec.title}\n{spec.explanation}".lower()
    if ep and ep.prediction:
        text += "\n" + ep.prediction.lower()

    # The text is one, the laws may be several: check each claim once, against
    # the first law of its kind, and accept it if any declared law of that kind
    # supports it.
    peers = peers or [prediction]
    kin = [p for p in peers if p.law == prediction.law]
    first_of_kind = kin[0] is prediction
    own = prediction
    if not first_of_kind:
        # The claims in the text were already checked against this kind of law.
        prediction = analytic.Prediction(prediction.law, {}, prediction.statement)

    if prediction.booleans and "slides" in prediction.booleans:
        outcomes = {bool((p.booleans or {}).get("slides")) for p in kin}
        slides = prediction.booleans["slides"]
        claims_slide = any(w in text for w in _SLIDE_WORDS)
        claims_static = any(w in text for w in _STATIC_WORDS)
        if False in outcomes and True in outcomes:
            pass  # a comparison: one slides, one stays, and the text may say both
        elif slides and claims_static and not claims_slide:
            issues.append(SpecIssue("C", "narrative_contradicts_law", "explanation",
                f"the text says the body stays at rest, but {prediction.statement}",
                "Either raise mu_s / lower the angle so it really stays put, or "
                "rewrite the explanation to describe sliding."))
        elif not slides and claims_slide and not claims_static:
            issues.append(SpecIssue("C", "narrative_contradicts_law", "explanation",
                f"the text says the body slides, but {prediction.statement}",
                "Either lower mu_s / raise the angle so it really slides, or "
                "rewrite the explanation to describe a static body."))

    if prediction.booleans and "floats" in prediction.booleans:
        # The same trap as the friction narrative, and the easier one to fall
        # into: a block's mass is one number, nothing about the scene looks
        # wrong at either value, and the text is written before the arithmetic.
        floats = prediction.booleans["floats"]
        afloat = {bool((p.booleans or {}).get("floats")) for p in kin}
        claims_float = any(w in text for w in _FLOAT_WORDS)
        claims_sink = any(w in text for w in _SINK_WORDS)
        if False in afloat and True in afloat:
            pass  # one floats, one sinks: both claims are true
        elif floats and claims_sink and not claims_float:
            issues.append(SpecIssue("C", "narrative_contradicts_law", "explanation",
                f"the text says the body sinks, but {prediction.statement}",
                "Either raise its mass past the fluid's density so it really "
                "sinks, or rewrite the explanation to describe floating."))
        elif not floats and claims_float and not claims_sink:
            issues.append(SpecIssue("C", "narrative_contradicts_law", "explanation",
                f"the text says the body floats, but {prediction.statement}",
                "Either lower its mass below the fluid's density so it really "
                "floats, or rewrite the explanation to describe sinking."))

    # A number the text states is a claim, and claims are checkable.
    #
    # The qualitative checks above catch a story that contradicts its own
    # parameters; they do not catch a story that agrees in kind and disagrees
    # in size. A ramp specification wrote "slides with acceleration
    # a = 3.21 m/s^2" while its two surfaces averaged to a contact friction
    # that gives 2.36 — right that it slides, wrong by a third about how fast,
    # and passing every check because "slides" was true.
    # A push decelerating a body has a negative acceleration, which prose
    # gives as a positive deceleration: sizes are compared.
    predicted_a = (prediction.values or {}).get("acceleration")
    if ep and ep.law in ("coulomb_friction", "applied_force") and isinstance(predicted_a, (int, float)):
        stated = [abs(v) for v in _stated_accelerations(text)]
        candidates = [
            abs(a) for a in ((p.values or {}).get("acceleration") for p in kin)
            if isinstance(a, (int, float)) and abs(a) > 0
        ] or [abs(predicted_a)]
        if stated and not any(
            analytic.agrees(a, value, max(ep.tolerance, 0.05), scale=a)
            for value in stated for a in candidates
        ):
            issues.append(SpecIssue("C", "stated_number_contradicts_law", "explanation",
                f"the text gives {', '.join(f'{v:g}' for v in stated)} m/s^2, but "
                f"{prediction.statement}",
                "Recompute the number from the values the scene actually uses. "
                "The engine averages the friction of the two surfaces in "
                "contact, so a box on a ramp obeys the mean of their "
                "coefficients rather than the box's own."))

    # What follows is about this law's own outcome, so it uses its own numbers.
    prediction = own

    # A demonstration the learner cannot see is a failed demonstration.
    if ep and ep.law == "projectile_range":
        r = prediction.values.get("range", 0.0)
        if r < 0.5:
            issues.append(SpecIssue("C", "outcome_degenerate", where,
                f"predicted range is only {r:.2f} m — nothing visible happens.",
                "Increase the launch speed or use a launch angle nearer 45°."))
        elif r > MAX_COORD:
            issues.append(SpecIssue("C", "outcome_offscreen", where,
                f"predicted range {r:.0f} m leaves the scene.",
                "Reduce the launch speed so the landing point stays in view."))

    # A run the request ends early can end before the law's outcome, and its
    # check then never concludes. A crate that has not stopped by then is not
    # this: "has it stopped by 3 s" is the question.
    if ep and spec.stop_after_s is not None:
        outcome = {
            "projectile_range": ("flight_time", "the flight"),
            "shm_period": ("period", "one oscillation"),
            "pendulum_period": ("period", "one swing"),
            "orbital_period": ("period", "one orbit"),
        }.get(ep.law)
        if outcome and (prediction.values or {}).get(outcome[0], 0.0) > spec.stop_after_s:
            issues.append(SpecIssue("C", "run_ends_before_outcome", where,
                f"{outcome[1]} takes {prediction.values[outcome[0]]:.2f} s, but the run "
                f"ends at stop_after_s = {spec.stop_after_s:g} s.",
                "Lengthen stop_after_s, or change the scene so the outcome comes "
                "within the run.", severity="warning"))

    if ep and ep.law == "shm_period":
        t = prediction.values.get("period", 0.0)
        if t > spec.duration_s:
            issues.append(SpecIssue("C", "outcome_too_slow", where,
                f"one oscillation takes {t:.1f} s but the scenario runs for "
                f"{spec.duration_s:.1f} s.",
                "Stiffen the spring, lighten the mass, or raise duration_s so "
                "the learner sees at least two full periods.",
                severity="warning"))

    if ep and ep.law == "pendulum_period":
        t = prediction.values.get("period", 0.0)
        if t > spec.duration_s:
            issues.append(SpecIssue("C", "outcome_too_slow", where,
                f"one swing takes {t:.1f} s but the scenario runs for "
                f"{spec.duration_s:.1f} s.",
                "Shorten the arm or raise duration_s so the learner sees at "
                "least two full swings.",
                severity="warning"))

        # A second hinge between two dynamic bodies is a second degree of
        # freedom, and a double pendulum is chaotic: it has no closed-form
        # period at all. The scene is worth showing — it is one of the nicest
        # demonstrations in mechanics — but the number displayed beside it
        # would describe nothing, which is worse than showing no number.
        dynamic = {b.id for b in spec.scene.bodies if b.type == "dynamic"}
        chained = [
            j for j in spec.scene.joints
            if j.kind == "revolute" and j.body_a in dynamic and j.body_b in dynamic
        ]
        if chained:
            issues.append(SpecIssue("C", "pendulum_is_chaotic", where,
                f"{len(chained) + 1} hinged segments swing from one another: a "
                "double pendulum has no closed-form period.",
                "Keep the scene and drop the claim — set expected_physics to "
                "null, and say in the explanation that the motion is chaotic "
                "and sensitive to the starting angles, which is the point of "
                "showing it. Declare pendulum_period only for a single arm."))

        # A hinge is what makes it a pendulum. Without one the body is in free
        # fall and the period is a claim about nothing.
        if not any(j.kind == "revolute" for j in spec.scene.joints):
            issues.append(SpecIssue("C", "pendulum_without_hinge", "scene.joints",
                "the scene declares pendulum_period but has no revolute joint.",
                "Hinge the arm to a fixed body with a revolute joint on axis "
                "'z'; a body with no hinge falls instead of swinging."))

    if ep and ep.law == "coulomb_friction" and prediction.booleans:
        if prediction.booleans.get("slides") and prediction.values.get("acceleration", 0) < 0.05:
            issues.append(SpecIssue("C", "outcome_degenerate", where,
                "the body slides but at nearly zero acceleration — the effect "
                "will not be visible.",
                "Increase the ramp angle or lower mu_k."))

    return issues


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────


def validate(payload: dict[str, Any] | SimulationSpec) -> ValidationReport:
    """Run all three tiers. Later tiers are skipped when an earlier one fails,
    since their findings would be noise built on a broken spec.

    The spec is seated before anything is checked, and the seated spec is what
    the report carries — so the coordinates the validator judges are the ones
    the renderer will use, and the spec handed downstream needs no further
    preparation. Seating is idempotent, so calling `validate` twice is safe.
    """
    if isinstance(payload, SimulationSpec):
        spec, issues = payload, []
    else:
        spec, issues = validate_schema(payload)
    if spec is None:
        return ValidationReport(issues=issues, spec=None)

    spec = seat_bodies(spec)
    issues = [*issues, *validate_plausibility(spec)]
    if not any(i.severity == "error" for i in issues):
        issues.extend(validate_agreement(spec))

    return ValidationReport(issues=issues, spec=spec)
