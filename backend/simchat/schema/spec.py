"""`SimulationSpec` — the single contract shared by generator, validator,
renderer and evaluation harness.

Design notes
------------
**Dotted paths.** `Control.bind` and `ExpectedPhysics.params` address fields in
the scene by path (`bodies.ramp.rotation_deg.z`, `bodies.box.material.mu_s`).
Two things fall out of that. The renderer wires a slider to a real field with
no per-scenario code, and the validator can *prove* every declared binding
exists — so a hallucinated binding becomes a caught error instead of a slider
that silently does nothing.

**Flat shapes over discriminated unions.** `Shape` carries every dimension as a
nullable field rather than being a tagged union. Strict structured output
handles this more reliably, and `validate_shape` recovers the invariants.

**Vec3 as an object.** `{x, y, z}` rather than a 3-array, so that dotted paths
can reach a single component (`...rotation_deg.z`).
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

SPEC_VERSION = 1

Law = Literal[
    "coulomb_friction",
    "projectile_range",
    "shm_period",
    "momentum_conservation",
    "pendulum_period",
    "orbital_period",
    "archimedes",
    "energy_conservation",
    "momentum_total",
    "path_motion",
    "uniform_acceleration",
    "applied_force",
]

Quantity = Literal[
    "speed",
    "velocity_x",
    "velocity_y",
    "position_x",
    "position_y",
    "momentum",
    "kinetic_energy",
    "height",
    "radius",
    "orbital_speed",
    "submerged_fraction",
    "depth",
    "time",
    "displacement_x",
    "displacement_y",
    "distance",
    "mechanical_energy",
    "momentum_x",
    "path_length",
    "heading_deg",
    "separation",
    "relative_speed",
    "acceleration",
    "acceleration_x",
]
"""`radius` and `orbital_speed` are measured relative to a force field's
source rather than to the world origin, so an orbit's readouts mean what they
say wherever the attractor is placed. Both fall back to the origin when the
scene declares no field.

`submerged_fraction` is the share of a body's volume below a fluid surface and
`depth` how far its centre sits beneath one; both read 0 with no fluid.

`time` is physics time since the scene started. `displacement_x`,
`displacement_y` and `distance` are measured from the body's starting position,
so a range reads correctly wherever the launch point is placed.

`path_length` is the distance travelled along the way, and `heading_deg` the
direction of the displacement from the start, in degrees counter-clockwise
from +x within the readout's `plane`: in `xz` (the ground seen from above,
east = +x, north = -z) that is the angle north of east. `separation` and
`relative_speed` are measured to the readout's `other` body.

`acceleration` is the size of the body's acceleration and `acceleration_x` its
x component, both measured from the change in its velocity."""

ReadoutMoment = Literal["live", "start", "peak", "impact", "rest", "max", "min", "end"]
"""When a readout is taken.

A live value is right for watching a scene and wrong for answering most
questions about it: "how far does it land", "how long is it in the air", "how
high does it get" each ask for a value at one moment, and a live readout has
moved on by the time anyone reads it. The other moments hold their value once
reached, until the scene restarts:

- `start`: at t = 0.
- `peak`: when the body stops rising (its vertical velocity turns from upward
  to not upward), such as an apex height or the time to the top.
- `impact`: at the body's first new contact: touching another body, the
  ground or a fluid that it was not touching just before. A projectile's
  landing, a cart meeting another cart, a box sliding off a table onto the
  floor. The contacts a body starts with are not an impact.
- `rest`: when the body comes to rest after moving.
- `max` / `min`: the largest or smallest value over the run.
- `end`: when the run ends, at `SimulationSpec.stop_after_s` or earlier once
  everything is at rest: "if it has not stopped by 3 s, report its speed".
"""


class Vec3(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


class Shape(BaseModel):
    kind: Literal["box", "sphere", "cylinder", "plane"]
    half_extents: Vec3 | None = None
    """Box only: half-width in each axis, metres."""
    radius: float | None = None
    """Sphere and cylinder, metres."""
    height: float | None = None
    """Cylinder only, metres."""


class Material(BaseModel):
    """Surface properties.

    The `mu_s`/`mu_k` values come from the tables established in
    `web-physics-benchmarks/src/experiments/InclinedPlane.tsx`. `name` is a
    label for the learner and for material-picker controls; the coefficients
    are what the physics actually uses.
    """

    name: Literal["wood", "steel", "rubber", "ice", "custom"] = "custom"
    mu_s: float = 0.5
    """Static friction coefficient — sliding threshold."""
    mu_k: float = 0.4
    """Kinetic friction coefficient — resistance while moving. Always <= mu_s."""
    restitution: float = 0.0
    """Bounciness, 0 = perfectly inelastic, 1 = perfectly elastic."""


class Support(BaseModel):
    """Seat this body on another body's top face.

    Position and rotation are then *derived* rather than authored, which is the
    only way they can survive a control that rotates the support. See
    `simchat.schema.geometry`.
    """

    body: str = Field(description="Id of the body to rest on, e.g. 'ramp'.")
    along: float = Field(
        default=0.0,
        description=(
            "Metres from the support's centre along its own length (local +x). "
            "Negative is towards the support's -x end."
        ),
    )
    lateral: float = Field(
        default=0.0, description="Metres from the support's centre across its width (local +z)."
    )
    gap: float = Field(default=0.0, description="Clearance above the surface, metres. Usually 0.")


class Pivot(BaseModel):
    """Rotate this body about a fixed world point instead of its own centre.

    A ramp whose angle is a slider must keep its foot on the ground; rotating
    about the centre drives the low end metres below the floor at steep angles.

    `corner` is the point of the body that stays put, in half-extent units:
    {x: 1, y: -1, z: 0} is the middle of the +x end, on the underside. `at` is
    the world position that point is pinned to.

    Both are documented here rather than with `Field(description=...)`: a
    description beside a model-typed field becomes a sibling of `$ref`, which
    strict mode rejects. See `_strictify`.
    """

    corner: Vec3
    at: Vec3


class Attachment(BaseModel):
    """A part welded to a body, carried rigidly with it.

    A pendulum's bob is not a second body hinged to the rod: it is fixed to it,
    and the two swing as one. Modelling it as a separate body joined by a
    revolute joint adds a degree of freedom the physics does not have — the bob
    pivots at the rod's tip, the assembly becomes a double pendulum, and the
    period the spec declares stops describing it. It also breaks when the rod's
    length is a control, because the bob has to be moved to follow the tip and
    nothing carries that relationship.

    `offset` is measured from the parent's centre in the parent's own frame, so
    it rotates with the parent: a bob at the far end of an arm whose half-length
    is 1.5 sits at `{x: 0, y: -1.5, z: 0}`, and stays at the end when the arm is
    resized. `mass_kg` is the part's own mass and adds to the parent's.

    Documented here rather than with `Field(description=...)`: a description
    beside a model-typed field becomes a sibling of `$ref`, which strict mode
    rejects. See `_strictify`.
    """

    id: str
    shape: Shape
    offset: Vec3 = Field(default_factory=Vec3)
    mass_kg: float = 1.0
    color: str = "#e5533d"


class Motion(BaseModel):
    """A motion given in advance, for a `kinematic` body: no force moves it.

    A reviewer asked for a hiker walking 300 m east then 400 m north, and the
    schema could only move a body by forces, so the request was declined. This
    is kinematics as a first textbook chapter has it:

    - `path`: the `legs`, displacements walked in turn from the body's
      `position` at `speed` (m/s). The legs are relative, so a slider on one
      (`bodies.hiker.motion.legs.0.x`) moves every point after it and the route
      stays joined.
    - `uniform`: the body's `linear_velocity` changing at a constant
      `acceleration`, x = x0 + v0 t + a t^2 / 2. With `stop_at_rest`, it stays
      stopped when its speed reaches zero, as a braking car does, instead of
      reversing.

    Fields not used by `kind` stay null or empty. Mirrored by `motionAt` in
    `frontend/src/sim/motion.ts` and `motion_at` in `simchat.physics.motion`."""

    kind: Literal["path", "uniform"]
    legs: list[Vec3] = Field(default_factory=list)
    speed: float | None = None
    acceleration: Vec3 | None = None
    stop_at_rest: bool = False


class Body(BaseModel):
    id: str = Field(description="Unique; referenced by controls, joints and readouts.")
    type: Literal["dynamic", "fixed", "kinematic"]
    shape: Shape
    position: Vec3 = Field(default_factory=Vec3)
    """World position of the body's centre. Derived, and overwritten, when
    `rests_on` or `pivot` is set."""
    rotation_deg: Vec3 = Field(default_factory=Vec3)
    linear_velocity: Vec3 = Field(default_factory=Vec3)
    mass_kg: float | None = None
    """Required for dynamic bodies; ignored for fixed ones."""
    material: Material = Field(default_factory=Material)
    color: str = "#0077ff"
    rests_on: Support | None = None
    """Set for any body sitting on a surface that can move. Null otherwise."""
    pivot: Pivot | None = None
    """Set for a support whose rotation is a control. Null otherwise."""
    attachments: list[Attachment] = Field(default_factory=list)
    """Parts welded to this body, swinging with it as one rigid unit. Empty for
    most bodies; a pendulum's bob belongs here rather than in a second body."""
    motion: Motion | None = None
    """`kinematic` bodies only: the motion it follows, with no force involved.
    Null for every other body."""
    applied_force: Vec3 | None = None
    """`dynamic` bodies only: a constant force on the body, in newtons and world
    axes, acting at its centre: a hand pushing, a rope pulling, an engine's
    thrust. Gravity, contact, friction and springs are added by the engine and
    never belong here. Null for most bodies."""


class Joint(BaseModel):
    id: str = Field(description="Unique; referenced by control and law paths.")
    kind: Literal["spring", "fixed", "revolute"]
    body_a: str
    body_b: str
    axis: Literal["x", "y", "z", "free"] | None = Field(
        default=None,
        description=(
            "Spring joints: the direction the spring acts along. 'x' or 'z' for "
            "a horizontal spring, 'y' for a vertical one; the anchor points are "
            "then aligned on the other two axes so the spring can only stretch "
            "and compress. 'free' only when an inclined spring was explicitly "
            "asked for. Null for other joint kinds."
        ),
    )
    stiffness: float | None = None
    """Spring constant k, N/m. Spring joints only."""
    rest_length: float | None = None
    """Natural length, metres. Spring joints only."""
    damping: float | None = None
    anchor_a: Vec3 | None = None
    anchor_b: Vec3 | None = None


class ForceField(BaseModel):
    """An inverse-square attraction toward one body: `F = -mu*m*r_hat/r^2`.

    Uniform `Scene.gravity` is a single vector everywhere, which is the right
    model for a classroom-sized scene near the Earth's surface and the wrong
    one for anything that orbits. An orbit is not a uniform field; it is a
    force whose direction tracks a moving body and whose magnitude falls off
    with distance. Without this, the only way to express "goes round and round"
    within the schema is a body on a hinge — a pendulum wearing an orbit's
    label, which is what the generator produced before this existed.

    `mu` is the standard gravitational parameter `G*M`, one number rather than
    `G` and a mass separately: it is what every closed-form orbital result is
    written in terms of, and asking for `G` invites a scene in SI units where
    an orbit takes a year of wall-clock time to show anything.

    Bodies under a force field have their uniform gravity switched off, so a
    scene with a field normally sets `gravity` to zero. The source body is
    rendered but not solid — a periapsis pass must not bounce off the primary.

    Documented here rather than with `Field(description=...)` on the
    model-typed fields: a description beside a `$ref` is rejected by strict
    mode. See `_strictify`.
    """

    id: str = Field(
        description="Unique; addressed by control paths, e.g. 'force_fields.sun_gravity.mu'."
    )
    kind: Literal["point_gravity"] = "point_gravity"
    source: str = Field(description="Id of the body at the centre of the attraction.")
    mu: float = Field(
        description=(
            "Standard gravitational parameter G*M, m^3/s^2. A body at radius r "
            "orbits circularly at v = sqrt(mu/r)."
        )
    )
    affects: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of the bodies this field pulls. Leave empty to pull every "
            "dynamic body except the source, which is what a one-planet scene "
            "wants."
        ),
    )


class FluidRegion(BaseModel):
    """A body of still fluid filling an axis-aligned box.

    Buoyancy is not a property of a body but of what surrounds it, so it cannot
    live on `Body` — a block floats or sinks depending on the water, and the
    same block does neither in air. The region is the water.

    The free surface is the box's **top face**, at `center.y + half_extents.y`.
    A body is pushed up by the weight of the fluid it displaces,
    `F = rho * V_submerged * g`, applied at the centre of the submerged volume,
    so a partly-submerged body is also righted rather than merely lifted.

    Whether something floats is then not authored at all: it follows from
    `mass_kg` and the shape's volume, which the schema already carries. A body
    denser than the fluid sinks, and one lighter floats with the fraction of
    itself below the surface equal to the density ratio. That is the whole of
    Archimedes' principle, and it is why this is a region with a density rather
    than a `floats: true` flag.

    Documented here rather than with `Field(description=...)` on the
    model-typed fields: a description beside a `$ref` is rejected by strict
    mode. See `_strictify`.
    """

    id: str = Field(
        description="Unique; addressed by control paths, e.g. 'fluid_regions.water.density'."
    )
    density: float = Field(
        description=(
            "Fluid density in kg/m^3. Water is 1000, seawater 1025, oil ~900, "
            "glycerine 1260. A body whose own density is below this floats."
        )
    )
    center: Vec3 = Field(default_factory=Vec3)
    half_extents: Vec3 = Field(default_factory=lambda: Vec3(x=5.0, y=1.5, z=5.0))
    linear_drag: float = Field(
        default=1.2,
        description=(
            "How strongly the fluid damps motion through it, per second. Without "
            "it a floating body bobs for ever, which no real block does. 1-3 is "
            "water-like."
        ),
    )


class Camera(BaseModel):
    position: Vec3 = Field(default_factory=lambda: Vec3(x=0, y=6, z=14))
    target: Vec3 = Field(default_factory=Vec3)
    fov: float = 60.0
    view: Literal["perspective", "top", "side"] = "perspective"
    """`top` looks straight down on the ground (east = +x, north = -z) and
    `side` straight along -z on the x-y plane, both without perspective and
    framed to the scene, so one metre is the same length in both directions
    and a grid can be read like a map. `position` and `target` are then
    ignored."""


class Scene(BaseModel):
    gravity: Vec3 = Field(default_factory=lambda: Vec3(x=0, y=-9.81, z=0))
    """Uniform acceleration applied to every dynamic body not covered by a
    force field. Set to zero when the scene is driven by `force_fields`."""
    bodies: list[Body] = Field(default_factory=list)
    joints: list[Joint] = Field(default_factory=list)
    force_fields: list[ForceField] = Field(default_factory=list)
    """Inverse-square attractions. Empty for every surface-gravity scene."""
    fluid_regions: list[FluidRegion] = Field(default_factory=list)
    """Bodies of still fluid. Empty unless something is meant to float."""
    ground: bool = True
    """Render an infinite static floor plane at y = 0."""
    ground_material: Material = Field(default_factory=Material)
    camera: Camera = Field(default_factory=Camera)

    def body(self, body_id: str) -> Body | None:
        for b in self.bodies:
            if b.id == body_id:
                return b
        return None

    def joint(self, joint_id: str) -> Joint | None:
        for j in self.joints:
            if j.id == joint_id:
                return j
        return None

    def fluid_region(self, region_id: str) -> FluidRegion | None:
        for f in self.fluid_regions:
            if f.id == region_id:
                return f
        return None

    def fluid_at(self, body_id: str) -> FluidRegion | None:
        """The region a body is in or above, judged on its horizontal footprint.

        Horizontal only: a block resting above the water still belongs to the
        pool it is about to fall into, and a block already under the surface
        belongs to the one it is in. Testing the vertical extent as well would
        mean a body dropped from above felt nothing until the instant it
        touched, which is correct but leaves nothing to validate against."""
        body = self.body(body_id)
        if body is None:
            return None
        for region in self.fluid_regions:
            if (
                abs(body.position.x - region.center.x) <= region.half_extents.x
                and abs(body.position.z - region.center.z) <= region.half_extents.z
            ):
                return region
        return None

    def fluid_reached(self, body_id: str) -> FluidRegion | None:
        """The fluid a body ends up in: the one it starts over, or else the one
        its free flight comes down into.

        `fluid_at` only looks where a body starts, which is right for a block
        put in a pool and wrong for a stone thrown into one from a roof. The
        flight is the launch from the start position under uniform gravity,
        ignoring anything in the way; it reaches a region if it comes down
        through the region's surface inside its footprint. Mirrors
        `fluidReached` in `frontend/src/types/spec.ts`."""
        start = self.fluid_at(body_id)
        if start is not None:
            return start
        body = self.body(body_id)
        g = -self.gravity.y
        if body is None or body.type != "dynamic" or g <= 0:
            return None

        p, v = body.position, body.linear_velocity
        best: FluidRegion | None = None
        soonest = float("inf")
        for region in self.fluid_regions:
            surface = region.center.y + region.half_extents.y
            # Coming down through the surface: y + vy t - g t^2/2 = surface.
            disc = v.y * v.y + 2 * g * (p.y - surface)
            if disc < 0:
                continue
            t = (v.y + disc ** 0.5) / g
            if t <= 0 or t >= soonest:
                continue
            if (
                abs(p.x + v.x * t - region.center.x) <= region.half_extents.x
                and abs(p.z + v.z * t - region.center.z) <= region.half_extents.z
            ):
                best, soonest = region, t
        return best

    def force_field(self, field_id: str) -> ForceField | None:
        for f in self.force_fields:
            if f.id == field_id:
                return f
        return None

    def fields_for(self, body_id: str) -> list[ForceField]:
        """Every force field acting on `body_id`.

        A list, not one field: a moon is pulled by its planet *and* by the star
        the planet orbits, and the forces superpose. Returning only the first
        match made a nested system look malformed — the moon was accounted to
        the star's field, and the planet's field then appeared to act on
        nothing at all, which is exactly what a correct Sun-Earth-Moon spec was
        rejected for.

        An empty `affects` means every dynamic body but the source, and this is
        the one place that default is expanded, so the renderer, the validator
        and the analytic check cannot disagree about who is being pulled.
        """
        out: list[ForceField] = []
        for f in self.force_fields:
            if body_id == f.source:
                continue
            if f.affects:
                if body_id in f.affects:
                    out.append(f)
            else:
                body = self.body(body_id)
                if body is not None and body.type == "dynamic":
                    out.append(f)
        return out

    def field_for(self, body_id: str) -> ForceField | None:
        """The field whose orbit this body is *in* — the strongest one at t = 0.

        Superposition decides how the body moves; this decides which orbit the
        readouts report and the closed form predicts. Strength at the starting
        position is what separates them: a moon feels `mu/r^2` from its planet
        far more strongly than from the distant star, which is precisely what
        makes "the moon orbits the planet" the true description even though the
        star pulls it too.

        Naming order and `affects` membership both fail here — a correct nested
        spec lists the moon explicitly in both fields — so neither is used.
        """
        body = self.body(body_id)
        if body is None:
            return None

        best: ForceField | None = None
        best_pull = 0.0
        for f in self.fields_for(body_id):
            source = self.body(f.source)
            if source is None or f.mu <= 0:
                continue
            r2 = (
                (body.position.x - source.position.x) ** 2
                + (body.position.y - source.position.y) ** 2
                + (body.position.z - source.position.z) ** 2
            )
            pull = f.mu / r2 if r2 > 0 else float("inf")
            if best is None or pull > best_pull:
                best, best_pull = f, pull
        return best


class Control(BaseModel):
    """A learner-facing input wired to one scene field by dotted path."""

    bind: str = Field(
        description=(
            "Dotted path into the scene, e.g. 'bodies.ramp.rotation_deg.z', "
            "'bodies.box.mass_kg', 'gravity.y'."
        )
    )
    label: str
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[str] | None = None
    """Present instead of min/max/step for enum controls, e.g. material pickers."""


class Readout(BaseModel):
    """A live measurement shown next to its analytic prediction.

    This is both the pedagogical payload and the value the evaluation harness
    scrapes out of `window.__simReadouts`.
    """

    label: str
    quantity: Quantity
    body: str | None = None
    unit: str | None = None
    at: ReadoutMoment = "live"
    other: str | None = None
    """`separation` and `relative_speed` only: the second body."""
    plane: Literal["xy", "xz"] = "xy"
    """`heading_deg` only: `xy` for a vertical plane, `xz` for the ground."""
    """When the value is taken; see `ReadoutMoment`. `live` unless the question
    is about a value at a moment."""


class LawParam(BaseModel):
    """One law parameter, bound to a scene field by dotted path."""

    name: str = Field(description="The law's parameter name, e.g. 'mu_s'.")
    path: str = Field(description="Dotted path into the scene holding its value.")


class ExpectedPhysics(BaseModel):
    """What the simulation is supposed to demonstrate, stated in checkable form.

    `params` binds each of the law's parameters to a dotted path, so the
    validator can pull the actual numbers out of the scene and compare the
    setup against the closed-form solution in `simchat.physics.analytic`.

    A list of name/path pairs rather than a `dict[str, str]`, because
    structured-output strict mode requires every object to declare explicit
    properties and therefore cannot express an open-ended mapping. Use
    `params_map()` to get the dict view.
    """

    law: Law
    params: list[LawParam] = Field(default_factory=list)
    tolerance: float = 0.05
    """Relative tolerance for agreement with the analytic prediction."""
    prediction: str | None = None
    """Human-readable statement of the expected outcome, shown to the learner."""
    bodies: list[str] = Field(default_factory=list)
    """The bodies a law covers. Required by the conservation laws, which take no
    parameters but a system of bodies; for the other laws it is read off the
    parameter paths and may stay empty."""

    def params_map(self) -> dict[str, str]:
        return {p.name: p.path for p in self.params}


class SimulationSpec(BaseModel):
    version: Literal[1] = SPEC_VERSION
    title: str
    explanation: str = Field(
        description="Markdown with LaTeX, shown above the canvas. Explains the "
        "physics, not the code."
    )
    scene: Scene
    controls: list[Control] = Field(default_factory=list)
    readouts: list[Readout] = Field(default_factory=list)
    expected_physics: ExpectedPhysics | None = None
    more_physics: list[ExpectedPhysics] = Field(default_factory=list)
    """Further laws the scene demonstrates, each checked like the main one. A
    scene often shows more than one: a stone thrown into a pool is projectile
    motion and then buoyancy, and a comparison of two crates is one friction
    law per crate. With a single law the rest of the scene went unchecked."""
    duration_s: float = 10.0
    """How long the scenario is meant to run before it is worth resetting."""
    stop_after_s: float | None = None
    """When the run ends, in seconds of physics time, if the request says how
    long to run ("run for 3 s"). It also ends earlier once everything is at
    rest. Null otherwise, and then a scene runs until it comes to rest, or
    restarts when a body leaves it: `duration_s` is a hint for how long a
    scene is worth watching, and enforced as a stop it froze pendulums
    mid-swing whenever the model's guess was low."""

    def laws(self) -> list[ExpectedPhysics]:
        """Every declared law: the main one first, then `more_physics`."""
        return ([self.expected_physics] if self.expected_physics else []) + list(self.more_physics)


# ──────────────────────────────────────────────────────────────────────
# Dotted-path resolution
#
# Shared by the validators, the repair loop and the eval scorers. The
# frontend mirrors these in `frontend/src/sim/paths.ts` — keep the two in
# step; the path grammar is part of the contract.
# ──────────────────────────────────────────────────────────────────────


#: Lists whose next path segment is an `id` rather than an array index, so a
#: path survives the model reordering them between generation attempts. Mirrored
#: by `ID_LISTS` in `frontend/src/sim/paths.ts`.
# `attachments` too: a model asked for "Bob mass" bound it to
# `bodies.arm.attachments.bob.mass_kg`, by the id it had just given the bob,
# and took a repair to learn the list wanted an index. An index still resolves.
_ID_LISTS = ("bodies", "joints", "force_fields", "fluid_regions", "attachments")


class PathError(KeyError):
    """A dotted path does not address anything in the scene."""


def _split(path: str) -> list[str]:
    parts = [p for p in path.split(".") if p]
    if not parts:
        raise PathError("empty path")
    return parts


def _walk(root: dict[str, Any], path: str, id_lists: tuple[str, ...] = _ID_LISTS) -> tuple[Any, Any]:
    """Resolve `path` against `root`, returning `(container, key)` for its last
    accessor, so that `container[key]` is the addressed value.

    Reads and writes share this walker, which keeps their path grammars from
    drifting apart. Inside the `_ID_LISTS` collections the next segment is an
    `id` rather than a list index, so paths survive the model reordering those
    arrays between generation attempts. A diagram walks its own lists (see
    `schema.diagram`), so the collections are a parameter.
    """
    parts = _split(path)
    node: Any = root
    container: Any = None
    key: Any = None

    i = 0
    while i < len(parts):
        segment = parts[i]

        if isinstance(node, dict):
            if segment not in node:
                where = ".".join(parts[:i]) or "<scene>"
                raise PathError(f"{path!r}: no field {segment!r} at {where}")
            container, key = node, segment
            child = node[segment]

            if segment in id_lists and isinstance(child, list) and i + 1 < len(parts):
                ident = parts[i + 1]
                index = next(
                    (
                        n
                        for n, item in enumerate(child)
                        if isinstance(item, dict) and item.get("id") == ident
                    ),
                    None,
                )
                if index is None and segment == "attachments" and ident.isdigit() and int(ident) < len(child):
                    index = int(ident)
                if index is None:
                    known = [item.get("id") for item in child if isinstance(item, dict)]
                    raise PathError(
                        f"{path!r}: no {segment[:-1]} with id {ident!r} (have {known})"
                    )
                container, key = child, index
                child = child[index]
                i += 1

            node = child

        elif isinstance(node, list):
            try:
                index = int(segment)
            except ValueError as exc:
                raise PathError(f"{path!r}: {segment!r} is not a list index") from exc
            if not -len(node) <= index < len(node):
                raise PathError(f"{path!r}: index {index} out of range")
            container, key = node, index
            node = node[index]

        else:
            raise PathError(
                f"{path!r}: cannot descend into {type(node).__name__} at {segment!r}"
            )

        i += 1

    return container, key


#: `....shape.size.x` is a box's full width: twice `shape.half_extents.x`.
_SIZE_ALIAS = re.compile(r"^(?P<shape>.+\.shape)\.size\.(?P<axis>[xyz])$")


def size_alias(path: str) -> str | None:
    """The `half_extents` path a full-size path stands for, or None.

    A box is stored by its half-extents, so a slider bound to one showed a
    building 6 m tall as "half-height 3.0 m (full height = 2 × value)". A
    control may bind to `shape.size.y` instead: it reads twice the half-extent
    and writes half of what it is given, so the slider shows the size a person
    would measure. Only the path is new; the stored field is unchanged.
    Mirrors `sizeAlias` in `frontend/src/sim/paths.ts`."""
    match = _SIZE_ALIAS.match(path)
    return f"{match['shape']}.half_extents.{match['axis']}" if match else None


#: `....linear_velocity.speed` / `.angle_deg`: a launch as a person states it,
#: and `....applied_force.magnitude` / `.angle_deg`: a pull at an angle.
_VELOCITY_ALIAS = re.compile(
    r"^(?P<velocity>.+\.(?:linear_velocity|applied_force))\.(?P<part>speed|magnitude|angle_deg)$"
)


def velocity_alias(path: str) -> tuple[str, str] | None:
    """`(velocity path, "speed" or "angle_deg")` for a launch path, or None.

    A launch is stored as velocity components, so a request about "how the
    launch angle changes how far a ball flies" got sliders for vx and vy, and
    no angle. A control may bind to `linear_velocity.speed` or
    `linear_velocity.angle_deg` (degrees above the horizontal, in the x-y
    plane): reading gives the speed or angle of the stored components, and
    writing one keeps the other and recomputes them. Mirrors `velocityAlias`
    in `frontend/src/sim/paths.ts`.

    An applied force is addressed the same way, with `magnitude` for its size:
    "pull at 30 degrees with 40 N". `speed` and `magnitude` both name the size,
    and are returned as "speed"."""
    match = _VELOCITY_ALIAS.match(path)
    if not match:
        return None
    part = match["part"]
    return match["velocity"], "speed" if part == "magnitude" else part


#: `....legs.<i>.east|north|up`: a leg of a route by compass direction.
_DIRECTION_ALIAS = re.compile(r"^(?P<leg>.+\.legs\.\d+)\.(?P<dir>east|west|north|south|up|down)$")
_DIRECTION_FIELD = {
    "east": ("x", 1.0), "west": ("x", -1.0),
    "north": ("z", -1.0), "south": ("z", 1.0),
    "up": ("y", 1.0), "down": ("y", -1.0),
}


def direction_alias(path: str) -> tuple[str, float] | None:
    """`(stored path, sign)` for a leg addressed by compass direction, or None.

    On the ground north is -z, so a slider on a route's "North leg" bound to
    `legs.1.z` read -400 m for a walk of 400 m north. `legs.1.north` reads and
    writes the leg's northward length: z with its sign turned. `east` is x and
    `up` is y; `west`, `south` and `down` are the same fields with the sign
    turned, for a route the model describes the other way round. Mirrors `directionAlias` in `frontend/src/sim/paths.ts`."""
    match = _DIRECTION_ALIAS.match(path)
    if not match:
        return None
    field, sign = _DIRECTION_FIELD[match["dir"]]
    return f"{match['leg']}.{field}", sign


def is_alias(path: str) -> bool:
    """Whether `path` is one of the control-only paths above."""
    return size_alias(path) is not None or velocity_alias(path) is not None or direction_alias(path) is not None


def canonical_path(path: str) -> str:
    """`path` with a full-size or direction alias replaced by the field it addresses."""
    direction = direction_alias(path)
    return size_alias(path) or (direction[0] if direction else path)


def _launch(velocity: dict[str, Any] | None, path: str) -> tuple[float, float]:
    # An applied force is null on most bodies.
    if not isinstance(velocity, dict):
        raise PathError(f"{path!r}: the body has no such vector")
    vx, vy = velocity.get("x"), velocity.get("y")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (vx, vy)):
        raise PathError(f"{path!r}: the velocity has no numeric x and y")
    return float(vx), float(vy)


def resolve_path(scene: Scene | dict[str, Any], path: str) -> Any:
    """Read the value a dotted path addresses."""
    root = scene.model_dump() if isinstance(scene, Scene) else scene
    direction = direction_alias(path)
    if direction is not None:
        container, key = _walk(root, direction[0])
        value = container[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise PathError(f"{path!r}: {direction[0]!r} is not a number")
        return direction[1] * value
    launch = velocity_alias(path)
    if launch is not None:
        container, key = _walk(root, launch[0])
        vx, vy = _launch(container[key], path)
        if launch[1] == "speed":
            return math.hypot(vx, vy)
        return math.degrees(math.atan2(vy, vx))
    stored = size_alias(path)
    if stored is not None:
        container, key = _walk(root, stored)
        value = container[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise PathError(f"{path!r}: {stored!r} is not a number")
        return 2 * value
    container, key = _walk(root, path)
    return container[key]


def set_path(spec: SimulationSpec, path: str, value: Any) -> SimulationSpec:
    """Return a copy of `spec` with the field at `path` replaced.

    Used when a learner moves a slider: the control writes through its `bind`
    path, and the renderer remounts the physics world from the result.
    """
    data = spec.model_dump()
    direction = direction_alias(path)
    if direction is not None:
        container, key = _walk(data["scene"], direction[0])
        container[key] = direction[1] * float(value)
        return SimulationSpec.model_validate(data)
    launch = velocity_alias(path)
    if launch is not None:
        container, key = _walk(data["scene"], launch[0])
        velocity = container[key]
        vx, vy = _launch(velocity, path)
        speed, angle = math.hypot(vx, vy), math.atan2(vy, vx)
        if launch[1] == "speed":
            speed = float(value)
        else:
            angle = math.radians(float(value))
        velocity["x"], velocity["y"] = speed * math.cos(angle), speed * math.sin(angle)
        return SimulationSpec.model_validate(data)
    stored = size_alias(path)
    container, key = _walk(data["scene"], stored or path)
    container[key] = value / 2 if stored is not None else value
    return SimulationSpec.model_validate(data)


def path_exists(scene: Scene | dict[str, Any], path: str) -> bool:
    try:
        resolve_path(scene, path)
    except (PathError, ValueError, TypeError):
        return False
    return True


# ──────────────────────────────────────────────────────────────────────
# Strict JSON Schema for Azure structured output
# ──────────────────────────────────────────────────────────────────────

# Structured-output strict mode accepts only a subset of JSON Schema. These
# keywords are silently rejected by the API, so they are stripped rather than
# passed through. The constraints they express are enforced in
# `schema.validators` instead, where a violation can drive the repair loop.
_UNSUPPORTED_KEYWORDS = {
    "default",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "uniqueItems",
    "format",
    "examples",
}


def _strictify(node: Any) -> Any:
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    if not isinstance(node, dict):
        return node

    # `$ref` must stand alone. Pydantic emits `{"$ref": ..., "description": ...}`
    # for a `Field(description=...)` on a model-typed field, and strict mode
    # rejects the whole request with `$ref cannot have keywords {'description'}`.
    # Document such a field in the referenced model's docstring, or in the
    # system prompt, rather than on the field.
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_KEYWORDS:
            continue
        out[key] = _strictify(value)

    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            # Strict mode requires *every* property in `required`; optionality
            # is expressed by the type being nullable, which Pydantic already
            # emits as `anyOf: [..., {type: "null"}]` for `X | None`.
            out["required"] = list(props.keys())

    return out


def _assert_no_open_objects(node: Any, path: str = "<root>") -> None:
    """Reject objects that declare no properties.

    Strict mode requires every object to enumerate its properties, so an
    open-ended mapping (`dict[str, str]`) silently becomes
    `{"type": "object", "additionalProperties": false}` — an object that
    permits nothing — and the API rejects the whole request with an error that
    points at the wrong place. Catching it here names the offending field
    instead. Model such a field as a list of key/value pairs; see `LawParam`.
    """
    if isinstance(node, dict):
        if node.get("type") == "object" and not node.get("properties"):
            raise ValueError(
                f"{path}: object with no properties. Structured-output strict mode "
                "cannot express an open-ended mapping — model it as a list of "
                "name/value pairs instead (see LawParam)."
            )
        for key, value in node.items():
            if key in ("properties", "$defs"):
                for name, sub in (value or {}).items():
                    _assert_no_open_objects(sub, f"{path}.{name}")
            else:
                _assert_no_open_objects(value, f"{path}.{key}")
    elif isinstance(node, list):
        for item in node:
            _assert_no_open_objects(item, path)


def _assert_ref_is_alone(node: Any, path: str = "<root>") -> None:
    """Reject a `$ref` that carries siblings.

    Strict mode requires `$ref` to be the only key in its object, and rejects
    the *entire request* otherwise — so a stray `description` on a model-typed
    field takes down every generation, in every scenario, with a 400 that names
    only the property. That is an expensive way to find out, because it costs
    quota to reproduce and nothing else in the pipeline fails first.
    """
    if isinstance(node, dict):
        if "$ref" in node and len(node) > 1:
            extra = sorted(set(node) - {"$ref"})
            raise ValueError(
                f"{path}: $ref carries {extra}. Strict mode requires $ref to stand "
                "alone; document a model-typed field in the referenced model's "
                "docstring instead of with Field(description=...)."
            )
        for key, value in node.items():
            if key in ("properties", "$defs"):
                for name, sub in (value or {}).items():
                    _assert_ref_is_alone(sub, f"{path}.{name}")
            else:
                _assert_ref_is_alone(value, f"{path}.{key}")
    elif isinstance(node, list):
        for item in node:
            _assert_ref_is_alone(item, path)


def strict_schema(model: type[BaseModel] = SimulationSpec) -> dict[str, Any]:
    """JSON Schema for `model`, conformed to structured-output strict mode.

    Always build the schema through here. Hand-maintaining a second copy is how
    the schema and the model drift apart.

    The assertions are the only cheap check that exists. Strict mode's rules are
    enforced by the API, so breaking one is invisible locally and then fails
    every request at once; each guard here corresponds to a 400 that has
    actually been hit.
    """
    schema = _strictify(copy.deepcopy(model.model_json_schema()))
    _assert_no_open_objects(schema)
    _assert_ref_is_alone(schema)
    return schema
