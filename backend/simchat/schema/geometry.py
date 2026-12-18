"""Derived transforms — the placements a model must never compute itself.

Why this module exists
----------------------
A spec states every body's position in absolute world coordinates. That is
fine for a scene that never moves, and wrong the moment a body *rests on*
another one that can rotate. Two failures follow from it, and both were
observed:

1. **Generation.** Seating a box on a ramp tilted by θ means offsetting it
   along the surface normal, which is trigonometry the model has to do in its
   head while also getting the physics right. Across five recorded
   inclined-plane generations it was wrong every time, by −0.40 m to +0.54 m —
   negative meaning the box spawned *inside* the ramp, which Rapier resolves by
   ejecting it through the underside.

2. **Interaction.** Even a hand-authored, pixel-perfect spec is correct at
   exactly one angle. "Ramp angle" is the headline control of an inclined-plane
   scenario, and moving it rotated the ramp about its own centre while the box
   stayed where it was — floating above the surface at shallow angles, buried
   in it at steep ones.

The fix is to stop expressing those placements as coordinates and start
expressing them as *relationships*. `Body.rests_on` says "seat me on that body's
top face, this far along it"; `Body.pivot` says "when I rotate, this corner
stays where it is." `seat_bodies` turns the relationships back into coordinates,
and is re-run after every control change, so the geometry is reconstructed at
whatever the new angle is instead of going stale.

This is the same thing `web-physics-benchmarks/src/experiments/InclinedPlane.tsx`
does by recomputing both transforms from `angleDeg` on every render — the
difference being that here it is declarative, so it generalises past the one
scenario somebody hand-coded.

`frontend/src/sim/geometry.ts` mirrors this file. The two must agree: the
backend seats a spec before validating and serving it, the frontend re-seats it
after each control change, and a disagreement shows up as the scene jumping the
first time a slider moves.
"""

from __future__ import annotations

import math

from simchat.schema.spec import Body, Shape, SimulationSpec, Vec3

Matrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


def half_extents(shape: Shape) -> tuple[float, float, float]:
    """Half-size on each axis, matching what the renderer gives the collider.

    Mirrors `halfExtents` in `frontend/src/sim/SceneGraph.tsx`. Seating depends
    on the half-height, so a disagreement here puts the body through the surface
    by exactly the difference.
    """
    if shape.kind == "box" and shape.half_extents is not None:
        h = shape.half_extents
        return (abs(h.x), abs(h.y), abs(h.z))
    r = abs(shape.radius or 0.5)
    if shape.kind == "cylinder":
        return (r, abs(shape.height or r * 2) / 2, r)
    return (r, r, r)


def shape_volume(shape: Shape) -> float:
    """Volume of a shape in m^3 — what turns a mass into a density.

    Whether a body floats is not something a spec declares; it follows from
    `mass_kg` divided by this. That is the whole of the demonstration, so the
    number has to come from the same dimensions the collider is built from.
    """
    hx, hy, hz = half_extents(shape)
    if shape.kind == "sphere":
        r = abs(shape.radius or hx)
        return 4.0 / 3.0 * math.pi * r**3
    if shape.kind == "cylinder":
        r = abs(shape.radius or hx)
        return math.pi * r * r * (2.0 * hy)
    # Box, and `plane` treated as a thin slab.
    return 8.0 * hx * hy * hz


def submerged_volume(shape: Shape, depth: float) -> float:
    """Volume of `shape` below a surface `depth` metres above its centre.

    `depth` is measured from the body's centre upward to the free surface, so
    it is negative for a body entirely in the air, and at least the body's own
    half-height once fully under.

    Rotation is ignored. A box heeled over displaces a slightly different
    volume than an upright one, and modelling that means clipping an oriented
    box against a plane — worth doing the day the schema grows a stability
    demonstration, and noise before then.
    """
    hx, hy, hz = half_extents(shape)

    if shape.kind == "sphere":
        r = abs(shape.radius or hx)
        if depth >= r:
            return 4.0 / 3.0 * math.pi * r**3
        if depth <= -r:
            return 0.0
        # Spherical cap of height h measured from the bottom of the sphere.
        h = r + depth
        return math.pi * h * h * (3.0 * r - h) / 3.0

    half_height = hy if shape.kind != "cylinder" else hy
    submerged_height = min(2.0 * half_height, max(0.0, depth + half_height))
    if shape.kind == "cylinder":
        r = abs(shape.radius or hx)
        return math.pi * r * r * submerged_height
    return 4.0 * hx * hz * submerged_height


def rotation_matrix(rotation_deg: Vec3) -> Matrix3:
    """Euler angles in degrees to a rotation matrix, in three.js `XYZ` order.

    three.js composes intrinsic `XYZ` Euler angles as ``Rx · Ry · Rz``, and R3F
    passes a spec's `rotation_deg` straight to an `<Object3D>`, so this has to
    use the same convention or a seated body lands somewhere the renderer does
    not agree with.
    """
    ax, ay, az = (math.radians(v) for v in rotation_deg.as_tuple())
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    return (
        (cy * cz, -cy * sz, sy),
        (cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy),
        (sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy),
    )


def rotate(m: Matrix3, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(m[row][i] * v[i] for i in range(3)) for row in range(3))  # type: ignore[return-value]


def unrotate(m: Matrix3, v: tuple[float, float, float]) -> tuple[float, float, float]:
    """Apply the inverse rotation. The matrix is orthonormal, so that is its
    transpose."""
    return tuple(sum(m[i][col] * v[i] for i in range(3)) for col in range(3))  # type: ignore[return-value]


def support_order(bodies: list[Body]) -> tuple[list[Body], list[Body]]:
    """Split bodies into (seatable in dependency order, unresolvable).

    A body can rest on a body that itself rests on something, so supports have
    to be placed before their dependants. Anything left over sits in a cycle or
    names a body that does not exist; it is returned rather than raised on, so
    the validator can report it as a repairable issue instead of a traceback.
    """
    placed = {b.id for b in bodies if b.rests_on is None}
    pending = [b for b in bodies if b.rests_on is not None]
    ordered: list[Body] = []

    progress = True
    while progress and pending:
        progress = False
        remaining: list[Body] = []
        for body in pending:
            assert body.rests_on is not None
            if body.rests_on.body in placed and body.rests_on.body != body.id:
                ordered.append(body)
                placed.add(body.id)
                progress = True
            else:
                remaining.append(body)
        pending = remaining

    return ordered, pending


def seat_bodies(spec: SimulationSpec) -> SimulationSpec:
    """Rebuild every derived transform from the relationships that define it.

    Returns a new spec; the input is untouched. Idempotent, and a no-op on a
    spec whose bodies declare neither `pivot` nor `rests_on` — so it is safe to
    run on everything, including specs written before those fields existed.

    Bodies naming a missing support, or forming a cycle, are left exactly as
    authored. Silently dropping them would hide the mistake; leaving them alone
    means `validate_plausibility` still sees the authored coordinates and can
    say what is wrong with them.
    """
    seated = spec.model_copy(deep=True)
    bodies = seated.scene.bodies
    by_id = {b.id: b for b in bodies}

    # Pivots first: a pivoted body is a support in every scenario that uses one,
    # and its own placement depends on nothing but its rotation.
    for body in bodies:
        if body.pivot is None:
            continue
        hx, hy, hz = half_extents(body.shape)
        corner = (
            body.pivot.corner.x * hx,
            body.pivot.corner.y * hy,
            body.pivot.corner.z * hz,
        )
        offset = rotate(rotation_matrix(body.rotation_deg), corner)
        body.position = Vec3(
            x=body.pivot.at.x - offset[0],
            y=body.pivot.at.y - offset[1],
            z=body.pivot.at.z - offset[2],
        )

    ordered, _unresolvable = support_order(bodies)
    for body in ordered:
        assert body.rests_on is not None
        support = by_id[body.rests_on.body]
        _, support_hy, _ = half_extents(support.shape)
        _, body_hy, _ = half_extents(body.shape)

        # The body lies in the support's frame: `along` and `lateral` are the
        # coordinates the author chose, and the normal offset — the part that
        # goes wrong when it is written as a world coordinate — is derived.
        local = (
            body.rests_on.along,
            support_hy + body_hy + body.rests_on.gap,
            body.rests_on.lateral,
        )
        offset = rotate(rotation_matrix(support.rotation_deg), local)

        body.rotation_deg = support.rotation_deg.model_copy()
        body.position = Vec3(
            x=support.position.x + offset[0],
            y=support.position.y + offset[1],
            z=support.position.z + offset[2],
        )

    # Last, because both align against final body positions.
    align_spring_anchors(seated.scene)
    align_attachments(seated.scene)
    align_hinge_anchors(seated.scene)

    return seated


_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def spring_endpoints(joint, by_id: dict[str, Body]) -> tuple[tuple[float, float, float], ...] | None:
    """World positions of a joint's two attachment points, or None if either
    body is missing."""
    a, b = by_id.get(joint.body_a), by_id.get(joint.body_b)
    if a is None or b is None:
        return None
    anchor_a = (joint.anchor_a or Vec3()).as_tuple()
    anchor_b = (joint.anchor_b or Vec3()).as_tuple()
    wa = rotate(rotation_matrix(a.rotation_deg), anchor_a)
    wb = rotate(rotation_matrix(b.rotation_deg), anchor_b)
    return (
        (a.position.x + wa[0], a.position.y + wa[1], a.position.z + wa[2]),
        (b.position.x + wb[0], b.position.y + wb[1], b.position.z + wb[2]),
    )


def align_spring_anchors(scene) -> None:
    """Make each spring lie along the axis it declares. Mutates `scene`.

    A spring is a 1-D element: it should stretch and compress along one
    direction and do nothing else. Nothing in the schema enforced that, so a
    generated scene put the wall's attachment point a metre above the block it
    pulled on, and the spring hung at 23.5 deg. That is not cosmetic — an
    off-axis spring puts a component of its restoring force into the vertical,
    the motion stops being one-dimensional, and the `shm_period` the spec
    claims to demonstrate no longer describes it.

    The mass's position is physics; where the spring is bolted to the wall is
    not. So the anchor on the static body moves, and the moving body stays put.
    """
    by_id = {b.id: b for b in scene.bodies}

    for joint in scene.joints:
        if joint.kind != "spring" or joint.axis in (None, "free"):
            continue
        ends = spring_endpoints(joint, by_id)
        if ends is None:
            continue

        index = _AXIS_INDEX[joint.axis]
        wa, wb = ends
        a, b = by_id[joint.body_a], by_id[joint.body_b]

        # Prefer to move the anchor on whichever body is not dynamic.
        move_a = a.type != "dynamic" or b.type == "dynamic"
        body, own, other = (a, wa, wb) if move_a else (b, wb, wa)

        target = tuple(own[i] if i == index else other[i] for i in range(3))
        offset = (
            target[0] - body.position.x,
            target[1] - body.position.y,
            target[2] - body.position.z,
        )
        local = unrotate(rotation_matrix(body.rotation_deg), offset)
        anchor = Vec3(x=local[0], y=local[1], z=local[2])

        if move_a:
            joint.anchor_a = anchor
        else:
            joint.anchor_b = anchor


#: What share of a body's half-extent an anchor must reach to count as "hinged
#: at the end" rather than deliberately part-way along it.
_END_HINGE_SHARE = 0.5


def align_attachments(scene) -> None:
    """Keep a part welded at a body's end *at* that end as the body resizes.
    Mutates `scene`.

    `offset` is written once, so a bob authored at the tip of a 1.5 m arm stays
    1.5 m down when a length slider stretches the arm to 1.8 — the rod grows out
    past the bob and the two come apart on screen. Same failure the hinge anchor
    had, same fix, and the same test for which parts to move: an offset past
    halfway is at the end and follows it, one nearer the centre was put there
    deliberately and is left alone.
    """
    for body in scene.bodies:
        for part in body.attachments:
            offset = part.offset.as_tuple()
            extent = half_extents(body.shape)
            axis = max(range(3), key=lambda i: abs(offset[i]))
            if extent[axis] <= 0 or offset[axis] == 0:
                continue
            if abs(offset[axis]) < _END_HINGE_SHARE * extent[axis]:
                continue
            pinned = list(offset)
            pinned[axis] = math.copysign(extent[axis], offset[axis])
            part.offset = Vec3(x=pinned[0], y=pinned[1], z=pinned[2])


def align_hinge_anchors(scene) -> None:
    """Keep a hinged body attached to its pivot as its dimensions change.
    Mutates `scene`.

    A pendulum's most instructive control is the arm's length: the period goes
    as sqrt(L) while mass does nothing, and a scene exposing only mass shows the
    null half of the law. But `anchor_b` is written once, in the arm's own
    frame, so shortening a 2 m arm to 1 m left the hinge a metre past the end of
    it and the arm swinging from empty space — with the prediction still
    updating correctly, because the law reads the same field. A right number on
    a visibly broken scene.

    So the anchor is re-derived, and then the body is moved to hang from it. The
    same move `rests_on` makes: state the relationship, derive the coordinates,
    and re-derive them after every control change.

    Only anchors already at the body's extent are re-pinned. A hinge deliberately
    part-way along a body — a seesaw pivoted off-centre — is left exactly as
    authored, since relocating it would change the physics the author chose.
    """
    by_id = {b.id: b for b in scene.bodies}

    for joint in scene.joints:
        if joint.kind != "revolute":
            continue
        a, b = by_id.get(joint.body_a), by_id.get(joint.body_b)
        if a is None or b is None or b.type != "dynamic":
            continue

        anchor = (joint.anchor_b or Vec3()).as_tuple()
        extent = half_extents(b.shape)
        axis = max(range(3), key=lambda i: abs(anchor[i]))
        if extent[axis] <= 0 or abs(anchor[axis]) <= 0:
            continue

        # Is this an end hinge? It cannot be decided by comparing the anchor to
        # the current extent: once a slider has moved, the anchor was written
        # for the *old* one and no longer matches by construction — which is
        # the whole problem. What survives a resize is the anchor's share of
        # the body. Past halfway reads as "at the end" and is pinned there;
        # nearer the centre is a deliberate interior hinge, a seesaw on an
        # off-centre fulcrum, and is left exactly as authored. A hinge at the
        # centre itself has a zero anchor and never reaches here.
        if abs(anchor[axis]) < _END_HINGE_SHARE * extent[axis]:
            continue

        pinned = list(anchor)
        pinned[axis] = math.copysign(extent[axis], anchor[axis])
        joint.anchor_b = Vec3(x=pinned[0], y=pinned[1], z=pinned[2])

        # Hang the body from the pivot: centre = pivot - R(theta) * anchor_b.
        pivot_local = (joint.anchor_a or Vec3()).as_tuple()
        pivot = rotate(rotation_matrix(a.rotation_deg), pivot_local)
        offset = rotate(rotation_matrix(b.rotation_deg), tuple(pinned))
        b.position = Vec3(
            x=a.position.x + pivot[0] - offset[0],
            y=a.position.y + pivot[1] - offset[1],
            z=a.position.z + pivot[2] - offset[2],
        )


def local_coordinates(body: Body, support: Body) -> tuple[float, float, float]:
    """Where `body`'s centre sits in `support`'s frame.

    Used by the validator to recognise a body that was *placed* on a surface by
    hand-computed world coordinates when it should have declared `rests_on`.
    """
    m = rotation_matrix(support.rotation_deg)
    d = (
        body.position.x - support.position.x,
        body.position.y - support.position.y,
        body.position.z - support.position.z,
    )
    # The matrix is orthonormal, so its transpose is its inverse.
    return tuple(sum(m[i][col] * d[i] for i in range(3)) for col in range(3))  # type: ignore[return-value]
