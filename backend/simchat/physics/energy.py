"""Mechanical energy and momentum of a system of bodies, at the start of a scene.

The conservation laws (`energy_conservation`, `momentum_total`) predict that a
total stays at its starting value. The renderer measures the total while the
scene runs and compares it with its own value at t = 0, so what is computed
here is the number stated beside the readouts and the sizes the validator
judges the scene by, not the reference the check is made against.

Mirrors `startEnergy` and `startMomentumX` in `frontend/src/sim/energy.ts`.
"""

from __future__ import annotations

import math

from simchat.schema.spec import SimulationSpec


def _mass(body) -> float:
    """A body's mass with the parts welded to it."""
    return (body.mass_kg or 0.0) + sum(p.mass_kg for p in body.attachments)


def kinetic_energy(spec: SimulationSpec, bodies: list[str]) -> float:
    total = 0.0
    for body_id in bodies:
        body = spec.scene.body(body_id)
        if body is None or body.type != "dynamic":
            continue
        v = body.linear_velocity
        total += 0.5 * _mass(body) * (v.x * v.x + v.y * v.y + v.z * v.z)
    return total


def mechanical_energy(spec: SimulationSpec, bodies: list[str]) -> float:
    """Kinetic + gravitational (uniform field, from y = 0) + spring + field
    potential energy of `bodies` at the start."""
    scene = spec.scene
    g = -scene.gravity.y
    listed = set(bodies)
    energy = kinetic_energy(spec, bodies)

    for body_id in bodies:
        body = scene.body(body_id)
        if body is None or body.type != "dynamic":
            continue
        m = _mass(body)
        if not scene.fields_for(body.id):
            energy += m * g * body.position.y
        for field in scene.fields_for(body.id):
            source = scene.body(field.source)
            if source is None:
                continue
            r = math.dist(
                (body.position.x, body.position.y, body.position.z),
                (source.position.x, source.position.y, source.position.z),
            )
            if r > 0:
                energy -= field.mu * m / r

    for joint in scene.joints:
        if joint.kind != "spring" or not {joint.body_a, joint.body_b} & listed:
            continue
        a, b = scene.body(joint.body_a), scene.body(joint.body_b)
        if a is None or b is None or joint.stiffness is None:
            continue
        pa = _anchor(a, joint.anchor_a)
        pb = _anchor(b, joint.anchor_b)
        stretch = math.dist(pa, pb) - (joint.rest_length or 0.0)
        energy += 0.5 * joint.stiffness * stretch * stretch
    return energy


def momentum_x(spec: SimulationSpec, bodies: list[str]) -> float:
    total = 0.0
    for body_id in bodies:
        body = spec.scene.body(body_id)
        if body is not None and body.type == "dynamic":
            total += _mass(body) * body.linear_velocity.x
    return total


def _anchor(body, anchor) -> tuple[float, float, float]:
    """A joint anchor in world coordinates at the start. Bodies start with the
    rotation the spec gives them; for the springs the schema aligns, that is
    none, so the anchor is a plain offset."""
    p = body.position
    if anchor is None:
        return (p.x, p.y, p.z)
    return (p.x + anchor.x, p.y + anchor.y, p.z + anchor.z)
