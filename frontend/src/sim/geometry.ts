/**
 * Derived transforms — the TypeScript half of `backend/simchat/schema/geometry.py`.
 *
 * A control that rotates a body invalidates the position of everything resting
 * on it. Writing through the control's dotted path changes one number; the
 * scene it belongs to has to be rebuilt around the new value, or the box stays
 * where it was while the ramp turns out from under it.
 *
 * So a control change is `setPath` followed by `seatBodies`, and the geometry
 * is reconstructed at the new angle rather than patched. The backend does the
 * same before it validates and serves a spec, which is why a scene does not
 * jump the first time a slider moves — both sides compute the same placement.
 *
 * Keep the two files in step. The rotation convention especially: three.js
 * composes `XYZ` Euler angles as Rx·Ry·Rz, and both sides have to agree with
 * that and with each other.
 */

import type { Body, Shape, SimulationSpec, Vec3 } from '@/types/spec'
import { DEG } from '@/types/spec'

type Triple = [number, number, number]
type Matrix3 = [Triple, Triple, Triple]

/** Half-size on each axis — the same numbers the collider is built from. */
export function halfExtents(shape: Shape): Triple {
  if (shape.kind === 'box' && shape.half_extents) {
    const h = shape.half_extents
    return [Math.abs(h.x), Math.abs(h.y), Math.abs(h.z)]
  }
  const r = Math.abs(shape.radius ?? 0.5)
  if (shape.kind === 'cylinder') return [r, Math.abs(shape.height ?? r * 2) / 2, r]
  return [r, r, r]
}

/**
 * Volume of a shape in m³ — what turns a mass into a density.
 *
 * Whether a body floats is not declared; it follows from `mass_kg` divided by
 * this, so the number has to come from the same dimensions the collider is
 * built from. Mirrors `shape_volume` in the backend.
 */
export function shapeVolume(shape: Shape): number {
  const [hx, hy, hz] = halfExtents(shape)
  if (shape.kind === 'sphere') {
    const r = Math.abs(shape.radius ?? hx)
    return (4 / 3) * Math.PI * r ** 3
  }
  if (shape.kind === 'cylinder') {
    const r = Math.abs(shape.radius ?? hx)
    return Math.PI * r * r * (2 * hy)
  }
  return 8 * hx * hy * hz
}

/**
 * Volume below a surface `depth` metres above the body's centre, and the
 * height of the centroid of that volume relative to the centre.
 *
 * The centroid is what makes buoyancy a *righting* force rather than merely a
 * lift: applied at the centre of the displaced volume it produces the couple
 * that turns a heeled body upright, which is most of what floating looks like.
 *
 * Rotation is ignored — see `submerged_volume` in the backend.
 */
export function submergedVolume(shape: Shape, depth: number): { volume: number; centroidY: number } {
  const [hx, hy, hz] = halfExtents(shape)

  if (shape.kind === 'sphere') {
    const r = Math.abs(shape.radius ?? hx)
    if (depth >= r) return { volume: (4 / 3) * Math.PI * r ** 3, centroidY: 0 }
    if (depth <= -r) return { volume: 0, centroidY: 0 }
    const h = r + depth // cap height, measured up from the sphere's bottom
    const volume = (Math.PI * h * h * (3 * r - h)) / 3
    // Centroid of a spherical cap, measured from the sphere's centre.
    const centroidY = volume > 0 ? -(3 * (2 * r - h) ** 2) / (4 * (3 * r - h)) : 0
    return { volume, centroidY }
  }

  const half = hy
  const submergedHeight = Math.min(2 * half, Math.max(0, depth + half))
  if (submergedHeight <= 0) return { volume: 0, centroidY: 0 }
  // Midpoint of the submerged slab, relative to the body's centre.
  const centroidY = -half + submergedHeight / 2
  if (shape.kind === 'cylinder') {
    const r = Math.abs(shape.radius ?? hx)
    return { volume: Math.PI * r * r * submergedHeight, centroidY }
  }
  return { volume: 4 * hx * hz * submergedHeight, centroidY }
}

/** Euler degrees to a rotation matrix, in three.js `XYZ` order (Rx·Ry·Rz). */
export function rotationMatrix(rotationDeg: Vec3): Matrix3 {
  const [ax, ay, az] = [rotationDeg.x * DEG, rotationDeg.y * DEG, rotationDeg.z * DEG]
  const [cx, sx] = [Math.cos(ax), Math.sin(ax)]
  const [cy, sy] = [Math.cos(ay), Math.sin(ay)]
  const [cz, sz] = [Math.cos(az), Math.sin(az)]

  return [
    [cy * cz, -cy * sz, sy],
    [cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy],
    [sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy],
  ]
}

const rotate = (m: Matrix3, v: Triple): Triple => [
  m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
  m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
]

/**
 * Bodies with a `rests_on`, ordered so every support is placed before whatever
 * rests on it. Anything naming a missing body or sitting in a cycle is dropped;
 * the backend validator has already reported it, and there is nothing sensible
 * to render for it here.
 */
function supportOrder(bodies: Body[]): Body[] {
  const placed = new Set(bodies.filter((b) => !b.rests_on).map((b) => b.id))
  let pending = bodies.filter((b) => b.rests_on)
  const ordered: Body[] = []

  for (let guard = 0; guard < bodies.length && pending.length > 0; guard++) {
    const next = pending.filter((b) => placed.has(b.rests_on!.body) && b.rests_on!.body !== b.id)
    if (next.length === 0) break
    for (const body of next) {
      ordered.push(body)
      placed.add(body.id)
    }
    pending = pending.filter((b) => !placed.has(b.id))
  }

  return ordered
}

/**
 * Rebuild every derived transform — body placements and spring anchors.
 * Returns a new spec; idempotent, and a no-op on a scene that declares no
 * `pivot`, no `rests_on` and no axis-aligned spring.
 */
export function seatBodies(spec: SimulationSpec): SimulationSpec {
  // A pendulum declares no `pivot`, no `rests_on` and no spring, so an earlier
  // version of this guard returned before the hinge and attachment alignment
  // could run. The backend seats a spec once on the way out and looked right;
  // the browser then never re-derived anything, so moving the length slider
  // stretched the arm while its hinge anchor and its bob stayed where they
  // were. Every kind of derived geometry has to be listed here.
  const derived =
    spec.scene.bodies.some((b) => b.pivot || b.rests_on || b.attachments?.length) ||
    spec.scene.joints.some(
      (j) => j.kind === 'revolute' || (j.kind === 'spring' && j.axis && j.axis !== 'free'),
    )
  if (!derived) return spec

  const next = structuredClone(spec) as SimulationSpec
  const bodies = next.scene.bodies
  const byId = new Map(bodies.map((b) => [b.id, b]))

  for (const body of bodies) {
    if (!body.pivot) continue
    const [hx, hy, hz] = halfExtents(body.shape)
    const corner: Triple = [
      body.pivot.corner.x * hx,
      body.pivot.corner.y * hy,
      body.pivot.corner.z * hz,
    ]
    const offset = rotate(rotationMatrix(body.rotation_deg), corner)
    body.position = {
      x: body.pivot.at.x - offset[0],
      y: body.pivot.at.y - offset[1],
      z: body.pivot.at.z - offset[2],
    }
  }

  seatSupported(bodies, byId)
  alignSpringAnchors(next)
  alignAttachments(next)
  alignHingeAnchors(next)
  return next
}

/**
 * What share of a body's half-extent an anchor must reach to count as hinged
 * at its end. Mirrors `_END_HINGE_SHARE` in `schema/geometry.py`.
 */
const END_HINGE_SHARE = 0.5

/**
 * Keep a part welded at a body's end *at* that end as the body resizes.
 *
 * `offset` is written once, so a bob authored at the tip of a 1.5 m arm stays
 * 1.5 m down when a length slider stretches the arm — the rod grows out past
 * the bob and the two come apart on screen. Mirrors `align_attachments` in
 * `backend/simchat/schema/geometry.py`.
 */
function alignAttachments(spec: SimulationSpec): void {
  for (const body of spec.scene.bodies) {
    for (const part of body.attachments ?? []) {
      const offset: Triple = [part.offset.x, part.offset.y, part.offset.z]
      const extent = halfExtents(body.shape)
      let axis = 0
      for (let i = 1; i < 3; i++) if (Math.abs(offset[i]) > Math.abs(offset[axis])) axis = i
      if (extent[axis] <= 0 || offset[axis] === 0) continue
      if (Math.abs(offset[axis]) < END_HINGE_SHARE * extent[axis]) continue
      const pinned: Triple = [offset[0], offset[1], offset[2]]
      pinned[axis] = Math.sign(offset[axis]) * extent[axis]
      part.offset = { x: pinned[0], y: pinned[1], z: pinned[2] }
    }
  }
}

/**
 * Keep a hinged body attached to its pivot as its dimensions change.
 *
 * A pendulum's most instructive control is the arm's length — the period goes
 * as √L while mass does nothing — but `anchor_b` is written once in the arm's
 * own frame. Shortening a 2 m arm to 1 m left the hinge a metre past the end
 * of it, the arm swinging from empty space, and the prediction still updating
 * correctly because the law reads the same field: a right number on a broken
 * scene.
 *
 * Whether a hinge is "at the end" cannot be settled by comparing the anchor to
 * the current extent — after a slider moves, the anchor was written for the old
 * one. What survives a resize is its share of the body: past halfway is pinned
 * to the end, nearer the centre is a deliberate interior hinge and is left
 * alone. Mirrors `align_hinge_anchors` in `backend/simchat/schema/geometry.py`.
 */
function alignHingeAnchors(spec: SimulationSpec): void {
  const byId = new Map(spec.scene.bodies.map((b) => [b.id, b]))

  for (const joint of spec.scene.joints) {
    if (joint.kind !== 'revolute') continue
    const a = byId.get(joint.body_a)
    const b = byId.get(joint.body_b)
    if (!a || !b || b.type !== 'dynamic') continue

    const anchor: Triple = [
      (joint.anchor_b ?? ZERO).x,
      (joint.anchor_b ?? ZERO).y,
      (joint.anchor_b ?? ZERO).z,
    ]
    const extent = halfExtents(b.shape)
    let axis = 0
    for (let i = 1; i < 3; i++) if (Math.abs(anchor[i]) > Math.abs(anchor[axis])) axis = i
    if (extent[axis] <= 0 || anchor[axis] === 0) continue
    if (Math.abs(anchor[axis]) < END_HINGE_SHARE * extent[axis]) continue

    const pinned: Triple = [anchor[0], anchor[1], anchor[2]]
    pinned[axis] = Math.sign(anchor[axis]) * extent[axis]
    joint.anchor_b = { x: pinned[0], y: pinned[1], z: pinned[2] }

    // Hang the body from the pivot: centre = pivot - R(theta) * anchor_b.
    const anchorA = joint.anchor_a ?? ZERO
    const pivot = rotate(rotationMatrix(a.rotation_deg), [anchorA.x, anchorA.y, anchorA.z])
    const offset = rotate(rotationMatrix(b.rotation_deg), pinned)
    b.position = {
      x: a.position.x + pivot[0] - offset[0],
      y: a.position.y + pivot[1] - offset[1],
      z: a.position.z + pivot[2] - offset[2],
    }
  }
}

function seatSupported(bodies: Body[], byId: Map<string, Body>): void {
  for (const body of supportOrder(bodies)) {
    const support = byId.get(body.rests_on!.body)
    if (!support) continue
    const supportHy = halfExtents(support.shape)[1]
    const bodyHy = halfExtents(body.shape)[1]

    // `along` and `lateral` are the author's choice; the offset along the
    // surface normal — the part that goes wrong when written as a world
    // coordinate — is derived from the two half-heights.
    const local: Triple = [
      body.rests_on!.along,
      supportHy + bodyHy + body.rests_on!.gap,
      body.rests_on!.lateral,
    ]
    const offset = rotate(rotationMatrix(support.rotation_deg), local)

    body.rotation_deg = { ...support.rotation_deg }
    body.position = {
      x: support.position.x + offset[0],
      y: support.position.y + offset[1],
      z: support.position.z + offset[2],
    }
  }
}

const unrotate = (m: Matrix3, v: Triple): Triple => [
  m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
  m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
  m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
]

const AXIS_INDEX: Record<string, number> = { x: 0, y: 1, z: 2 }

const ZERO: Vec3 = { x: 0, y: 0, z: 0 }

/**
 * Make each spring lie along the axis it declares.
 *
 * A spring is a one-dimensional element and should only stretch and compress.
 * Aligning the two attachment points on the axes it does *not* act along is
 * what makes that true; without it a spring bolted to a wall a metre above the
 * block it pulls hangs at an angle, swings as well as oscillating, and stops
 * matching the period the scenario predicts.
 *
 * The mass's position is physics. Where the spring is bolted to the wall is
 * not, so that is the end that moves.
 */
function alignSpringAnchors(spec: SimulationSpec): void {
  const byId = new Map(spec.scene.bodies.map((b) => [b.id, b]))

  for (const joint of spec.scene.joints) {
    if (joint.kind !== 'spring' || !joint.axis || joint.axis === 'free') continue
    const a = byId.get(joint.body_a)
    const b = byId.get(joint.body_b)
    if (!a || !b) continue

    const anchorA = joint.anchor_a ?? ZERO
    const anchorB = joint.anchor_b ?? ZERO
    const ra = rotationMatrix(a.rotation_deg)
    const rb = rotationMatrix(b.rotation_deg)
    const oa = rotate(ra, [anchorA.x, anchorA.y, anchorA.z])
    const ob = rotate(rb, [anchorB.x, anchorB.y, anchorB.z])
    const wa: Triple = [a.position.x + oa[0], a.position.y + oa[1], a.position.z + oa[2]]
    const wb: Triple = [b.position.x + ob[0], b.position.y + ob[1], b.position.z + ob[2]]

    const index = AXIS_INDEX[joint.axis]
    const moveA = a.type !== 'dynamic' || b.type === 'dynamic'
    const body = moveA ? a : b
    const own = moveA ? wa : wb
    const other = moveA ? wb : wa

    const target: Triple = [0, 1, 2].map((i) => (i === index ? own[i] : other[i])) as Triple
    const local = unrotate(rotationMatrix(body.rotation_deg), [
      target[0] - body.position.x,
      target[1] - body.position.y,
      target[2] - body.position.z,
    ])
    const anchor: Vec3 = { x: local[0], y: local[1], z: local[2] }

    if (moveA) joint.anchor_a = anchor
    else joint.anchor_b = anchor
  }
}
