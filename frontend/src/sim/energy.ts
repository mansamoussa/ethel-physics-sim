/**
 * Mechanical energy and momentum of a system of bodies.
 *
 * Two uses. `startEnergy` / `startMomentumX` give the value a conservation law
 * states, from the specification alone (mirroring `simchat/physics/energy.py`).
 * `liveEnergy` / `liveMomentumX` measure the same totals on the running bodies,
 * and the live check compares them with their own value at t = 0. The live
 * energy includes the rotation of each body, which the start value can leave
 * out because every body starts without spin; a swinging arm carries most of
 * its kinetic energy in rotation.
 */

import * as THREE from 'three'

import type { Body, Scene, SimulationSpec } from '@/types/spec'
import { fieldsFor } from '@/types/spec'
import type { BodyRegistry } from '@/sim/SceneGraph'

const massOf = (body: Body): number =>
  (body.mass_kg ?? 0) + (body.attachments ?? []).reduce((m, p) => m + (p.mass_kg ?? 0), 0)

const dist = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }) =>
  Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)

/** The value an `energy_conservation` law states. Mirrors `mechanical_energy`. */
export function startEnergy(spec: SimulationSpec, bodies: string[]): number {
  const { scene } = spec
  const g = -scene.gravity.y
  const listed = new Set(bodies)
  let energy = 0
  for (const id of bodies) {
    const body = scene.bodies.find((b) => b.id === id)
    if (!body || body.type !== 'dynamic') continue
    const m = massOf(body)
    const v = body.linear_velocity
    energy += 0.5 * m * (v.x * v.x + v.y * v.y + v.z * v.z)
    const fields = fieldsFor(scene, id)
    if (fields.length === 0) energy += m * g * body.position.y
    for (const field of fields) {
      const source = scene.bodies.find((b) => b.id === field.source)
      const r = source ? dist(body.position, source.position) : 0
      if (r > 0) energy -= (field.mu * m) / r
    }
  }
  for (const joint of scene.joints) {
    if (joint.kind !== 'spring' || !(listed.has(joint.body_a) || listed.has(joint.body_b))) continue
    const a = scene.bodies.find((b) => b.id === joint.body_a)
    const b = scene.bodies.find((x) => x.id === joint.body_b)
    if (!a || !b || joint.stiffness == null) continue
    const pa = offset(a.position, joint.anchor_a)
    const pb = offset(b.position, joint.anchor_b)
    const stretch = dist(pa, pb) - (joint.rest_length ?? 0)
    energy += 0.5 * joint.stiffness * stretch * stretch
  }
  return energy
}

/** The value a `momentum_total` law states. Mirrors `momentum_x`. */
export function startMomentumX(spec: SimulationSpec, bodies: string[]): number {
  let total = 0
  for (const id of bodies) {
    const body = spec.scene.bodies.find((b) => b.id === id)
    if (body?.type === 'dynamic') total += massOf(body) * body.linear_velocity.x
  }
  return total
}

const offset = (p: { x: number; y: number; z: number }, a: { x: number; y: number; z: number } | null) =>
  a ? { x: p.x + a.x, y: p.y + a.y, z: p.z + a.z } : p

// Scratch objects, so measuring every physics step allocates nothing.
const qBody = new THREE.Quaternion()
const qFrame = new THREE.Quaternion()
const omega = new THREE.Vector3()
const anchor = new THREE.Vector3()

/** Kinetic energy of rotation, ½ ωᵀIω, in the body's principal frame. */
function rotationalEnergy(rb: NonNullable<ReturnType<BodyRegistry['get']>>['current']): number {
  if (!rb) return 0
  const w = rb.angvel()
  const r = rb.rotation()
  const f = rb.principalInertiaLocalFrame()
  qBody.set(r.x, r.y, r.z, r.w).multiply(qFrame.set(f.x, f.y, f.z, f.w)).invert()
  omega.set(w.x, w.y, w.z).applyQuaternion(qBody)
  const i = rb.principalInertia()
  return 0.5 * (i.x * omega.x * omega.x + i.y * omega.y * omega.y + i.z * omega.z * omega.z)
}

function worldAnchor(registry: BodyRegistry, id: string, local: { x: number; y: number; z: number } | null) {
  const rb = registry.get(id)?.current
  if (!rb) return null
  const p = rb.translation()
  if (!local) return { x: p.x, y: p.y, z: p.z }
  const r = rb.rotation()
  anchor.set(local.x, local.y, local.z).applyQuaternion(qBody.set(r.x, r.y, r.z, r.w))
  return { x: p.x + anchor.x, y: p.y + anchor.y, z: p.z + anchor.z }
}

/**
 * Height of a body's centre of mass, its welded parts included, computed from
 * the specification's masses and offsets rather than read from the engine:
 * `worldCom()` also lacks the welded parts until the first step, which put a
 * pendulum's bob 1.3 m higher in the t = 0 sample than one step later.
 */
function comHeight(rb: NonNullable<ReturnType<BodyRegistry['get']>>['current'], body: Body): number {
  if (!rb) return 0
  const p = rb.translation()
  const parts = body.attachments ?? []
  if (parts.length === 0) return p.y
  const r = rb.rotation()
  qBody.set(r.x, r.y, r.z, r.w)
  let weighted = (body.mass_kg ?? 0) * p.y
  let total = body.mass_kg ?? 0
  for (const part of parts) {
    anchor.set(part.offset.x, part.offset.y, part.offset.z).applyQuaternion(qBody)
    weighted += (part.mass_kg ?? 0) * (p.y + anchor.y)
    total += part.mass_kg ?? 0
  }
  return total > 0 ? weighted / total : p.y
}

/** The system's mechanical energy on the running bodies. */
export function liveEnergy(scene: Scene, registry: BodyRegistry, bodies: string[]): number {
  const g = -scene.gravity.y
  const listed = new Set(bodies)
  let energy = 0
  for (const id of bodies) {
    const rb = registry.get(id)?.current
    const body = scene.bodies.find((b) => b.id === id)
    if (!rb || !body || body.type !== 'dynamic') continue
    // The specification's mass, not `rb.mass()`: the engine computes mass
    // properties during the first step, so at the mount sample — the t = 0
    // reference every drift is measured from — it still reads zero.
    const m = massOf(body)
    const v = rb.linvel()
    energy += 0.5 * m * (v.x * v.x + v.y * v.y + v.z * v.z) + rotationalEnergy(rb)
    const fields = fieldsFor(scene, id)
    if (fields.length === 0) energy += m * g * comHeight(rb, body)
    for (const field of fields) {
      const source = registry.get(field.source)?.current
      if (!source) continue
      const r = dist(rb.translation(), source.translation())
      if (r > 0) energy -= (field.mu * m) / r
    }
  }
  for (const joint of scene.joints) {
    if (joint.kind !== 'spring' || !(listed.has(joint.body_a) || listed.has(joint.body_b))) continue
    if (joint.stiffness == null) continue
    const pa = worldAnchor(registry, joint.body_a, joint.anchor_a)
    const pb = worldAnchor(registry, joint.body_b, joint.anchor_b)
    if (!pa || !pb) continue
    const stretch = dist(pa, pb) - (joint.rest_length ?? 0)
    energy += 0.5 * joint.stiffness * stretch * stretch
  }
  return energy
}

/** The system's momentum along x on the running bodies. */
export function liveMomentumX(scene: Scene, registry: BodyRegistry, bodies: string[]): number {
  let total = 0
  for (const id of bodies) {
    const rb = registry.get(id)?.current
    const body = scene.bodies.find((b) => b.id === id)
    if (rb && body?.type === 'dynamic') total += massOf(body) * rb.linvel().x
  }
  return total
}

/**
 * Kinetic energy of the system, rotation included: the energy in motion, which
 * an energy drift is judged against. Judging it against the total instead
 * would make the same loss look small or large depending on where the scene
 * puts y = 0.
 */
export function liveKinetic(scene: Scene, registry: BodyRegistry, bodies: string[]): number {
  let energy = 0
  for (const id of bodies) {
    const rb = registry.get(id)?.current
    const body = scene.bodies.find((b) => b.id === id)
    if (!rb || !body || body.type !== 'dynamic') continue
    const v = rb.linvel()
    energy += 0.5 * massOf(body) * (v.x * v.x + v.y * v.y + v.z * v.z) + rotationalEnergy(rb)
  }
  return energy
}
