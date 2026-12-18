/**
 * Velocity and force arrows on every moving body, with their values.
 *
 * A reviewer judging whether a scene's physics is right asked to see the
 * vectors: the velocity says where a body is going, the net force why it
 * changes. The force is not summed from the scene's forces, which would miss
 * contacts and constraints, but measured: mass times the acceleration the body
 * actually has, smoothed over a few steps so a single contact impulse does not
 * fling the arrow. A box at rest on a ramp shows no force arrow, a falling one
 * shows its weight, a body on a spring shows the force swinging back and forth.
 *
 * The two are told apart by shape as well as colour: velocity is a thin line
 * with a cone, force a solid arrow with a broad shaft, so they stay distinct
 * where they overlap (on a ramp they point the same way) and for a reader who
 * does not see the colours. Each has its own switch, both on by default.
 *
 * A body with an `applied_force` also shows that force, as a solid amber
 * arrow at the same scale as the net force and under the same switch: on a
 * crate pulled against friction, the pull and the smaller net force side by
 * side are the whole of Newton's second law.
 *
 * Friction is drawn too, on a body sliding on, or held by, whatever it is
 * touching: a violet arrow, measured like the net force rather than taken
 * from the friction law, so a scene that disagrees with the theory shows it.
 * It is what the contact adds besides the push straight off the surface: mass
 * times acceleration, less gravity and the applied force, less its part along
 * the contact's normal. The normal is the engine's, for the contact pressing
 * hardest on the body at that step. Taken once from where the body started, a
 * box that slid off its ramp and came to rest on the floor showed the floor's
 * upward push as 49 N of "friction" along the ramp's tilt.
 *
 * One scale per run. Every force arrow shares one, every velocity arrow
 * another, so a 20 N arrow is half a 40 N one, and a length changes only when
 * the value does. Each was once scaled to the largest value seen so far, which
 * kept a speeding-up body's velocity arrow at the same length the whole way
 * and shrank a slowing one's: the length meant nothing a reader could tell.
 * The scale is set from the scene (its speeds, the applied forces, the
 * attractions) and from the arrows the first half second draws, then fixed;
 * the weight of the bodies is the fallback when nothing else sets it, since
 * scaled to the weight a box's 3 N of friction on a ramp was a stub; an arrow that outgrows it stops at two and a half times its
 * reach, and its label still gives the value. Each arrow's value is written at
 * its tip, in a DOM layer over the canvas (`labels`).
 *
 * Arrows are updated by reference in `useFrame`, never through React state at
 * frame rate (see `readoutStore.ts`).
 */

import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useAfterPhysicsStep } from '@react-three/rapier'
import * as THREE from 'three'

import { fieldsFor, fluidReached, isMoving, type Scene } from '@/types/spec'
import type { BodyRegistry } from '@/sim/SceneGraph'
import { halfExtents } from '@/sim/geometry'

const VELOCITY_COLOR = 0x2563eb
const FORCE_COLOR = 0xdc2626
const APPLIED_COLOR = 0xd97706
const FRICTION_COLOR = 0x7c3aed

/** The arrows' colours, for the legend beside the canvas. */
export const ARROW_COLORS = {
  velocity: '#2563eb',
  net: '#dc2626',
  applied: '#d97706',
  friction: '#7c3aed',
} as const
/** Smoothing of the measured acceleration, per step (exponential average). */
const SMOOTHING = 0.15
/** An arrow at the scale value, as a share of the camera's distance to its
 *  target (or of the visible width, in a top or side view). Short enough that
 *  a speed growing to two or three times the scale still fits in view. */
const LONGEST = 0.12
/** Below this share of the run's scale, no arrow is drawn. */
const HIDE_BELOW = 0.02
/** The scale takes in what the run shows between these times, s, then is fixed.
 *  Not from the very start: a body settling on the floor jolts, and that
 *  spike would set the scale of every force for the whole run. */
const CALIBRATE_FROM_S = 0.1
const CALIBRATE_S = 0.5
/** The longest an arrow is drawn, as a share of its reach at the scale value. */
const LONGEST_SHARE = 2.5
/** Values below these are not drawn whatever the scale: at rest is at rest. */
const MIN_SPEED = 0.01
const MIN_FORCE = 0.01

/** What `place` needs of an arrow; `THREE.ArrowHelper` and `SolidArrow` both have it. */
interface Arrow extends THREE.Object3D {
  setDirection(dir: THREE.Vector3): void
  setLength(length: number, headLength?: number, headWidth?: number): void
  dispose(): void
}

const UP = new THREE.Vector3(0, 1, 0)

/**
 * A solid arrow: a cylinder for the shaft and a cone for the head, built along
 * +y from the origin like `THREE.ArrowHelper`, with the same three methods.
 */
class SolidArrow extends THREE.Group implements Arrow {
  private readonly shaft: THREE.Mesh
  private readonly head: THREE.Mesh

  constructor(color: number, order: number) {
    super()
    const material = new THREE.MeshBasicMaterial({ color, depthTest: false, toneMapped: false })
    this.shaft = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 12).translate(0, 0.5, 0), material)
    this.head = new THREE.Mesh(new THREE.ConeGeometry(1, 1, 16).translate(0, 0.5, 0), material)
    for (const part of [this.shaft, this.head]) {
      part.renderOrder = order
      part.raycast = () => {} // never in the way of hovering the body behind
      this.add(part)
    }
  }

  setDirection(dir: THREE.Vector3): void {
    this.quaternion.setFromUnitVectors(UP, dir)
  }

  setLength(length: number, headLength = 0.2 * length, headWidth = 0.2 * headLength): void {
    const shaft = Math.max(1e-4, length - headLength)
    this.shaft.scale.set(0.35 * headWidth, shaft, 0.35 * headWidth)
    this.head.position.y = shaft
    this.head.scale.set(headWidth, headLength, headWidth)
  }

  dispose(): void {
    for (const part of [this.shaft, this.head]) part.geometry.dispose()
    ;(this.shaft.material as THREE.Material).dispose()
  }
}

interface Motion {
  v: THREE.Vector3
  a: THREE.Vector3
}

type Kind = 'v' | 'f' | 'p' | 'μ'

/** Screen offset of each kind of label from its arrow's tip, px: arrows of a
 *  body often point the same way, and the labels would sit on each other. */
const LABEL_DY: Record<Kind, number> = { v: -18, p: -4, f: 10, μ: 24 }

/**
 * The bodies a friction arrow is drawn for, when they touch something: only
 * those friction alone acts on through a contact, with no joint, field or
 * fluid, whose forces the measurement cannot take out, in a scene with a
 * floor or a fixed body to touch. Exported for the legend.
 */
export function frictionBodies(scene: Scene): Set<string> {
  const jointed = new Set(scene.joints.flatMap((j) => [j.body_a, j.body_b]))
  const surfaces = scene.ground || scene.bodies.some((b) => b.type !== 'dynamic')
  const out = new Set<string>()
  if (!surfaces) return out
  for (const b of scene.bodies) {
    if (b.type !== 'dynamic' || !b.mass_kg || jointed.has(b.id)) continue
    if (fieldsFor(scene, b.id).length > 0 || fluidReached(scene, b.id)) continue
    out.add(b.id)
  }
  return out
}

/** Surfaces this close count as touching, metres (`CONTACT_DIST` in `Readouts.tsx`). */
const CONTACT_DIST = 0.005

/** The scales a scene sets before it runs: a typical speed and a typical
 *  force, and the heaviest weight, which stands in when no force is known. */
function sceneScales(scene: Scene): { v: number; f: number; weight: number } {
  const g = Math.hypot(scene.gravity.x, scene.gravity.y, scene.gravity.z)
  let v = 0
  let f = 0
  let weight = 0
  for (const b of scene.bodies.filter(isMoving)) {
    const lv = b.linear_velocity
    v = Math.max(v, Math.hypot(lv.x, lv.y, lv.z), b.motion?.speed ?? 0)
    // What a fall to the floor would reach: a dropped ball starts at rest.
    const drop = Math.max(0, b.position.y - halfExtents(b.shape)[1])
    if (g > 0 && scene.ground) v = Math.max(v, Math.sqrt(2 * g * drop))
    if (b.type !== 'dynamic' || !b.mass_kg) continue
    weight = Math.max(weight, b.mass_kg * g)
    const a = b.applied_force
    if (a) f = Math.max(f, Math.hypot(a.x, a.y, a.z))
    for (const field of fieldsFor(scene, b.id)) {
      const s = scene.bodies.find((x) => x.id === field.source)?.position
      if (!s) continue
      const r = Math.hypot(b.position.x - s.x, b.position.y - s.y, b.position.z - s.z)
      if (r > 0) f = Math.max(f, (field.mu * b.mass_kg) / (r * r))
    }
  }
  return { v, f, weight }
}

/** A value as its label shows it: three significant figures at most. */
function show(value: number, unit: string): string {
  const a = Math.abs(value)
  return `${value.toFixed(a >= 100 ? 0 : a >= 10 ? 1 : 2)} ${unit}`
}

export function Vectors({
  scene,
  registry,
  bodies,
  showVelocity,
  showForce,
  labels,
  stopAfter = null,
}: {
  scene: Scene
  registry: BodyRegistry
  /** The moving bodies whose arrows are drawn (see `defaultArrowBodies`). */
  bodies: Set<string>
  showVelocity: boolean
  showForce: boolean
  /** A layer over the canvas that the values at the arrows' tips are written into. */
  labels?: React.RefObject<HTMLDivElement | null>
  /** The run's time limit, s, when the request named one (`stop_after_s`). */
  stopAfter?: number | null
}) {
  const ids = useMemo(
    () => scene.bodies.filter(isMoving).map((b) => b.id),
    [scene.bodies],
  )
  const kinematic = useMemo(
    () => new Set(scene.bodies.filter((b) => b.type === 'kinematic').map((b) => b.id)),
    [scene.bodies],
  )
  const applied = useMemo(
    () =>
      new Map(
        scene.bodies
          .filter((b) => b.applied_force && (b.applied_force.x || b.applied_force.y || b.applied_force.z))
          .map((b) => [b.id, new THREE.Vector3(b.applied_force!.x, b.applied_force!.y, b.applied_force!.z)]),
      ),
    [scene.bodies],
  )
  const surfaces = useMemo(() => frictionBodies(scene), [scene])
  // The normal of the contact pressing hardest on each such body, this step;
  // null while it touches nothing.
  const normals = useRef(new Map<string, THREE.Vector3 | null>())
  const gravity = useMemo(
    () => new THREE.Vector3(scene.gravity.x, scene.gravity.y, scene.gravity.z),
    [scene.gravity],
  )
  const mass = useMemo(
    () =>
      new Map(
        scene.bodies.map((b) => [
          b.id,
          (b.mass_kg ?? 0) + (b.attachments ?? []).reduce((m, p) => m + (p.mass_kg ?? 0), 0),
        ]),
      ),
    [scene.bodies],
  )

  // Arrows and their group are made together. Made in two memos, React's
  // development double call built the group twice around the same arrows,
  // and `add` moved them into the copy it then threw away: the group in the
  // scene was empty and no arrow was ever drawn.
  const { arrows, group } = useMemo(() => {
    // Drawn over the bodies: an arrow starts at the body's centre, and a box
    // on a ramp otherwise hid most of its own. The thin velocity arrow is drawn
    // over the solid force arrows, so it shows where they overlap.
    const velocity = (): Arrow => {
      const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, VELOCITY_COLOR)
      for (const part of [arrow.line, arrow.cone]) {
        ;(part.material as THREE.Material).depthTest = false
        part.renderOrder = 11
        part.raycast = () => {}
      }
      arrow.visible = false
      return arrow
    }
    const solid = (color: number, order: number): Arrow => {
      const arrow = new SolidArrow(color, order)
      arrow.visible = false
      return arrow
    }
    const arrows = new Map(
      ids.map((id) => {
        const set: Partial<Record<Kind, Arrow>> = { v: velocity(), f: solid(FORCE_COLOR, 10) }
        if (applied.has(id)) set.p = solid(APPLIED_COLOR, 9)
        if (surfaces.has(id)) set['μ'] = solid(FRICTION_COLOR, 8)
        return [id, set]
      }),
    )
    const group = new THREE.Group()
    arrows.forEach((set) => group.add(...(Object.values(set) as Arrow[])))
    return { arrows, group }
  }, [ids, applied, surfaces])
  useEffect(
    () => () => arrows.forEach((set) => (Object.values(set) as Arrow[]).forEach((a) => a.dispose())),
    [arrows],
  )

  // One label per arrow, in the layer over the canvas.
  const spans = useMemo(() => new Map<string, HTMLSpanElement>(), [])
  useEffect(() => {
    const root = labels?.current
    if (!root) return
    const made: HTMLSpanElement[] = []
    arrows.forEach((set, id) => {
      for (const kind of Object.keys(set) as Kind[]) {
        const span = document.createElement('span')
        span.className = `sim-arrow-label sim-arrow-label-${kind === 'μ' ? 'friction' : kind}`
        span.style.display = 'none'
        root.appendChild(span)
        spans.set(`${id}:${kind}`, span)
        made.push(span)
      }
    })
    return () => {
      made.forEach((s) => s.remove())
      spans.clear()
    }
  }, [arrows, labels, spans])

  const motion = useRef(new Map<string, Motion>())
  const scale = useRef({ v: 0, f: 0, weight: 0 })
  const physicsTime = useRef(0)
  useEffect(() => {
    scale.current = sceneScales(scene)
    physicsTime.current = 0
    motion.current.clear()
    normals.current.clear()
  }, [scene])

  useAfterPhysicsStep((world) => {
    const dt = world.timestep
    physicsTime.current += dt
    for (const id of ids) {
      const rb = registry.get(id)?.current
      if (!rb) continue
      const lv = rb.linvel()
      const m = motion.current.get(id)
      if (!m) {
        motion.current.set(id, { v: new THREE.Vector3(lv.x, lv.y, lv.z), a: new THREE.Vector3() })
        continue
      }
      const ax = (lv.x - m.v.x) / dt
      const ay = (lv.y - m.v.y) / dt
      const az = (lv.z - m.v.z) / dt
      m.a.set(
        m.a.x + SMOOTHING * (ax - m.a.x),
        m.a.y + SMOOTHING * (ay - m.a.y),
        m.a.z + SMOOTHING * (az - m.a.z),
      )
      m.v.set(lv.x, lv.y, lv.z)
      if (surfaces.has(id)) {
        let best: { x: number; y: number; z: number } | null = null
        let push = -1
        for (let i = 0; i < rb.numColliders(); i++) {
          const collider = rb.collider(i)
          world.contactPairsWith(collider, (other) => {
            world.contactPair(collider, other, (manifold) => {
              let touching = false
              let impulse = 0
              for (let k = 0; k < manifold.numContacts(); k++) {
                if (manifold.contactDist(k) <= CONTACT_DIST) touching = true
                impulse += manifold.contactImpulse(k)
              }
              if (touching && impulse > push) {
                push = impulse
                best = manifold.normal()
              }
            })
          })
        }
        const found = best as { x: number; y: number; z: number } | null
        normals.current.set(id, found ? new THREE.Vector3(found.x, found.y, found.z).normalize() : null)
      }
      // The scale takes in what the first half second shows, then stays.
      const t = physicsTime.current
      if (t >= CALIBRATE_FROM_S && t <= CALIBRATE_S) {
        scale.current.v = Math.max(scale.current.v, m.v.length())
        // A run of known length ends at about this speed: a crate pulled for
        // 3 s ends at 8 m/s, four times what its first half second shows,
        // and its arrow would outgrow the view.
        if (stopAfter && t + dt > CALIBRATE_S) {
          scale.current.v = Math.max(scale.current.v, m.v.length() + m.a.length() * (stopAfter - t))
        }
      }
    }
  })

  const direction = useRef(new THREE.Vector3()).current
  const target = useRef(new THREE.Vector3()).current
  const contact = useRef(new THREE.Vector3()).current
  const tip = useRef(new THREE.Vector3()).current

  useFrame(({ camera, size }) => {
    group.visible = showVelocity || showForce
    if (!group.visible) {
      spans.forEach((s) => (s.style.display = 'none'))
      return
    }
    target.set(scene.camera.target.x, scene.camera.target.y, scene.camera.target.z)
    // A top or side view is orthographic: its camera stands far off so as not
    // to clip, and its distance says nothing about what is in view. Scaled
    // from it, arrows ran off the screen; the visible width is the measure.
    const reach =
      camera instanceof THREE.OrthographicCamera
        ? LONGEST * (Math.max(size.width, size.height) / camera.zoom)
        : LONGEST * camera.position.distanceTo(target)
    // The forces drawn while the scale is still open widen it: the net force,
    // the pull and friction alike.
    const calibrating = physicsTime.current >= CALIBRATE_FROM_S && physicsTime.current <= CALIBRATE_S
    const { v: vScale } = scale.current
    const fScale = scale.current.f || scale.current.weight

    for (const id of ids) {
      const rb = registry.get(id)?.current
      const m = motion.current.get(id)
      const set = arrows.get(id)
      if (!rb || !m || !set) continue
      const p = rb.translation()
      const shown = bodies.has(id)
      const kg = mass.get(id) ?? 0

      place('v', id, set.v, p, m.v, m.v.length(), vScale, shown && showVelocity, 'm/s')
      // No force acts on a body following a given motion: its acceleration
      // is the motion's, and an arrow there would claim a force that is not.
      place('f', id, set.f, p, m.a, m.a.length() * kg, fScale, shown && showForce && !kinematic.has(id), 'N')
      const pull = applied.get(id)
      if (set.p && pull) place('p', id, set.p, p, pull, pull.length(), fScale, shown && showForce, 'N')
      const normal = normals.current.get(id)
      if (set['μ'] && !normal) place('μ', id, set['μ'], p, contact, 0, fScale, false, 'N')
      if (set['μ'] && normal) {
        // What the contact adds, m a - m g - F, less its push along the normal.
        contact.copy(m.a).multiplyScalar(kg).addScaledVector(gravity, -kg)
        if (pull) contact.sub(pull)
        contact.addScaledVector(normal, -contact.dot(normal))
        place('μ', id, set['μ'], p, contact, contact.length(), fScale, shown && showForce, 'N')
      }
    }

    function place(
      kind: Kind,
      id: string,
      arrow: Arrow | undefined,
      at: { x: number; y: number; z: number },
      along: THREE.Vector3,
      value: number,
      unit: number,
      visible: boolean,
      symbol: string,
    ) {
      const span = spans.get(`${id}:${kind}`)
      if (!arrow) return
      if (calibrating && symbol === 'N') scale.current.f = Math.max(scale.current.f, value)
      const floor = symbol === 'N' ? MIN_FORCE : MIN_SPEED
      if (!visible || unit <= 0 || value < Math.max(HIDE_BELOW * unit, floor)) {
        arrow.visible = false
        if (span) span.style.display = 'none'
        return
      }
      arrow.visible = true
      arrow.position.set(at.x, at.y, at.z)
      direction.copy(along).normalize()
      arrow.setDirection(direction)
      const length = Math.min(LONGEST_SHARE * reach, Math.max(0.05, (reach * value) / unit))
      arrow.setLength(length, Math.min(0.3 * length, 0.25 * reach), Math.min(0.15 * length, 0.12 * reach))
      if (!span) return
      tip.set(at.x, at.y, at.z).addScaledVector(direction, length).project(camera)
      if (tip.z > 1) {
        span.style.display = 'none'
        return
      }
      span.style.display = ''
      span.textContent = show(value, symbol)
      span.style.transform =
        `translate(${((tip.x + 1) / 2) * size.width + 6}px, ${((1 - tip.y) / 2) * size.height + LABEL_DY[kind]}px)`
    }
  })

  return <primitive object={group} />
}
