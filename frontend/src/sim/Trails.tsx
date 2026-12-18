/**
 * Dashed trails behind bodies that travel on a curved path.
 *
 * A curved path is the one thing a still frame cannot show. An orbit, a
 * pendulum's arc and a projectile's parabola are all *shapes*, and the shape is
 * the physics — that a bound orbit closes on itself, that a projectile is a
 * parabola and not a triangle. Watching a dot move traces that shape only in
 * the viewer's memory; drawing it puts it on the screen where it can be
 * compared with the prediction beside it.
 *
 * Three deliberate choices:
 *
 * **Dashed, not solid.** A solid line reads as a rod, a track, or a wire — a
 * thing in the scene that the body is running along. It is not: it is a record
 * of where the body has been, and the gaps say so.
 *
 * **A viewer control, not a spec field.** Whether to draw the path is a way of
 * looking at a scene, like where the camera stands. Putting it in the schema
 * would add another field for the generator to get wrong, another binding for
 * the validator to check, and a difference between the two generation
 * strategies that has nothing to do with physics.
 *
 * **Nothing here goes through React state.** Positions are written straight
 * into the geometry's buffers and visibility straight onto the `Line` object.
 * Re-rendering this component at frame rate would re-render the scene, and a
 * re-render re-applies every body's `linearVelocity` prop — which presents as
 * gravity switching off mid-flight. See the note in `readoutStore.ts`; this is
 * the same trap.
 */

import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'

import { isMoving, vec3Rad, type Body, type Scene } from '@/types/spec'
import type { BodyRegistry } from '@/sim/SceneGraph'

// Reused every sample for every body: allocating three vectors thirty times a
// second per body is avoidable garbage in the animation loop.
const SCRATCH = new THREE.Vector3()
const SCRATCH_T = new THREE.Vector3()
const SCRATCH_Q = new THREE.Quaternion()

/** Samples per second. Fast enough for a smooth curve, slow enough that a long
 *  orbit still fits in the buffer. */
const SAMPLE_HZ = 30
/**
 * Points kept per body. At 30 Hz this is a little over two minutes of history.
 *
 * Sized by the *slowest* orbit a scene contains, not the fastest: a trail that
 * is truncated before its body comes round again never shows a closed curve,
 * which is the one thing an orbit's trail is for. A solar system is where this
 * bites — its outer planets take minutes per orbit while its moons take
 * seconds. Raise it if an outer body's path still stops short; the cost is
 * 16 bytes per point per dynamic body, so even a dozen bodies at this size is
 * under a megabyte.
 */
const MAX_POINTS = 4000
/** How much of the buffer is discarded when it fills. Compacting in blocks
 *  costs one array copy every few hundred samples rather than one per sample. */
const COMPACT_FRACTION = 0.25
/** Samples closer together than this are dropped: a body at rest would
 *  otherwise spend the whole buffer on a single point. */
const MIN_STEP_M = 1e-3

/**
 * How far a path must bow away from its own longest axis before it counts as
 * curved, as a fraction of that axis.
 *
 * Judged from the path rather than from the spec, because the spec cannot tell
 * you. A ball rolling along the ground has gravity acting on it and moves in a
 * straight line; a box on a ramp is accelerating and moves in a straight line;
 * a body in a force field is on a conic and does not. Contact decides most of
 * it, and contact is only known once the scene is running.
 */
const CURVE_TOLERANCE = 0.02
/** Below this the body has not gone far enough for the test to mean anything. */
const MIN_TRAVEL_M = 0.05

/**
 * Dash length as a fraction of the path's own longest axis.
 *
 * Scaled per body rather than fixed, because one scene now spans both. A solar
 * system puts a planet on an 8 m orbit and its moon on a 0.3 m one; a dash
 * length that reads well on the planet swallows the moon's orbit in four
 * strokes, and one that suits the moon turns the planet's into a solid line.
 * A fraction of each body's own span gives both the same number of dashes.
 */
const DASH_OF_SPAN = 0.035
/** Dashes stop shrinking here, or a nearly-stationary body renders as fuzz. */
const MIN_DASH_M = 0.01

/**
 * Where on a body the trail is drawn from.
 *
 * The body's own origin is the wrong answer for the one assembly that most
 * wants a trail. A pendulum is a *rod* carrying a bob, and the schema makes
 * the bob an attachment rather than a second body, so the rigid body's origin
 * is the middle of the rod — half way up the arc, close enough to the pivot
 * that the drawn path looks like it belongs to the hinge rather than to the
 * weight swinging below it. What a learner means by "the pendulum's path" is
 * the bob's path.
 *
 * So the trail is drawn from the furthest attachment, in the body's own frame,
 * and rotates with it. A body with no attachments traces its own centre, which
 * is right for a sliding box or a planet.
 */
function tracedOffset(body: Body): THREE.Vector3 {
  let best = new THREE.Vector3()
  let furthest = 0
  for (const part of body.attachments ?? []) {
    const d = Math.hypot(part.offset.x, part.offset.y, part.offset.z)
    if (d > furthest) {
      furthest = d
      best = new THREE.Vector3(part.offset.x, part.offset.y, part.offset.z)
    }
  }
  return best
}

type Trail = {
  bodyId: string
  /** Point traced, in the body's frame — see `tracedOffset`. */
  offset: THREE.Vector3
  positions: Float32Array
  distances: Float32Array
  count: number
  /** Total path length, so dash spacing stays even as the trail grows. */
  travelled: number
  /** Latched: once a path has been seen to curve it stays drawn, so a
   *  pendulum at the top of its swing does not blink out. */
  curved: boolean
  geometry: THREE.BufferGeometry
  line: THREE.Line
}

export function Trails({
  scene,
  registry,
  visible,
  onCurvedPath,
}: {
  scene: Scene
  registry: BodyRegistry
  visible: boolean
  /** Called once, when the first body in the scene is seen to travel on a
   *  curve. Lets the parent show a control that would otherwise do nothing. */
  onCurvedPath?: () => void
}) {
  // One trail per dynamic body, built once per scene. Fixed bodies do not
  // move, and a trail for a wall is a line of length zero.
  const trails = useMemo<Trail[]>(() => {
    return scene.bodies
      .filter(isMoving)
      .map((body) => {
        const positions = new Float32Array(MAX_POINTS * 3)
        const distances = new Float32Array(MAX_POINTS)
        const geometry = new THREE.BufferGeometry()
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
        // `lineDistance` is what `LineDashedMaterial` reads. Normally it comes
        // from `computeLineDistances()`, which walks the whole buffer; the
        // trail only ever grows at one end, so it is cheaper to carry the
        // running total forward as each point is appended.
        geometry.setAttribute('lineDistance', new THREE.BufferAttribute(distances, 1))
        geometry.setDrawRange(0, 0)

        const material = new THREE.LineDashedMaterial({
          color: new THREE.Color(body.color || '#0077ff'),
          // Resized from the path itself as it is drawn — see `DASH_OF_SPAN`.
          // These are only what the first few frames use.
          dashSize: 0.1,
          gapSize: 0.075,
          transparent: true,
          opacity: 0.85,
          // Trails are annotation: they should not hide the bodies they
          // describe, nor be hidden by them.
          depthWrite: false,
        })

        const line = new THREE.Line(geometry, material)
        line.frustumCulled = false
        line.visible = false
        // Seeded with where the traced point starts. The first frame carries
        // the mount cost and the world has stepped by then: a hiker walking at
        // 140 m/s had covered 40 m of its route before its trail began.
        const offset = tracedOffset(body)
        const start = offset
          .clone()
          .applyEuler(new THREE.Euler(...vec3Rad(body.rotation_deg)))
          .add(new THREE.Vector3(body.position.x, body.position.y, body.position.z))
        positions.set([start.x, start.y, start.z], 0)
        return {
          bodyId: body.id,
          offset,
          positions,
          distances,
          count: 1,
          travelled: 0,
          curved: false,
          geometry,
          line,
        }
      })
  }, [scene])

  const sinceSample = useRef(0)

  useFrame((_, delta) => {
    // Sampling continues while the trails are hidden, and only the drawing
    // stops. The toggle that hides them is itself shown only once there is a
    // curved path to show, so a version that stopped looking while switched
    // off would remove its own way back on: turn the paths off, change a
    // slider, and the control is gone because nothing measured anything.
    sinceSample.current += delta
    if (sinceSample.current < 1 / SAMPLE_HZ) {
      for (const trail of trails) trail.line.visible = visible && trail.curved
      return
    }
    sinceSample.current = 0

    for (const trail of trails) {
      const rb = registry.get(trail.bodyId)?.current
      if (!rb) continue

      // The traced point rides with the body, so the offset has to be turned
      // by the body's current rotation before it is added.
      const t = rb.translation()
      const p = SCRATCH.copy(trail.offset)
        .applyQuaternion(SCRATCH_Q.copy(rb.rotation() as THREE.Quaternion))
        .add(SCRATCH_T.set(t.x, t.y, t.z))

      const i = trail.count
      if (i > 0) {
        const px = trail.positions[(i - 1) * 3]
        const py = trail.positions[(i - 1) * 3 + 1]
        const pz = trail.positions[(i - 1) * 3 + 2]
        const step = Math.hypot(p.x - px, p.y - py, p.z - pz)
        if (step < MIN_STEP_M) {
          trail.line.visible = visible && trail.curved
          continue
        }
        trail.travelled += step
        trail.distances[i] = trail.distances[i - 1] + step
      } else {
        trail.distances[0] = 0
      }

      trail.positions[i * 3] = p.x
      trail.positions[i * 3 + 1] = p.y
      trail.positions[i * 3 + 2] = p.z
      trail.count++

      if (trail.count >= MAX_POINTS) compact(trail)

      trail.geometry.setDrawRange(0, trail.count)
      trail.geometry.attributes.position.needsUpdate = true
      trail.geometry.attributes.lineDistance.needsUpdate = true
      // The bounding sphere is computed once from an empty buffer otherwise,
      // and the line vanishes as soon as the camera moves.
      trail.geometry.computeBoundingSphere()

      // The path's extent answers two questions at once: whether it has bowed
      // away from a straight line, and how long its dashes should be.
      const shape = pathShape(trail)
      if (shape !== null) {
        if (!trail.curved) {
          trail.curved = shape.bow > CURVE_TOLERANCE * shape.span
          // Announced once, the first time any path in the scene turns out to
          // be curved. `curved` latches, so this fires at most once per body
          // and then never again — which is what makes it safe to route
          // through React state at all.
          if (trail.curved) onCurvedPath?.()
        }
        const dash = Math.max(MIN_DASH_M, shape.span * DASH_OF_SPAN)
        const material = trail.line.material as THREE.LineDashedMaterial
        if (Math.abs(material.dashSize - dash) > dash * 0.05) {
          material.dashSize = dash
          material.gapSize = dash * 0.75
        }
      }
      trail.line.visible = visible && trail.curved
    }
  })

  return (
    <>
      {trails.map((trail) => (
        <primitive key={trail.bodyId} object={trail.line} />
      ))}
    </>
  )
}

/**
 * Drop the oldest quarter of the buffer, keeping the newest points.
 *
 * A ring buffer would avoid the copy but draws a spurious segment across the
 * scene from the newest point back to the oldest, every time it wraps. The
 * copy happens once every few hundred samples and is invisible.
 */
function compact(trail: Trail): void {
  const drop = Math.floor(MAX_POINTS * COMPACT_FRACTION)
  const keep = trail.count - drop
  trail.positions.copyWithin(0, drop * 3, trail.count * 3)
  trail.distances.copyWithin(0, drop, trail.count)
  trail.count = keep
}

/**
 * The extent of a path and how far it bows away from its own longest axis.
 *
 * Measured against the longest axis — the most widely separated pair of
 * sampled points — rather than against the chord from first to last. The chord
 * is the obvious choice and it is wrong, in a way worth recording: a mass
 * oscillating on a spring returns to where it started, which makes its chord
 * nearly zero and any test built on it declare a dead-straight path curved.
 * Against the longest axis the same oscillation has every point *on* the axis
 * and is correctly read as straight, while a circle has its far side a full
 * radius off it.
 *
 * Judged from the path rather than from the spec, because the spec cannot tell
 * you. A ball rolling along the ground has gravity acting on it and moves in a
 * straight line; a box on a ramp is accelerating and moves in a straight line;
 * a body in a force field is on a conic and does not. Contact decides most of
 * it, and contact is only known once the scene is running.
 *
 * `null` while the path is too short to say anything about.
 */
function pathShape(trail: Trail): { span: number; bow: number } | null {
  if (trail.count < 8 || trail.travelled < MIN_TRAVEL_M) return null

  // A fixed number of probes, so the cost does not grow with the trail.
  const probes = 16
  const last = trail.count - 1
  const px: number[] = []
  const py: number[] = []
  const pz: number[] = []
  for (let k = 0; k <= probes; k++) {
    const i = Math.round((k / probes) * last)
    px.push(trail.positions[i * 3])
    py.push(trail.positions[i * 3 + 1])
    pz.push(trail.positions[i * 3 + 2])
  }

  // The longest axis the path spans.
  let a = 0
  let b = 0
  let span = 0
  for (let i = 0; i < px.length; i++) {
    for (let j = i + 1; j < px.length; j++) {
      const d = Math.hypot(px[j] - px[i], py[j] - py[i], pz[j] - pz[i])
      if (d > span) {
        span = d
        a = i
        b = j
      }
    }
  }
  if (span <= 0) return null

  const dx = (px[b] - px[a]) / span
  const dy = (py[b] - py[a]) / span
  const dz = (pz[b] - pz[a]) / span

  let bow = 0
  for (let i = 0; i < px.length; i++) {
    const vx = px[i] - px[a]
    const vy = py[i] - py[a]
    const vz = pz[i] - pz[a]
    const along = vx * dx + vy * dy + vz * dz
    bow = Math.max(bow, Math.hypot(vx - along * dx, vy - along * dy, vz - along * dz))
  }
  return { span, bow }
}
