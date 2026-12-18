/**
 * Live measurements next to their analytic predictions.
 *
 * This does double duty. For the student it is the pedagogical payload — a
 * number ticking along beside what theory says it should be is the whole point
 * of an interactive simulation. For the thesis it is the measurement channel:
 * `window.__simReadouts` is what Playwright reads to score physical
 * correctness in `eval/score_physics.py`.
 */

import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useAfterPhysicsStep } from '@react-three/rapier'
import { fieldFor, fluidReached, lawsOf, type Readout, type Scene, type SimulationSpec } from '@/types/spec'
import type { BodyRegistry } from '@/sim/SceneGraph'
import { halfExtents, shapeVolume, submergedVolume } from '@/sim/geometry'
import { bodiesOfLaw, predict, predictAll, type Prediction } from '@/sim/analytic'
import { useReadoutFrame, type ReadoutFrame, type ReadoutStore } from '@/sim/readoutStore'
import { MOMENT_TAG, MomentTracker, type BodyObservation } from '@/sim/heldReadouts'
import { headingDeg, pathDuration } from '@/sim/motion'
import { liveEnergy, liveKinetic, liveMomentumX } from '@/sim/energy'
import { LiveCheck, type BodyState, type CheckResult, type CheckSetup } from '@/sim/liveChecks'

export interface ReadoutSample {
  label: string
  /** NaN for a held readout whose moment has not come yet. */
  value: number
  unit: string | null
  /** For a held readout, the moment it was taken ("at impact"). */
  tag?: string
}

declare global {
  interface Window {
    /** Set once the first frame has rendered. */
    __simReady?: boolean
    /** Label -> current value, updated every frame. */
    __simReadouts?: Record<string, number>
    /** Wall-clock seconds since the physics world was (re)built. */
    __simTime?: number
    /** The analytic prediction for the declared law, if any. */
    __simPrediction?: Prediction | null
    /** Runtime errors captured from the scene. */
    __simErrors?: string[]
    /**
     * Timestamped history of every sample.
     *
     * A single reading taken at a wall-clock deadline is not enough to score
     * most laws: a projectile has already landed and rolled past its true
     * range, and a period cannot be seen in an instantaneous value at all.
     * With the series the scorer picks its own moment — or measures across
     * moments — after the fact.
     */
    __simSeries?: { t: number; values: Record<string, number> }[]
    /**
     * What each readout label actually measures.
     *
     * Labels are author-chosen prose — "Box speed", "v₂", "Cart 1 velocity" —
     * so a scorer that matches on them is guessing. The spec already declares
     * `quantity` and `body` for every readout; publishing that lets the
     * harness match semantically instead.
     */
    __simReadoutDefs?: { label: string; quantity: string; body: string | null; at: string }[]
    /** The run's time limit, seconds, when the request named one. */
    __simStopAfter?: number | null
    /** One prediction per declared law, the main one first. */
    __simPredictions?: (Prediction | null)[]
    /** The live check of each declared law, in the same order. */
    __simLawChecks?: (CheckResult | null)[]
  }
}

/** Bounded so a long-running scene cannot grow the array without limit. */
/**
 * Samples kept in `window.__simSeries`, the record the evaluation harness
 * measures from.
 *
 * At 20 Hz this is three minutes. It was one, which was enough until a scenario
 * arrived whose period is longer than a few seconds: the reference orbit takes
 * 39 s, needs about 70 s to cross its mean twice, and the series stopped at 60.
 * The harness then had a scene that rendered perfectly and no measurable
 * period, and reported it as unmeasurable rather than as right or wrong.
 */
const MAX_SERIES_SAMPLES = 3600

/** What `measure` needs besides the world: the run's clock and where each body began. */
interface MeasureContext {
  /** Physics time since the world was built, seconds. */
  t: number
  starts: Map<string, { x: number; y: number; z: number }>
  /** Distance each body has travelled so far, added up step by step. */
  travelled: Map<string, number>
  /** Each body's acceleration, from the change in its velocity over a step,
   *  smoothed over a few steps so one contact impulse does not spike it. */
  acceleration: Map<string, { x: number; y: number; z: number }>
}

/** Smoothing of the measured acceleration, per step (exponential average). */
const ACCELERATION_SMOOTHING = 0.25

function measure(
  readout: Readout,
  scene: Scene,
  registry: BodyRegistry,
  ctx: MeasureContext,
): number {
  if (readout.quantity === 'time') return ctx.t

  // Energy and momentum of one body, or of every dynamic body when none is
  // named: the totals a conservation law is about.
  if (readout.quantity === 'mechanical_energy' || readout.quantity === 'momentum_x') {
    const ids = readout.body
      ? [readout.body]
      : scene.bodies.filter((b) => b.type === 'dynamic').map((b) => b.id)
    return readout.quantity === 'mechanical_energy'
      ? liveEnergy(scene, registry, ids)
      : liveMomentumX(scene, registry, ids)
  }

  // Scene-wide quantities are summed over the dynamic bodies.
  if (!readout.body) {
    if (readout.quantity === 'momentum' || readout.quantity === 'kinetic_energy') {
      let total = 0
      for (const body of scene.bodies) {
        const rb = registry.get(body.id)?.current
        if (!rb || body.type !== 'dynamic') continue
        const v = rb.linvel()
        const m = body.mass_kg ?? 0
        total += readout.quantity === 'momentum'
          ? m * v.x
          : 0.5 * m * (v.x * v.x + v.y * v.y + v.z * v.z)
      }
      return total
    }
    return 0
  }

  const rb = registry.get(readout.body)?.current
  if (!rb) return 0
  const p = rb.translation()
  const v = rb.linvel()
  const mass = scene.bodies.find((b) => b.id === readout.body)?.mass_kg ?? 0

  // Orbital quantities are measured from the attracting body, not the world
  // origin. Reading them off absolute coordinates happens to work when the
  // primary sits at (0,0,0) and silently reports nonsense as soon as it does
  // not — and where the primary sits is a framing choice the model makes
  // freely.
  if (readout.quantity === 'radius' || readout.quantity === 'orbital_speed') {
    const field = fieldFor(scene, readout.body)
    const centre = field
      ? registry.get(field.source)?.current?.translation() ?? ORIGIN
      : ORIGIN
    // Relative to the source's own motion: a moon's absolute speed is
    // dominated by the planet carrying it round the star, so an absolute
    // reading reports a number belonging to no orbit anyone is watching.
    const centreVel = field
      ? registry.get(field.source)?.current?.linvel() ?? ORIGIN
      : ORIGIN
    return readout.quantity === 'radius'
      ? Math.hypot(p.x - centre.x, p.y - centre.y, p.z - centre.z)
      : Math.hypot(v.x - centreVel.x, v.y - centreVel.y, v.z - centreVel.z)
  }

  // Fluid quantities need the region the body is over and the shape's own
  // geometry, neither of which the rigid body knows about.
  if (readout.quantity === 'submerged_fraction' || readout.quantity === 'depth') {
    const region = fluidReached(scene, readout.body)
    if (!region || !overFluid(region, p)) return 0
    const surfaceY = region.center.y + region.half_extents.y
    const body = scene.bodies.find((b) => b.id === readout.body)
    if (!body) return 0
    if (readout.quantity === 'depth') return surfaceY - p.y
    const total = shapeVolume(body.shape)
    if (total <= 0) return 0
    return submergedVolume(body.shape, surfaceY - p.y).volume / total
  }

  if (readout.quantity === 'path_length') {
    // A route walked at a steady speed covers speed × time exactly; adding
    // up steps as chords cut each corner and read 699.3 m of a 700 m walk.
    const walker = scene.bodies.find((b) => b.id === readout.body)
    if (walker?.motion?.kind === 'path' && walker.motion.speed) {
      return Math.min(ctx.t, pathDuration(walker.motion)) * walker.motion.speed
    }
    return ctx.travelled.get(readout.body) ?? 0
  }

  if (readout.quantity === 'heading_deg') {
    const start = ctx.starts.get(readout.body) ?? p
    return headingDeg([p.x - start.x, p.y - start.y, p.z - start.z], readout.plane ?? 'xy')
  }

  if (readout.quantity === 'separation' || readout.quantity === 'relative_speed') {
    const other = readout.other ? registry.get(readout.other)?.current : null
    if (!other) return 0
    if (readout.quantity === 'separation') {
      const q = other.translation()
      return Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z)
    }
    const w = other.linvel()
    return Math.hypot(v.x - w.x, v.y - w.y, v.z - w.z)
  }

  if (readout.quantity === 'acceleration' || readout.quantity === 'acceleration_x') {
    const a = ctx.acceleration.get(readout.body) ?? ORIGIN
    return readout.quantity === 'acceleration_x' ? a.x : Math.hypot(a.x, a.y, a.z)
  }

  if (
    readout.quantity === 'displacement_x' ||
    readout.quantity === 'displacement_y' ||
    readout.quantity === 'distance'
  ) {
    const start = ctx.starts.get(readout.body) ?? p
    const dx = p.x - start.x
    const dy = p.y - start.y
    const dz = p.z - start.z
    if (readout.quantity === 'displacement_x') return dx
    if (readout.quantity === 'displacement_y') return dy
    return Math.hypot(dx, dy, dz)
  }

  switch (readout.quantity) {
    case 'speed':
      return Math.hypot(v.x, v.y, v.z)
    case 'velocity_x':
      return v.x
    case 'velocity_y':
      return v.y
    case 'position_x':
      return p.x
    case 'position_y':
    case 'height':
      return p.y
    case 'momentum':
      return mass * v.x
    case 'kinetic_energy':
      return 0.5 * mass * (v.x * v.x + v.y * v.y + v.z * v.z)
    default:
      return 0
  }
}

/** Stand-in centre for a scene with no force field. */
const ORIGIN = { x: 0, y: 0, z: 0 }

/**
 * Samples the physics world each frame. Lives inside `<Canvas>` because
 * `useFrame` requires it; publishes outward through a callback and `window`.
 */
export function ReadoutSampler({
  spec,
  registry,
  onSample,
  sampleHz = 20,
  ended = null,
}: {
  spec: SimulationSpec
  registry: BodyRegistry
  onSample: (frame: ReadoutFrame) => void
  sampleHz?: number
  /** When the run ended (physics time), at rest or at its time limit; null
   *  while it runs. Readouts held at `end` take their values then. */
  ended?: number | null
}) {
  const elapsed = useRef(0)
  const sinceLastPublish = useRef(0)
  // Physics time, advanced by each step's own length. `elapsed` is the render
  // clock, which runs on while the world is paused and jitters with the frame
  // rate; a flight time read off it would be neither.
  const physicsTime = useRef(0)
  const starts = useRef(new Map<string, { x: number; y: number; z: number }>())
  const ctx = useMemo<MeasureContext>(
    () => ({ t: 0, starts: starts.current, travelled: new Map(), acceleration: new Map() }),
    [],
  )
  // Bodies whose distance travelled some readout shows, and where each was last step.
  const travellers = useMemo(
    () => [...new Set(spec.readouts.filter((r) => r.quantity === 'path_length' && r.body).map((r) => r.body!))],
    [spec],
  )
  const lastPosition = useRef(new Map<string, { x: number; y: number; z: number }>())
  // Bodies whose acceleration some readout shows, and their velocity last step.
  const accelerating = useMemo(
    () => [
      ...new Set(
        spec.readouts
          .filter((r) => (r.quantity === 'acceleration' || r.quantity === 'acceleration_x') && r.body)
          .map((r) => r.body!),
      ),
    ],
    [spec],
  )
  const lastVelocity = useRef(new Map<string, { x: number; y: number; z: number }>())

  // A fresh tracker per world: the parent remounts this component whenever the
  // world is rebuilt, so held values never outlive the run they belong to.
  const tracker = useMemo(
    () =>
      new MomentTracker(
        spec.readouts.map((r) => ({ key: r.label, moment: r.at ?? 'live', body: r.body })),
      ),
    [spec],
  )
  // The bodies whose impact, top or rest some readout waits for.
  const watched = useMemo(
    () => [
      ...new Set(
        spec.readouts
          .filter((r) => r.body && (r.at === 'impact' || r.at === 'peak' || r.at === 'rest'))
          .map((r) => r.body as string),
      ),
    ],
    [spec],
  )

  // One live check per declared law, and the bodies each one watches.
  const laws = useMemo(() => {
    const predictions = predictAll(spec)
    return lawsOf(spec).map((ep, i) => {
      const prediction = predictions[i]
      if (!prediction) return null
      const setup = checkSetup(spec, ep.law, ep.tolerance, prediction)
      const system = ep.law === 'energy_conservation' || ep.law === 'momentum_total'
      const observed = system
        ? bodiesOfLaw(ep)
        : [setup.body, setup.other].filter((b): b is string => Boolean(b))
      return { check: new LiveCheck(setup), law: ep.law, observed, system: system ? bodiesOfLaw(ep) : null }
    })
  }, [spec])
  const lawBodies = useMemo(
    () => [...new Set(laws.flatMap((l) => (l ? l.observed : [])))],
    [laws],
  )
  // The first new contact of every body a law watches, found as held readouts
  // find theirs: a tracker holding the time of each body's impact.
  const impacts = useMemo(
    () => new MomentTracker(lawBodies.map((id) => ({ key: `impact:${id}`, moment: 'impact', body: id }))),
    [lawBodies],
  )
  const contactBodies = useMemo(() => [...new Set([...watched, ...lawBodies])], [watched, lawBodies])

  const current = () => {
    ctx.t = physicsTime.current
    const values: Record<string, number> = {}
    for (const r of spec.readouts) values[r.label] = measure(r, spec.scene, registry, ctx)
    return values
  }

  useEffect(() => {
    // A remount means the world was rebuilt: reset the clock so a readout of
    // "time to land" refers to this run, not the previous one.
    elapsed.current = 0
    physicsTime.current = 0
    window.__simTime = 0
    window.__simReady = false
    window.__simSeries = []
    window.__simPrediction = predict(spec)
    window.__simPredictions = predictAll(spec)
    window.__simLawChecks = laws.map((l) => (l ? l.check.value : null))
    window.__simStopAfter = spec.stop_after_s ?? null
    window.__simReadoutDefs = spec.readouts.map((r) => ({
      label: r.label,
      quantity: r.quantity,
      body: r.body,
      at: r.at ?? 'live',
    }))
  }, [spec])

  // The scene's initial state, published before a single frame has run. This
  // is the launch point a displacement is measured against, and the only
  // moment it can be read exactly.
  useEffect(() => {
    starts.current.clear()
    ctx.travelled.clear()
    ctx.acceleration.clear()
    lastPosition.current.clear()
    lastVelocity.current.clear()
    for (const body of spec.scene.bodies) {
      const rb = registry.get(body.id)?.current
      if (rb) {
        const p = rb.translation()
        starts.current.set(body.id, { x: p.x, y: p.y, z: p.z })
        // Distance travelled is counted from here, so the first step counts.
        lastPosition.current.set(body.id, { x: p.x, y: p.y, z: p.z })
      }
    }
    const initial = current()
    tracker.begin(initial)
    const published = publishable(initial)
    window.__simReadouts = published
    window.__simSeries = [{ t: 0, values: published }]
    // The panel and the plots get the opening sample too: the first frame can
    // carry the whole mount cost, and the plots then began at 0.28 s.
    onSample({
      samples: spec.readouts.map((r) => {
        const moment = r.at ?? 'live'
        return moment === 'live'
          ? { label: r.label, value: initial[r.label], unit: r.unit }
          : { label: r.label, value: Number.NaN, unit: r.unit, tag: MOMENT_TAG[moment] }
      }),
      checks: [],
      t: 0,
      marks: [],
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spec, tracker])

  // Live readouts as measured; held ones only once their moment has come, so
  // the harness never mistakes a value still waiting for a measurement.
  const publishable = (live: Record<string, number>) => {
    const out: Record<string, number> = {}
    for (const r of spec.readouts) {
      if ((r.at ?? 'live') === 'live') {
        out[r.label] = live[r.label]
      } else {
        const held = tracker.value(r.label)
        if (held !== undefined) out[r.label] = held
      }
    }
    return out
  }

  useAfterPhysicsStep((world) => {
    physicsTime.current += world.timestep
    for (const id of travellers) {
      const rb = registry.get(id)?.current
      if (!rb) continue
      const p = rb.translation()
      const last = lastPosition.current.get(id)
      if (last) ctx.travelled.set(id, (ctx.travelled.get(id) ?? 0) + Math.hypot(p.x - last.x, p.y - last.y, p.z - last.z))
      lastPosition.current.set(id, { x: p.x, y: p.y, z: p.z })
    }
    for (const id of accelerating) {
      const rb = registry.get(id)?.current
      if (!rb) continue
      const v = rb.linvel()
      const last = lastVelocity.current.get(id)
      lastVelocity.current.set(id, { x: v.x, y: v.y, z: v.z })
      if (!last || world.timestep <= 0) continue
      const raw = {
        x: (v.x - last.x) / world.timestep,
        y: (v.y - last.y) / world.timestep,
        z: (v.z - last.z) / world.timestep,
      }
      const prev = ctx.acceleration.get(id)
      ctx.acceleration.set(
        id,
        prev
          ? {
              x: prev.x + ACCELERATION_SMOOTHING * (raw.x - prev.x),
              y: prev.y + ACCELERATION_SMOOTHING * (raw.y - prev.y),
              z: prev.z + ACCELERATION_SMOOTHING * (raw.z - prev.z),
            }
          : raw,
      )
    }
    if (!tracker.active && laws.every((l) => l === null)) return

    const bodies: Record<string, BodyObservation> = {}
    for (const id of contactBodies) {
      const rb = registry.get(id)?.current
      const body = spec.scene.bodies.find((b) => b.id === id)
      if (!rb || !body) continue
      const v = rb.linvel()
      const p = rb.translation()

      // What it touches: every other body any of its colliders is in actual
      // contact with. `contactPairsWith` also lists pairs that are merely
      // close, so each manifold is checked for a point at (or inside) the
      // surface. The other side is named by its rigid body's handle, which
      // also covers the ground, a body no readout ever names.
      const touching = new Set<string>()
      for (let i = 0; i < rb.numColliders(); i++) {
        const collider = rb.collider(i)
        world.contactPairsWith(collider, (other) => {
          world.contactPair(collider, other, (manifold) => {
            for (let k = 0; k < manifold.numContacts(); k++) {
              if (manifold.contactDist(k) <= CONTACT_DIST) {
                touching.add(`body:${other.parent()?.handle ?? `collider:${other.handle}`}`)
              }
            }
          })
        })
      }

      // Entering a fluid is a contact too: a stone thrown into a pool touches
      // no collider, but its flight ends at the surface.
      const [, hy] = halfExtents(body.shape)
      for (const region of spec.scene.fluid_regions ?? []) {
        const inside =
          Math.abs(p.x - region.center.x) <= region.half_extents.x &&
          Math.abs(p.z - region.center.z) <= region.half_extents.z &&
          p.y - hy < region.center.y + region.half_extents.y &&
          p.y + hy > region.center.y - region.half_extents.y
        if (inside) touching.add(`fluid:${region.id}`)
      }

      bodies[id] = { touching: [...touching], vy: v.y, speed: Math.hypot(v.x, v.y, v.z) }
    }

    const t = physicsTime.current
    if (tracker.active) tracker.step(t, bodies, current())

    if (laws.every((l) => l === null)) return
    const before = new Set(lawBodies.filter((id) => impacts.value(`impact:${id}`) !== undefined))
    impacts.step(t, bodies, Object.fromEntries(lawBodies.map((id) => [`impact:${id}`, t])))
    const states: Record<string, BodyState> = {}
    for (const id of lawBodies) {
      const state = bodyState(spec.scene, registry, id)
      if (!state) continue
      state.impact = !before.has(id) && impacts.value(`impact:${id}`) !== undefined
      states[id] = state
    }
    for (const l of laws) {
      if (!l) continue
      const total = l.system
        ? l.law === 'energy_conservation'
          ? { value: liveEnergy(spec.scene, registry, l.system), scale: liveKinetic(spec.scene, registry, l.system) }
          : { value: liveMomentumX(spec.scene, registry, l.system), scale: momentumScale(spec.scene, registry, l.system) }
        : undefined
      l.check.step({ t, bodies: states, total })
    }
  })

  // The world is paused from the moment the run ends, so the values now are
  // the values at the end; the next published frame carries them.
  useEffect(() => {
    if (ended !== null) tracker.end(ended, current())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ended, tracker])

  useFrame((_, delta) => {
    elapsed.current += delta
    sinceLastPublish.current += delta
    window.__simTime = elapsed.current

    if (!window.__simReady) window.__simReady = true

    // The opening sample is seeded on mount rather than here — see the effect
    // above. Taking it on the first *frame* is too late: that frame carries
    // the whole mount cost, around 275 ms in the projectile scene, and the
    // world has already been stepped sixteen times by the time it runs. The
    // series then opened at t = 0.28 s with the ball 2.4 m downrange, and a
    // range measured relative to it came out 15% short — a correct trajectory
    // scored as a physics failure.
    const first = (window.__simSeries?.length ?? 0) === 0

    // Publishing every frame would re-render the panel at 60 Hz for numbers a
    // reader cannot follow that fast.
    if (!first && sinceLastPublish.current < 1 / sampleHz) return
    sinceLastPublish.current = 0

    const live = current()
    const samples = spec.readouts.map((r) => {
      const moment = r.at ?? 'live'
      if (moment === 'live') return { label: r.label, value: live[r.label], unit: r.unit }
      return {
        label: r.label,
        value: tracker.value(r.label) ?? Number.NaN,
        unit: r.unit,
        tag: MOMENT_TAG[moment],
      }
    })

    const published = publishable(live)
    window.__simReadouts = published
    const checks = laws.map((l) => (l ? l.check.value : null))
    window.__simLawChecks = checks

    const series = window.__simSeries ?? (window.__simSeries = [])
    if (series.length < MAX_SERIES_SAMPLES) {
      series.push({ t: elapsed.current, values: published })
    }

    const marks: { label: string; moment: string; t: number }[] = []
    for (const r of spec.readouts) {
      const moment = r.at ?? 'live'
      if (moment === 'live' || moment === 'max' || moment === 'min') continue
      const when = tracker.when(r.label)
      if (when !== undefined) marks.push({ label: r.label, moment, t: when })
    }
    onSample({ samples, checks, t: physicsTime.current, marks })
  })

  return null
}

/** What a live check needs to know about its law: which body it watches and
 *  the prediction's numbers. */
function checkSetup(
  spec: SimulationSpec, law: CheckSetup['law'], tolerance: number, prediction: Prediction,
): CheckSetup {
  const params = prediction.params ?? {}
  const bodyOf = (name: string) => {
    const parts = (params[name] ?? '').split('.')
    return parts[0] === 'bodies' ? parts[1] : undefined
  }
  const setup: CheckSetup = {
    law, tolerance, values: prediction.values, booleans: prediction.booleans,
  }
  switch (law) {
    case 'coulomb_friction': setup.body = bodyOf('mu_s') ?? bodyOf('mu_k'); break
    case 'projectile_range': setup.body = bodyOf('vx') ?? bodyOf('vy'); break
    case 'shm_period': {
      const joint = spec.scene.joints.find((j) => params['stiffness']?.startsWith(`joints.${j.id}.`))
      setup.body = bodyOf('mass') ?? joint?.body_b
      // Measured along the spring's own axis: a car on its suspension also
      // rocks and drifts sideways, and the axis that moved most was not the
      // one it bounced on (a 0.90 s reading beside a 1.05 s bounce).
      if (joint?.axis === 'x' || joint?.axis === 'y' || joint?.axis === 'z') setup.axis = joint.axis
      break
    }
    case 'pendulum_period': setup.body = bodyOf('length'); break
    case 'archimedes': setup.body = bodyOf('mass'); break
    case 'momentum_conservation': setup.body = bodyOf('v1') ?? bodyOf('m1'); setup.other = bodyOf('v2') ?? bodyOf('m2'); break
    case 'applied_force': setup.body = bodyOf('fx') ?? bodyOf('mass'); break
    case 'path_motion':
    case 'uniform_acceleration': {
      setup.body = prediction.bodies?.[0]
      const start = spec.scene.bodies.find((b) => b.id === setup.body)?.position
      if (start) setup.origin = { x: start.x, y: start.y, z: start.z }
      break
    }
    case 'orbital_period': {
      setup.body = bodyOf('r0') ?? bodyOf('v0')
      const fieldId = (params['mu'] ?? '').split('.')[1]
      setup.other = spec.scene.force_fields?.find((f) => f.id === fieldId)?.source
      if (!setup.other && setup.body) setup.other = fieldFor(spec.scene, setup.body)?.source
      break
    }
  }
  return setup
}

/**
 * Whether a point is over the fluid's footprint, as the buoyancy force asks
 * (`SceneGraph.tsx`). Without it a stone that rolled out of a pool on to the
 * lawn read 100 % submerged at 1.8 m depth, and the buoyancy check agreed.
 */
function overFluid(
  region: { center: { x: number; z: number }; half_extents: { x: number; z: number } },
  p: { x: number; z: number },
): boolean {
  return (
    Math.abs(p.x - region.center.x) <= region.half_extents.x &&
    Math.abs(p.z - region.center.z) <= region.half_extents.z
  )
}

/** A body's state for the live checks, read off the running world. */
function bodyState(scene: Scene, registry: BodyRegistry, id: string): BodyState | null {
  const rb = registry.get(id)?.current
  const body = scene.bodies.find((b) => b.id === id)
  if (!rb || !body) return null
  const p = rb.translation()
  const v = rb.linvel()
  let submerged = 0
  const region = fluidReached(scene, id)
  if (region && overFluid(region, p)) {
    const total = shapeVolume(body.shape)
    if (total > 0) {
      submerged = submergedVolume(body.shape, region.center.y + region.half_extents.y - p.y).volume / total
    }
  }
  return { x: p.x, y: p.y, z: p.z, vx: v.x, vy: v.y, vz: v.z, impact: false, submerged }
}

/** The size a momentum drift is judged against: the momentum in motion. */
function momentumScale(scene: Scene, registry: BodyRegistry, ids: string[]): number {
  let total = 0
  for (const id of ids) {
    const rb = registry.get(id)?.current
    const body = scene.bodies.find((b) => b.id === id)
    if (!rb || body?.type !== 'dynamic') continue
    const v = rb.linvel()
    total += (body.mass_kg ?? 0) * Math.hypot(v.x, v.y, v.z)
  }
  return total
}

/**
 * How far apart two surfaces may be and still count as touching, metres.
 * Rapier reports contacts slightly before the surfaces meet (its prediction
 * distance); a point that close is the moment of impact for any purpose a
 * reader has.
 */
const CONTACT_DIST = 0.005

/** The readout table drawn beside the canvas. */
export function ReadoutPanel({
  samples,
  predictions,
  checks = [],
}: {
  samples: ReadoutSample[]
  /** One per declared law, the main one first. */
  predictions: (Prediction | null)[]
  checks?: (CheckResult | null)[]
}) {
  const laws = predictions.map((p, i) => ({ p, check: checks[i] ?? null })).filter((l) => l.p)
  if (samples.length === 0 && laws.length === 0) return null

  return (
    <div className="readouts">
      {samples.length > 0 && (
        <table>
          <tbody>
            {samples.map((s) => (
              <tr key={s.label}>
                <th>
                  {s.label}
                  {s.tag ? <span className="readout-moment"> {s.tag}</span> : null}
                </th>
                <td>
                  {Number.isFinite(s.value) ? s.value.toFixed(2) : '—'}
                  {s.unit ? <span className="unit"> {s.unit}</span> : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {laws.map(({ p, check }, i) => (
        <div className="prediction" key={i}>
          <p>
            <strong>Theory{laws.length > 1 && p!.bodies?.length ? ` (${p!.bodies.join(', ')})` : ''}:</strong>{' '}
            {p!.statement}
          </p>
          {check && (
            <p className={`law-check law-check-${check.status}`}>
              <strong>Check:</strong>{' '}
              {check.status === 'measuring'
                ? 'measuring…'
                : `${check.measured} — ${check.status === 'agrees' ? '✓ consistent with the declared law' : '✗ inconsistent with the declared law'}`}
            </p>
          )}
        </div>
      ))}
    </div>
  )
}

/**
 * Subscribes the panel to the sample stream.
 *
 * Deliberately *not* React state in the renderer — see `readoutStore.ts` for
 * why sampling must not re-render the scene.
 */
export function ReadoutPanelConnected({
  store,
  predictions,
}: {
  store: ReadoutStore
  predictions: (Prediction | null)[]
}) {
  const frame = useReadoutFrame(store)
  return <ReadoutPanel samples={frame.samples} predictions={predictions} checks={frame.checks} />
}
