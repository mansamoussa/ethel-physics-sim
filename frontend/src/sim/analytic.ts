/**
 * Client-side mirror of `backend/simchat/physics/analytic.py`.
 *
 * The backend uses these to validate a spec before it is rendered; the
 * frontend uses them to show the student what theory predicts next to what the
 * engine actually does. Same formulas, same benchmark-header provenance —
 * keep the two in step.
 */

import type { Law, Shape, SimulationSpec } from '@/types/spec'
import { fieldFor, fluidAt, fluidReached, lawsOf, paramMap, type ExpectedPhysics } from '@/types/spec'
import { startEnergy, startMomentumX } from '@/sim/energy'
import { resolveNumber, tryResolvePath } from '@/sim/paths'
import { halfExtents, shapeVolume } from '@/sim/geometry'
import { pathValues, uniformValues } from '@/sim/motion'

export const G = 9.81

export interface Prediction {
  law: Law
  values: Record<string, number>
  booleans?: Record<string, boolean>
  statement: string
  /**
   * The law's parameter bindings, carried through so a consumer can tell
   * *which body* each parameter refers to — `v1` -> `bodies.ball1.…`. The
   * evaluation harness needs this to match a prediction to the right readout.
   */
  params?: Record<string, string>
  /** The bodies the law is about: listed for a conservation law, read off the
   *  parameter paths for the others. */
  bodies?: string[]
}

const deg = (d: number) => (d * Math.PI) / 180

export function inclinedPlane(thetaDeg: number, muS: number, muK: number, g = G): Prediction {
  const theta = deg(Math.abs(thetaDeg))
  const tanTheta = Math.tan(theta)
  const slides = tanTheta > muS
  const a = Math.max(0, g * (Math.sin(theta) - muK * Math.cos(theta)))
  return {
    law: 'coulomb_friction',
    values: { tan_theta: tanTheta, acceleration: slides ? a : 0, mu_s: muS, mu_k: muK },
    booleans: { slides },
    statement:
      `tan(${Math.abs(thetaDeg).toFixed(1)}°) = ${tanTheta.toFixed(3)} ` +
      `${slides ? '>' : '≤'} μs = ${muS.toFixed(2)}, so the body ` +
      (slides ? `slides at a = ${a.toFixed(2)} m/s².` : 'stays at rest.'),
  }
}

export function projectile(vx: number, vy: number, g = G, h0 = 0): Prediction {
  const v0 = Math.hypot(vx, vy)
  const theta = Math.atan2(vy, vx)
  const tFlight =
    h0 > 0 ? (vy + Math.sqrt(Math.max(0, vy * vy + 2 * g * h0))) / g : (2 * vy) / g
  const t = Math.max(0, tFlight)
  return {
    law: 'projectile_range',
    values: {
      range: vx * t,
      apex_height: h0 + (vy * vy) / (2 * g),
      flight_time: t,
      v0,
      theta_deg: (theta * 180) / Math.PI,
    },
    statement:
      h0 > 0
        ? `Its lowest point starts h₀ = ${h0.toFixed(2)} m above where it lands: ` +
          `t = (v_y + √(v_y² + 2g·h₀))/g = ` +
          `${t.toFixed(2)} s in the air, landing R = v_x·t = ${(vx * t).toFixed(2)} m away ` +
          `(v₀ = ${v0.toFixed(2)} m/s at ${((theta * 180) / Math.PI).toFixed(1)}°).`
        : `R = v₀²sin(2θ)/g = ${(vx * t).toFixed(2)} m ` +
          `(v₀ = ${v0.toFixed(2)} m/s at ${((theta * 180) / Math.PI).toFixed(1)}°), ` +
          `landing after ${t.toFixed(2)} s.`,
  }
}

/**
 * How far a projectile falls below its launch point before it lands: the
 * height of its lowest point at the start above where it lands: the ground,
 * or the surface of a pool it is thrown into.
 *
 * `projectile_range` binds only the launch velocity, so a stone thrown from a
 * roof was predicted with the equal-height range — 3.06 m beside an
 * explanation that correctly said 8.10 m. The drop is not a number the model
 * needs to supply: the scene already says where the body starts. A launch
 * within `GROUND_LAUNCH_M` of the ground is a launch from the ground, so a
 * ball resting on the floor keeps the equal-height result. Mirrors
 * `launch_drop` in `simchat/physics/analytic.py`.
 */
export function launchDrop(spec: SimulationSpec, velocityPath: string | undefined): number {
  if (!velocityPath) return 0
  const id = velocityPath.match(/^bodies\.([^.]+)\./)?.[1]
  const body = spec.scene.bodies.find((b) => b.id === id)
  if (!body) return 0
  // Where the flight ends: the surface of a pool it is thrown into, else the
  // ground. A body that starts over the water is floating, not flying.
  const pool = fluidAt(spec.scene, body.id) ? null : fluidReached(spec.scene, body.id)
  if (!pool && !spec.scene.ground) return 0
  const landing = pool ? pool.center.y + pool.half_extents.y : 0
  const [, hy] = halfExtents(body.shape)
  const drop = body.position.y - hy - landing
  return drop > GROUND_LAUNCH_M ? drop : 0
}

/** Launch heights below this count as launching from the ground, metres. */
export const GROUND_LAUNCH_M = 0.05

/**
 * Oscillation period of a mass on a spring.
 *
 * Damping lengthens the period — `T_d = T_0/√(1−ζ²)` — and ignoring it biases
 * every damped oscillator low. A car suspension at ζ = 0.18 is predicted 1.6%
 * fast, enough on its own to fail a 5% agreement test against a simulation
 * that is behaving correctly.
 *
 * At ζ ≥ 1 the motion does not oscillate, so there is no period to predict and
 * no claim is made.
 */
export function shm(mass: number, stiffness: number, damping = 0): Prediction | null {
  const omega0 = Math.sqrt(stiffness / mass)
  const zeta = damping > 0 ? damping / (2 * Math.sqrt(stiffness * mass)) : 0
  if (zeta >= 1) return null

  const omega = omega0 * Math.sqrt(1 - zeta * zeta)
  const period = (2 * Math.PI) / omega
  return {
    law: 'shm_period',
    values: { period, omega, frequency: 1 / period, zeta },
    statement:
      zeta === 0
        ? `T = 2π√(m/k) = 2π√(${mass.toFixed(2)}/${stiffness.toFixed(2)}) = ${period.toFixed(3)} s.`
        : `T = 2π√(m/k)/√(1−ζ²) = ${period.toFixed(3)} s ` +
          `(m = ${mass.toFixed(2)}, k = ${stiffness.toFixed(2)}, ζ = ${zeta.toFixed(3)}).`,
  }
}

/**
 * Small-oscillation period of a body swinging about a hinge.
 *
 * The general physical-pendulum result written with the parallel-axis theorem:
 * `T = 2π√((d² + k²)/(g·d))`, for `d` the pivot-to-centre-of-mass distance and
 * `k²` the squared radius of gyration about the centre of mass. Mass and
 * amplitude both cancel, which is the demonstration.
 *
 * The textbook `2π√(L/g)` is the `k² = 0` case — a point mass on a massless
 * cord. A uniform bar hinged at its end has `k² = d²/3` and swings about 18%
 * faster, so quoting the simple-pendulum formula for a bar is wrong by far
 * more than the agreement tolerance.
 */
export function pendulum(length: number, g = G, k2 = 0): Prediction | null {
  if (length <= 0 || g <= 0 || k2 < 0) return null
  const period = 2 * Math.PI * Math.sqrt((length * length + k2) / (g * length))
  const simple = 2 * Math.PI * Math.sqrt(length / g)
  return {
    law: 'pendulum_period',
    values: { period, omega: (2 * Math.PI) / period, frequency: 1 / period, distance: length, k2 },
    statement:
      `T = 2π√((d²+k²)/(g·d)) = ${period.toFixed(3)} s ` +
      `(d = ${length.toFixed(2)} m, k² = ${k2.toFixed(3)} m²). ` +
      `A point mass at the same distance would give ${simple.toFixed(3)} s.`,
  }
}

/** Squared radius of gyration of one shape about its own centre, transverse
 *  to z — the axis a hinge swings about. */
function shapeK2(shape: Shape): number {
  if (shape.kind === 'box' && shape.half_extents) {
    const { x, y } = shape.half_extents
    return (x * x + y * y) / 3
  }
  if (shape.kind === 'sphere' && shape.radius) return 0.4 * shape.radius * shape.radius
  if (shape.kind === 'cylinder' && shape.radius && shape.height) {
    return (3 * shape.radius * shape.radius + shape.height * shape.height) / 12
  }
  return 0
}

/**
 * Pivot-to-centre-of-mass distance and squared radius of gyration for the whole
 * swinging assembly.
 *
 * Both derived, never declared: asking a model for a moment of inertia invites
 * a plausible wrong number nothing could check. A bare arm is the simple case.
 * An arm carrying a bob is not — the combined centre of mass shifts toward the
 * bob, so `d` grows, and the parallel-axis sum over both parts sets `k2`.
 * Ignoring the bob predicts the arm's own period and scores a correct
 * simulation as wrong; a heavy bob on a light rod is exactly how a *simple*
 * pendulum is built, so it is the case most worth getting right.
 *
 * Mirrors `_pendulum_geometry` in `backend/simchat/schema/validators.py`.
 */
function pendulumGeometry(
  spec: SimulationSpec,
  lengthPath: string | undefined,
): { d: number; k2: number } {
  if (!lengthPath) return { d: 0, k2: 0 }
  const [root, bodyId] = lengthPath.split('.')
  if (root !== 'bodies') return { d: 0, k2: 0 }
  const body = spec.scene.bodies.find((b) => b.id === bodyId)
  if (!body) return { d: 0, k2: 0 }

  const hinge = spec.scene.joints.find((j) => j.kind === 'revolute' && j.body_b === body.id)
  const hingeToArm = Math.abs(hinge?.anchor_b?.y ?? 0) || halfExtents(body.shape)[1]

  // (mass, distance from hinge measured down the arm, own k2)
  const parts: Array<[number, number, number]> = [
    [body.mass_kg ?? 0, hingeToArm, shapeK2(body.shape)],
  ]
  for (const a of body.attachments ?? []) {
    parts.push([a.mass_kg, hingeToArm - a.offset.y, shapeK2(a.shape)])
  }

  const total = parts.reduce((sum, [m]) => sum + m, 0)
  if (total <= 0) return { d: hingeToArm, k2: shapeK2(body.shape) }

  const d = parts.reduce((sum, [m, r]) => sum + m * r, 0) / total
  const k2 = parts.reduce((sum, [m, r, k]) => sum + m * (k + (r - d) ** 2), 0) / total
  return { d, k2 }
}

export function collision(m1: number, m2: number, v1: number, v2: number, e: number): Prediction {
  const total = m1 + m2
  const v1f = ((m1 - e * m2) * v1 + (1 + e) * m2 * v2) / total
  const v2f = ((m2 - e * m1) * v2 + (1 + e) * m1 * v1) / total
  const p0 = m1 * v1 + m2 * v2
  return {
    law: 'momentum_conservation',
    values: {
      v1_final: v1f,
      v2_final: v2f,
      momentum_initial: p0,
      momentum_final: m1 * v1f + m2 * v2f,
      restitution: e,
    },
    statement:
      `Momentum p = ${p0.toFixed(2)} kg·m/s is conserved; after impact ` +
      `v₁ = ${v1f.toFixed(2)} m/s and v₂ = ${v2f.toFixed(2)} m/s (e = ${e.toFixed(2)}).`,
  }
}

/**
 * The friction coefficient actually in force at a contact.
 *
 * Rapier combines two colliders by *averaging* their coefficients (see the
 * `FrictionController` note in `SceneGraph.tsx`), while the spec schema lets a
 * box and the ramp it rests on each declare their own. Reading only the
 * sliding body's value then disagrees with the engine: a box with mu_s = 0.30
 * on a ramp with mu_s = 0.50 slides at any angle past 16.7° by the prediction,
 * but not until 21.8° in the simulation — and a spec landing between the two
 * scores as wrong while the physics is right.
 *
 * The contact partner is whatever the body `rests_on`, which is how a spec
 * states what a body is sitting on.
 */
/**
 * The damping coefficient of the joint the `shm_period` law reads.
 *
 * `expected_physics` binds `stiffness` to `joints.<id>.stiffness`, so that path
 * names the joint; damping is a sibling field on it and never a declared law
 * parameter. Mirrors `_spring_damping` in `backend/simchat/schema/
 * validators.py` — the two predictions must agree.
 */
function jointDamping(spec: SimulationSpec, stiffnessPath: string | undefined): number {
  if (!stiffnessPath) return 0
  const [root, jointId] = stiffnessPath.split('.')
  if (root !== 'joints') return 0
  const damping = spec.scene.joints.find((j) => j.id === jointId)?.damping
  return typeof damping === 'number' ? damping : 0
}

/**
 * The coefficient the *contact* has, which is what the engine integrates.
 *
 * Rapier gives every collider its own friction and averages the pair in
 * contact, so a box of 0.2 sliding on a ramp of 0.4 decelerates at 0.3 — not
 * at the box's own value. Reading the box alone over-predicts the
 * acceleration by a third, and the panel then reports a number the scene will
 * not produce.
 *
 * Finding the other surface used to rely on `rests_on`. That is a *placement*
 * relation, and a specification is free to put a box on a ramp by coordinates
 * instead — at which point the averaging was silently skipped and the
 * mismatch went unreported by both the panel and the validator. The law's own
 * bindings are the better signal: `coulomb_friction` names the ramp through
 * `theta_deg` and the box through `mu_s`, so the pair in contact is already
 * stated. `rests_on` is kept as a fallback for a scene that declares no angle.
 */
function bodyOfPath(path: string | undefined): string | undefined {
  if (!path) return undefined
  const parts = path.split('.')
  return parts[0] === 'bodies' ? parts[1] : undefined
}

function contactMu(
  spec: SimulationSpec,
  path: string | undefined,
  own: number,
  surfacePath?: string,
): number {
  if (!path) return own
  const [root, bodyId, group, field] = path.split('.')
  if (root !== 'bodies' || group !== 'material') return own

  const named = bodyOfPath(surfacePath)
  const surfaceId =
    named && named !== bodyId
      ? named
      : spec.scene.bodies.find((b) => b.id === bodyId)?.rests_on?.body
  if (!surfaceId) return own

  const surface = spec.scene.bodies.find((b) => b.id === surfaceId)
  const other = surface?.material?.[field as 'mu_s' | 'mu_k']
  return typeof other === 'number' ? (own + other) / 2 : own
}

/**
 * The body on the other side of `bodyId`'s friction contact, if one is known.
 *
 * A friction coefficient belongs to the pair of surfaces, but a control writes
 * one field of one body, and the engine averages the pair. A slider labelled
 * "static friction 0.40" on the box alone therefore leaves the contact at the
 * mean of 0.40 and the ramp's own value: the box slides at 20 degrees although
 * tan 20 is below the number on the slider. Writing the value to both surfaces
 * makes the slider mean what it says. The pair is found the way `contactMu`
 * finds it: from the friction law's bindings (`theta_deg` names the surface,
 * `mu_s` or `mu_k` the body on it), else from `rests_on`, in either direction.
 * A surface with several bodies resting on it has no single partner.
 */
export function frictionPartner(spec: SimulationSpec, bodyId: string): string | undefined {
  // Every declared friction law: a comparison declares one per crate.
  for (const ep of lawsOf(spec)) {
    if (ep.law !== 'coulomb_friction') continue
    const params = paramMap(ep)
    const surface = bodyOfPath(params['theta_deg'])
    const mover = bodyOfPath(params['mu_s']) ?? bodyOfPath(params['mu_k'])
    if (surface && mover && surface !== mover) {
      if (bodyId === mover) return surface
      if (bodyId === surface && lawsOf(spec).filter((l) => l.law === 'coulomb_friction').length === 1)
        return mover
    }
  }
  const support = spec.scene.bodies.find((b) => b.id === bodyId)?.rests_on?.body
  if (support) return support
  const resting = spec.scene.bodies.filter((b) => b.rests_on?.body === bodyId)
  return resting.length === 1 ? resting[0].id : undefined
}

/**
 * The restitution a collision between the law's two bodies obeys: the lower
 * of the two, as the renderer combines them (`restitutionRule` in
 * `SceneGraph.tsx`). Mirrors `effective_restitution` in the validator.
 */
export function effectiveRestitution(spec: SimulationSpec, params: Record<string, string>): number | null {
  const bodies = [bodyOfPath(params['m1']), bodyOfPath(params['m2'])].map((id) =>
    spec.scene.bodies.find((b) => b.id === id),
  )
  if (bodies.some((b) => !b)) return null
  return Math.min(...bodies.map((b) => b!.material.restitution))
}

/** The paths to write when a control sets a friction coefficient: the bound
 *  field, and the same field on the contact partner when there is one. */
export function frictionPaths(spec: SimulationSpec, path: string): string[] {
  const [root, bodyId, group, field] = path.split('.')
  if (root !== 'bodies' || group !== 'material' || (field !== 'mu_s' && field !== 'mu_k')) {
    return [path]
  }
  const partner = frictionPartner(spec, bodyId)
  const partnerBody = partner ? spec.scene.bodies.find((b) => b.id === partner) : undefined
  if (partnerBody?.material) return [path, `bodies.${partner}.material.${field}`]
  // A body on the floor slides against the floor's own coefficient.
  return onFloor(spec, bodyId) ? [path, `ground_material.${field}`] : [path]
}

/**
 * Evaluate a spec's declared law by resolving each parameter path against its
 * scene, so the prediction tracks the live control values rather than the
 * numbers the model originally wrote.
 */
/**
 * Conic-section orbit of a body launched perpendicular to its radius.
 *
 * Mirrors `analytic.orbit`. `r0` is treated as an apsis, which holds only for
 * a perpendicular launch — the validator warns when a scene does otherwise.
 *
 * Returns `null` for an unbound trajectory. `E >= 0` is a parabola or a
 * hyperbola: a real thing to demonstrate, but one with no period and no
 * apoapsis, so there is no number here to put beside the measurement.
 */
export function orbit(mu: number, r0: number, v0: number): Prediction | null {
  if (mu <= 0 || r0 <= 0) return null

  const circular = Math.sqrt(mu / r0)
  const energy = (v0 * v0) / 2 - mu / r0
  if (energy >= 0) return null

  const a = -mu / (2 * energy)
  const eccentricity = Math.abs((v0 * v0 * r0) / mu - 1)
  const period = 2 * Math.PI * Math.sqrt((a * a * a) / mu)
  const isCircular = Math.abs(eccentricity) < 0.02

  return {
    law: 'orbital_period',
    values: {
      period,
      semi_major_axis: a,
      eccentricity,
      periapsis: a * (1 - eccentricity),
      apoapsis: a * (1 + eccentricity),
      circular_speed: circular,
      escape_speed: Math.sqrt(2 * mu / r0),
      specific_energy: energy,
      speed_ratio: v0 / circular,
    },
    booleans: { circular: isCircular, bound: true },
    statement:
      `T = 2π√(a³/μ) = ${period.toFixed(3)} s ` +
      `(a = ${a.toFixed(2)} m, e = ${eccentricity.toFixed(3)}, μ = ${mu.toFixed(1)} m³/s²). ` +
      `At r₀ = ${r0.toFixed(2)} m the circular speed is ${circular.toFixed(2)} m/s ` +
      `and v₀ = ${v0.toFixed(2)} m/s, so the orbit is ` +
      (isCircular
        ? 'circular.'
        : `an ellipse from ${(a * (1 - eccentricity)).toFixed(2)} m to ` +
          `${(a * (1 + eccentricity)).toFixed(2)} m.`),
  }
}

/**
 * Starting radius and speed, measured off the scene rather than read from the
 * declared paths.
 *
 * Mirrors `_orbit_geometry`. The `r0` binding points at a position
 * *component*, which is the radius only when the primary sits at the origin on
 * that axis; deriving it keeps the panel honest when the model frames the
 * scene somewhere else.
 */
function orbitGeometry(
  spec: SimulationSpec,
  muPath: string | undefined,
): { r0: number; v0: number } {
  const fields = spec.scene.force_fields ?? []
  let field = fields.length === 1 ? fields[0] : undefined
  if (muPath) {
    const [root, id] = muPath.split('.')
    if (root === 'force_fields') field = fields.find((f) => f.id === id) ?? field
  }
  if (!field) return { r0: 0, v0: 0 }

  const source = spec.scene.bodies.find((b) => b.id === field.source)
  const body = spec.scene.bodies.find(
    (b) => b.type === 'dynamic' && fieldFor(spec.scene, b.id) === field,
  )
  if (!source || !body) return { r0: 0, v0: 0 }

  // Both measured relative to the source, which need not be at rest. A moon's
  // absolute speed is dominated by the planet carrying it around the star —
  // 2.95 m/s where its own orbit is 0.95 m/s — so an absolute reading feeds the
  // closed form a number from an orbit nobody is in, and the period it returns
  // is out by a factor of three.
  return {
    r0: Math.hypot(
      body.position.x - source.position.x,
      body.position.y - source.position.y,
      body.position.z - source.position.z,
    ),
    v0: Math.hypot(
      body.linear_velocity.x - source.linear_velocity.x,
      body.linear_velocity.y - source.linear_velocity.y,
      body.linear_velocity.z - source.linear_velocity.z,
    ),
  }
}

/**
 * Archimedes' principle. Mirrors `analytic.archimedes`.
 *
 * A body floats when its own density is below the fluid's, and then displaces
 * exactly its own weight — so the submerged fraction is the density ratio.
 * That ratio is the whole demonstration: ice at 917 kg/m³ sits 92% under, which
 * is the number behind the iceberg.
 */
export function archimedes(
  fluidDensity: number,
  mass: number,
  volume: number,
  g = G,
): Prediction | null {
  if (fluidDensity <= 0 || mass <= 0 || volume <= 0 || g <= 0) return null

  const bodyDensity = mass / volume
  const floats = bodyDensity < fluidDensity
  const fraction = Math.min(1, bodyDensity / fluidDensity)
  const buoyantFull = fluidDensity * volume * g
  const weight = mass * g

  return {
    law: 'archimedes',
    values: {
      body_density: bodyDensity,
      fluid_density: fluidDensity,
      submerged_fraction: fraction,
      buoyant_force_submerged: buoyantFull,
      weight,
      net_force_submerged: buoyantFull - weight,
      volume,
    },
    booleans: { floats },
    statement:
      `ρ = m/V = ${mass.toPrecision(3)}/${volume.toPrecision(3)} = ` +
      `${bodyDensity.toFixed(0)} kg/m³ ${floats ? '<' : '≥'} ` +
      `${fluidDensity.toFixed(0)} kg/m³, so the body ` +
      (floats
        ? `floats with ${(100 * fraction).toFixed(0)}% of its volume submerged.`
        : `sinks (net ${(weight - buoyantFull).toFixed(2)} N down once under).`),
  }
}

/** The main law's prediction: what the harness and the existing panel use. */
/**
 * Newton's second law for a body pushed or pulled by a constant force on a
 * level floor, moving along x from `v0`. Mirrors `analytic.applied_force`.
 * `onGround` 0 is a body touching nothing, with no friction.
 */
export function appliedForce(
  fx: number,
  mass: number,
  { fy = 0, muS, muK = 0, v0 = 0, g = G, onGround = 1 }: {
    fy?: number; muS?: number; muK?: number; v0?: number; g?: number; onGround?: number
  } = {},
): Prediction {
  const mus = muS ?? muK
  const normal = onGround ? Math.max(0, mass * g - fy) : 0
  const values: Record<string, number> = { normal_force: normal, fx }
  const booleans: Record<string, boolean> = {}
  const sliding = (direction: number) => (fx - direction * muK * normal) / mass
  let statement: string
  if (Math.abs(v0) > 1e-9) {
    const direction = Math.sign(v0)
    const a = sliding(direction)
    const friction = direction * muK * normal
    const net = `(${fx.toFixed(2)} ${friction >= 0 ? '−' : '+'} ${Math.abs(friction).toFixed(2)})/${mass}`
    Object.assign(values, { acceleration: a, friction_force: muK * normal })
    const stops = a * direction < 0
    Object.assign(booleans, { moves: true, stops })
    if (stops) {
      const stopTime = Math.abs(v0 / a)
      const stopDistance = (v0 * v0) / (2 * Math.abs(a))
      Object.assign(values, { stop_time: stopTime, stop_distance: stopDistance })
      const holds = Math.abs(fx) <= mus * normal
      booleans.stays_stopped = holds
      statement =
        `a = (F − μₖN)/m = ${net} = ${a.toFixed(3)} m/s², against the motion: it stops after ` +
        `t = v₀/|a| = ${stopTime.toFixed(2)} s, d = v₀²/(2|a|) = ${stopDistance.toFixed(2)} m` +
        (holds ? ', and static friction then holds it.' : ', then the force starts it the other way.')
    } else {
      statement = `a = (F − μₖN)/m = ${net} = ${a.toFixed(3)} m/s²: the pull exceeds friction, so it speeds up and does not stop.`
    }
  } else {
    const starts = Math.abs(fx) > mus * normal
    Object.assign(booleans, { moves: starts, stops: false })
    const a = starts ? sliding(Math.sign(fx)) : 0
    Object.assign(values, { acceleration: a, friction_force: starts ? muK * normal : Math.abs(fx) })
    statement = starts
      ? `|F| = ${Math.abs(fx).toFixed(2)} N > μₛN = ${(mus * normal).toFixed(2)} N, so it starts and a = (F − μₖN)/m = ${a.toFixed(3)} m/s².`
      : `|F| = ${Math.abs(fx).toFixed(2)} N ≤ μₛN = ${(mus * normal).toFixed(2)} N: static friction holds it at rest.`
  }
  return { law: 'applied_force', values, booleans, statement }
}

/** How far a body's underside may sit above a surface and still be on it, m. */
const ON_SURFACE = 0.05

/**
 * What `applied_force` reads off the scene rather than its bindings: the
 * force's vertical part, the starting velocity and the friction of the floor
 * or level support under the body (the mean of the two surfaces). Mirrors
 * `_applied_force_values` in the validator.
 */
export function appliedForceValues(
  spec: SimulationSpec,
  bodyId: string | undefined,
): { fy: number; v0: number; onGround: number; muS?: number; muK?: number } | null {
  const body = spec.scene.bodies.find((b) => b.id === bodyId)
  if (!body?.applied_force) return null
  const out: { fy: number; v0: number; onGround: number; muS?: number; muK?: number } = {
    fy: body.applied_force.y,
    v0: body.linear_velocity.x,
    onGround: 0,
  }
  let partner = null
  if (body.rests_on) {
    partner = spec.scene.bodies.find((b) => b.id === body.rests_on!.body)?.material ?? null
  } else if (spec.scene.ground && body.position.y - halfExtents(body.shape)[1] <= ON_SURFACE) {
    partner = spec.scene.ground_material
  }
  if (partner) {
    out.onGround = 1
    out.muS = (body.material.mu_s + partner.mu_s) / 2
    out.muK = (body.material.mu_k + partner.mu_k) / 2
  }
  return out
}

/** Whether a body sits on the floor: no support named, its underside at y = 0. */
export function onFloor(spec: SimulationSpec, bodyId: string): boolean {
  const body = spec.scene.bodies.find((b) => b.id === bodyId)
  return Boolean(
    body && !body.rests_on && spec.scene.ground && body.position.y - halfExtents(body.shape)[1] <= ON_SURFACE,
  )
}

export function predict(spec: SimulationSpec): Prediction | null {
  return spec.expected_physics ? predictLaw(spec, spec.expected_physics) : null
}

/** One prediction per declared law, the main one first. */
export function predictAll(spec: SimulationSpec): (Prediction | null)[] {
  return lawsOf(spec).map((ep) => predictLaw(spec, ep))
}

/** The prediction of one declared law. */
export function predictLaw(spec: SimulationSpec, ep: ExpectedPhysics): Prediction | null {
  if (ep.law === 'path_motion' || ep.law === 'uniform_acceleration') {
    // Read off the one body's motion, given in advance; mirrors
    // `_motion_prediction` in the validator and `path_motion` /
    // `uniform_acceleration` in `analytic.py`.
    const body = spec.scene.bodies.find((b) => b.id === (ep.bodies ?? [])[0])
    if (!body?.motion) return null
    if (ep.law === 'path_motion') {
      const v = pathValues(body.motion)
      const where = v.ground ? 'north of east' : 'above the +x direction'
      return {
        law: ep.law,
        values: { path_length: v.path_length, displacement: v.displacement, heading: v.heading, duration: v.duration, ground: v.ground },
        statement:
          `Distance travelled = the legs' lengths added = ${v.path_length.toFixed(2)} m; displacement = ` +
          `the length of their sum = ${v.displacement.toFixed(2)} m, at ${v.heading.toFixed(1)}° ${where}; ` +
          `the walk takes ${v.duration.toFixed(2)} s.`,
        bodies: [body.id],
      }
    }
    const v = uniformValues(body.motion, body.linear_velocity)
    return {
      law: ep.law,
      values: v,
      statement:
        v.stop_time !== undefined
          ? `v = v₀ + at: from ${v.v0.toFixed(2)} m/s at ${v.a.toFixed(2)} m/s² against the motion, it stops ` +
            `after t = v₀/a = ${v.stop_time.toFixed(2)} s, having covered v₀²/(2a) = ${v.stop_distance.toFixed(2)} m.`
          : `x = x₀ + v₀t + ½at², from ${v.v0.toFixed(2)} m/s with a = ${v.a.toFixed(2)} m/s².`,
      bodies: [body.id],
    }
  }
  if (ep.law === 'energy_conservation' || ep.law === 'momentum_total') {
    const bodies = ep.bodies ?? []
    if (bodies.length === 0) return null
    const initial =
      ep.law === 'energy_conservation' ? startEnergy(spec, bodies) : startMomentumX(spec, bodies)
    return {
      law: ep.law,
      values: ep.law === 'energy_conservation' ? { energy: initial } : { momentum_x: initial },
      statement:
        ep.law === 'energy_conservation'
          ? `The total mechanical energy stays at its starting value, ${initial.toFixed(2)} J.`
          : `The total momentum along x stays at its starting value, ${initial.toFixed(2)} kg·m/s.`,
      bodies,
    }
  }

  const params = paramMap(ep)
  const p = (name: string, fallback = 0): number => {
    const path = params[name]
    return path ? resolveNumber(spec.scene, path, fallback) : fallback
  }
  const has = (name: string): boolean =>
    Boolean(params[name]) && tryResolvePath(spec.scene, params[name]) !== undefined

  const g = Math.abs(spec.scene.gravity.y) || G

  const withParams = (p: Prediction | null): Prediction | null =>
    p ? { ...p, params, bodies: bodiesOfLaw(ep) } : null

  try {
    switch (ep.law) {
      case 'coulomb_friction':
        if (!has('theta_deg') || !has('mu_s') || !has('mu_k')) return null
        return withParams(
          inclinedPlane(
            p('theta_deg'),
            contactMu(spec, params['mu_s'], p('mu_s'), params['theta_deg']),
            contactMu(spec, params['mu_k'], p('mu_k'), params['theta_deg']),
            g,
          ),
        )
      case 'projectile_range': {
        if (!has('vx') || !has('vy')) return null
        // A declared drop wins; otherwise it is read off the scene.
        const h0 = has('h0') ? p('h0') : launchDrop(spec, params['vx'])
        return withParams(projectile(p('vx'), p('vy'), g, h0))
      }
      case 'shm_period': {
        if (!has('mass') || !has('stiffness')) return null
        const m = p('mass')
        const k = p('stiffness')
        if (m <= 0 || k <= 0) return null
        return withParams(shm(m, k, jointDamping(spec, params['stiffness'])))
      }
      case 'pendulum_period': {
        if (!has('length')) return null
        const { d, k2 } = pendulumGeometry(spec, params['length'])
        return withParams(pendulum(d || p('length'), g, k2))
      }
      case 'momentum_conservation':
        if (!has('m1') || !has('m2')) return null
        return withParams(
          collision(p('m1', 1), p('m2', 1), p('v1'), p('v2'), effectiveRestitution(spec, params) ?? p('e')),
        )
      case 'archimedes': {
        if (!has('fluid_density') || !has('mass')) return null
        // Volume derived from the shape, never declared — same reason as the
        // pendulum's radius of gyration.
        const massPath = params['mass'] ?? ''
        const bodyId = massPath.split('.')[0] === 'bodies' ? massPath.split('.')[1] : undefined
        const body = spec.scene.bodies.find((b) => b.id === bodyId)
        if (!body) return null
        return withParams(
          archimedes(p('fluid_density'), p('mass'), shapeVolume(body.shape), g),
        )
      }
      case 'applied_force': {
        if (!has('fx') || !has('mass')) return null
        const mass = p('mass')
        if (mass <= 0) return null
        const scene = appliedForceValues(spec, bodyOfPath(params['fx']) ?? bodyOfPath(params['mass']))
        if (!scene) return null
        return withParams(
          appliedForce(p('fx'), mass, {
            fy: scene.fy,
            v0: scene.v0,
            g,
            onGround: scene.onGround,
            muS: scene.muS ?? (has('mu_s') ? p('mu_s') : undefined),
            muK: scene.muK ?? (has('mu_k') ? p('mu_k') : 0),
          }),
        )
      }
      case 'orbital_period': {
        if (!has('mu')) return null
        const geometry = orbitGeometry(spec, params['mu'])
        return withParams(
          orbit(p('mu'), geometry.r0 || p('r0'), geometry.v0 || p('v0')),
        )
      }
      default:
        return null
    }
  } catch {
    return null
  }
}

/** The bodies a law is about: listed, or read off its parameter paths. */
export function bodiesOfLaw(ep: ExpectedPhysics): string[] {
  if (ep.bodies && ep.bodies.length) return ep.bodies
  const ids = new Set<string>()
  for (const { path } of ep.params) {
    const parts = path.split('.')
    if (parts[0] === 'bodies' && parts[1]) ids.add(parts[1])
  }
  return [...ids]
}
