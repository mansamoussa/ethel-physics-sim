/**
 * The renderer's integrators, extracted so they can be run without a browser.
 *
 * This file is a *copy* of the numerical core of
 * `frontend/src/sim/SceneGraph.tsx`, not an import: the renderer is a React
 * component that needs a canvas, a WebGL context and a running Rapier world to
 * exist at all. Keeping a transcription honest is a real cost, so the suite
 * that uses this also asserts, from the TSX source itself, that the constants
 * and the scheme still match — see `check-parity` in `run.mjs`.
 *
 * What is reproduced here is exactly what decides whether an orbit survives:
 * the softening rule, the superposition of fields, the symplectic ordering,
 * and the double precision. Rendering, collision and buoyancy are not — those
 * need Rapier, and `score_render --parity` covers them in a real browser.
 */

/** Mirrors `FIELD_SOFTENING` in SceneGraph.tsx. */
export const FIELD_SOFTENING = 0.05
/** Mirrors `STEPS_PER_ORBIT` / `MIN_FIELD_TIMESTEP` / `MAX_FIELD_TIMESTEP`. */
export const STEPS_PER_ORBIT = 2000
export const MIN_FIELD_TIMESTEP = 1 / 2000
export const MAX_FIELD_TIMESTEP = 1 / 120

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)

/** Every field acting on a body. Mirrors `fieldsFor`. */
export function fieldsFor(scene, bodyId) {
  const out = []
  for (const field of scene.force_fields ?? []) {
    if (bodyId === field.source) continue
    if (field.affects?.length) {
      if (field.affects.includes(bodyId)) out.push(field)
    } else {
      const body = scene.bodies.find((b) => b.id === bodyId)
      if (body?.type === 'dynamic') out.push(field)
    }
  }
  return out
}

/** The strongest field at t = 0. Mirrors `fieldFor`. */
export function fieldFor(scene, bodyId) {
  const body = scene.bodies.find((b) => b.id === bodyId)
  if (!body) return null
  let best = null
  let bestPull = 0
  for (const field of fieldsFor(scene, bodyId)) {
    const source = scene.bodies.find((b) => b.id === field.source)
    if (!source || field.mu <= 0) continue
    const r2 = dist(body.position, source.position) ** 2
    const pull = r2 > 0 ? field.mu / r2 : Infinity
    if (best === null || pull > bestPull) {
      best = field
      bestPull = pull
    }
  }
  return best
}

/** Mirrors the `timeStep` memo in SimulationRenderer.tsx. */
export function timeStepFor(scene) {
  if ((scene.force_fields?.length ?? 0) === 0) return 1 / 60
  let shortest = Infinity
  for (const body of scene.bodies) {
    if (body.type !== 'dynamic') continue
    const field = fieldFor(scene, body.id)
    if (!field || field.mu <= 0) continue
    const source = scene.bodies.find((b) => b.id === field.source)
    if (!source) continue
    const r = dist(body.position, source.position)
    if (r <= 0) continue
    shortest = Math.min(shortest, 2 * Math.PI * Math.sqrt((r * r * r) / field.mu))
  }
  if (!Number.isFinite(shortest)) return 1 / 240
  return Math.min(MAX_FIELD_TIMESTEP, Math.max(MIN_FIELD_TIMESTEP, shortest / STEPS_PER_ORBIT))
}

/**
 * Run a spec's orbital bodies forward. Mirrors `AppliedForces`.
 *
 * Returns, per orbiting body, the range of its distance from the source it
 * orbits — which is the one number that says whether the orbit held.
 */
export function integrate(scene, seconds, { dt = null, samples = 0 } = {}) {
  const step = dt ?? timeStepFor(scene)

  const orbital = []
  for (const body of scene.bodies) {
    if (body.type !== 'dynamic') continue
    const fields = fieldsFor(scene, body.id).filter((f) => f.mu > 0)
    if (fields.length === 0) continue
    const primary = fieldFor(scene, body.id)
    const primarySource = scene.bodies.find((b) => b.id === primary?.source)
    const r0 = primarySource ? dist(body.position, primarySource.position) : 1
    orbital.push({
      bodyId: body.id,
      primaryId: primary?.source ?? null,
      softening: Math.max(1e-3, FIELD_SOFTENING * (r0 || 1)),
      sources: fields.map((f) => ({ mu: f.mu, sourceId: f.source })),
      state: {
        x: body.position.x,
        y: body.position.y,
        z: body.position.z,
        vx: body.linear_velocity.x,
        vy: body.linear_velocity.y,
        vz: body.linear_velocity.z,
      },
      r0,
    })
  }

  const byId = new Map(orbital.map((o) => [o.bodyId, o]))
  const fixed = new Map()
  for (const body of scene.bodies) {
    if (!byId.has(body.id)) fixed.set(body.id, { ...body.position })
  }

  const track = orbital.map((o) => ({
    bodyId: o.bodyId,
    primaryId: o.primaryId,
    r0: o.r0,
    min: Infinity,
    max: -Infinity,
    trace: [],
  }))
  const steps = Math.round(seconds / step)
  const every = samples > 0 ? Math.max(1, Math.round(steps / samples)) : 0

  for (let i = 0; i < steps; i++) {
    // Every acceleration from the *current* positions, before anything moves,
    // so a moon and the planet it orbits advance from the same instant.
    const accel = orbital.map((link) => {
      const { x, y, z } = link.state
      let ax = 0
      let ay = 0
      let az = 0
      for (const { mu, sourceId } of link.sources) {
        const moving = byId.get(sourceId)
        const c = moving ? moving.state : fixed.get(sourceId)
        if (!c) continue
        const dx = x - c.x
        const dy = y - c.y
        const dz = z - c.z
        const r = Math.max(link.softening, Math.hypot(dx, dy, dz))
        const s = -mu / (r * r * r)
        ax += dx * s
        ay += dy * s
        az += dz * s
      }
      return { ax, ay, az }
    })

    for (let k = 0; k < orbital.length; k++) {
      const st = orbital[k].state
      const a = accel[k]
      // Symplectic Euler: velocity from the force, then position from the new
      // velocity. That ordering keeps the orbit's energy bounded.
      st.vx += a.ax * step
      st.vy += a.ay * step
      st.vz += a.az * step
      st.x += st.vx * step
      st.y += st.vy * step
      st.z += st.vz * step
    }

    for (let k = 0; k < orbital.length; k++) {
      const link = orbital[k]
      if (!link.primaryId) continue
      const moving = byId.get(link.primaryId)
      const c = moving ? moving.state : fixed.get(link.primaryId)
      if (!c) continue
      const r = dist(link.state, c)
      track[k].min = Math.min(track[k].min, r)
      track[k].max = Math.max(track[k].max, r)
      if (every && i % every === 0) track[k].trace.push(r)
    }
  }

  return { timeStep: step, bodies: track }
}
