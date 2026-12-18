/**
 * The trail visibility test, extracted so it can be run without a browser.
 *
 * A transcription of `isCurved` in `frontend/src/sim/Trails.tsx`, for the same
 * reason as `integrators.mjs`: the original lives in a React component that
 * needs a canvas to exist. `run.mjs` greps the TSX to check the constants and
 * the metric have not drifted from this copy.
 */

/** Mirrors `CURVE_TOLERANCE` in Trails.tsx. */
export const CURVE_TOLERANCE = 0.02
/** Mirrors `MIN_TRAVEL_M`. */
export const MIN_TRAVEL_M = 0.05

/**
 * Whether a path bows away from its own longest axis.
 *
 * `points` is a flat [x,y,z,...] array. Returns false for a path too short to
 * judge, matching the component.
 */
export function isCurved(points, travelled) {
  const count = points.length / 3
  if (count < 8 || travelled < MIN_TRAVEL_M) return false

  const probes = 16
  const last = count - 1
  const px = []
  const py = []
  const pz = []
  for (let k = 0; k <= probes; k++) {
    const i = Math.round((k / probes) * last)
    px.push(points[i * 3])
    py.push(points[i * 3 + 1])
    pz.push(points[i * 3 + 2])
  }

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
  if (span <= 0) return false

  const dx = (px[b] - px[a]) / span
  const dy = (py[b] - py[a]) / span
  const dz = (pz[b] - pz[a]) / span

  let worst = 0
  for (let i = 0; i < px.length; i++) {
    const vx = px[i] - px[a]
    const vy = py[i] - py[a]
    const vz = pz[i] - pz[a]
    const along = vx * dx + vy * dy + vz * dz
    worst = Math.max(worst, Math.hypot(vx - along * dx, vy - along * dy, vz - along * dz))
  }
  return worst > CURVE_TOLERANCE * span
}

/** Build a flat point array plus its path length, the way a trail records it. */
export function path(fn, samples) {
  const out = []
  let travelled = 0
  let prev = null
  for (let i = 0; i < samples; i++) {
    const p = fn(i / (samples - 1))
    if (prev) travelled += Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2])
    out.push(p[0], p[1], p[2])
    prev = p
  }
  return { points: out, travelled }
}

/**
 * Where on a body the trail is drawn from. Mirrors `tracedOffset` in
 * `frontend/src/sim/Trails.tsx`.
 *
 * The furthest attachment, not the body origin: a pendulum's bob is an
 * attachment on the arm, so tracing the rigid body's own centre draws an arc
 * of half the radius, sitting up near the hinge instead of following the
 * weight.
 */
export function tracedOffset(body) {
  let best = { x: 0, y: 0, z: 0 }
  let furthest = 0
  for (const part of body.attachments ?? []) {
    const d = Math.hypot(part.offset.x, part.offset.y, part.offset.z)
    if (d > furthest) {
      furthest = d
      best = { ...part.offset }
    }
  }
  return best
}
