/**
 * Every declared law, checked while the scene runs.
 *
 * Each law predicts something a running scene shows: whether a box slides and
 * how fast, where a projectile lands and when, an oscillation's period, an
 * orbit's period, how deep a block floats, the velocities after a collision,
 * that a total stays constant. A check here takes the scene's own values at
 * every physics step, works out that quantity, and sets it beside the
 * prediction, so a reader sees at once whether the scene does what it claims.
 * A reviewer asked for exactly this: runtime values injected into the
 * formulas, to flag a physics error at a glance.
 *
 * Pure and free of imports beyond types, so the numerical suite runs it under
 * node with synthetic motion whose answer is known. The benchmark harness does
 * not read these verdicts for the main law; it keeps its own measurement, and
 * the two are compared in verification.
 */

import type { Law } from '@/types/spec'

export type CheckStatus = 'measuring' | 'agrees' | 'differs'

export interface CheckResult {
  law: Law
  /** "R = 8.14 m, t = 1.63 s" once measured. */
  measured: string | null
  status: CheckStatus
}

export interface BodyState {
  x: number
  y: number
  z: number
  vx: number
  vy: number
  vz: number
  /** True in the step of the body's first new contact (see `heldReadouts`). */
  impact: boolean
  /** Share of the body's volume below a fluid surface. */
  submerged: number
}

export interface StepObservation {
  t: number
  bodies: Record<string, BodyState>
  /** For a conservation law: its total now, and the energy in motion that a
   *  drift is measured against. */
  total?: { value: number; scale: number }
}

/** What a check needs to know about its law, worked out once from the spec. */
export interface CheckSetup {
  law: Law
  tolerance: number
  values: Record<string, number>
  booleans?: Record<string, boolean>
  /** The body the law is about (mover, projectile, oscillator, orbiter, floater, first cart). */
  body?: string
  /** A second body: the other cart of a collision, the source of an orbit. */
  other?: string
  /** The axis an oscillation is measured along, when the scene fixes one (a spring's). */
  axis?: Axis
  /** Where the body starts, for a motion given in advance: measured from
   *  here rather than from the first observation, a step later. */
  origin?: { x: number; y: number; z: number }
}

type Axis = 'x' | 'y' | 'z'
type Sample = { t: number; x: number; y: number; z?: number }

const speed = (b: BodyState) => Math.hypot(b.vx, b.vy, b.vz)

/** Within tolerance, relative to the prediction or to a typical size when the
 *  prediction is near zero. */
export function close(measured: number, predicted: number, tolerance: number, scale = 0): boolean {
  const reference = Math.max(Math.abs(predicted), scale, 1e-9)
  return Math.abs(measured - predicted) <= tolerance * reference
}

const fmt = (v: number, unit: string) => `${v.toFixed(Math.abs(v) < 1 ? 3 : 2)} ${unit}`

export class LiveCheck {
  private readonly s: CheckSetup
  private result: CheckResult
  private start: Record<string, BodyState> = {}
  private samples: { t: number; v: number; x: number; y: number; z: number }[] = []
  private settledSince: number | null = null
  private swept = 0
  private lastRel: [number, number, number] | null = null
  private reference: number | null = null
  private drift = 0
  private scale = 0
  private travel = 0
  private lastPos: { x: number; y: number; z: number } | null = null
  private moved = false
  private done = false

  constructor(setup: CheckSetup) {
    this.s = setup
    this.result = { law: setup.law, measured: null, status: 'measuring' }
  }

  get value(): CheckResult {
    return this.result
  }

  private set(measured: string, ok: boolean, final = true): void {
    this.result = { law: this.s.law, measured, status: ok ? 'agrees' : 'differs' }
    this.done = final
  }

  step(o: StepObservation): void {
    if (this.done) return
    for (const [id, b] of Object.entries(o.bodies)) if (!(id in this.start)) this.start[id] = { ...b }
    const { law, tolerance: tol, values } = this.s
    const b = this.s.body ? o.bodies[this.s.body] : undefined

    switch (law) {
      case 'coulomb_friction': {
        if (!b) return
        this.samples.push({ t: o.t, v: speed(b), x: 0, y: 0, z: 0 })
        if (o.t < 1.5) return
        const slides = this.s.booleans?.slides ?? false
        const moving = this.samples.filter((s) => s.t > 0.3)
        if (!slides) {
          const top = Math.max(...moving.map((s) => s.v))
          this.set(top < 0.05 ? 'stays at rest' : `moves, ${fmt(top, 'm/s')}`, top < 0.05)
          return
        }
        // Acceleration as the slope of speed over time, by least squares.
        const pts = this.samples.filter((s) => s.t >= 0.2 && s.t <= 1.5)
        const n = pts.length
        const mt = pts.reduce((a, s) => a + s.t, 0) / n
        const mv = pts.reduce((a, s) => a + s.v, 0) / n
        const num = pts.reduce((a, s) => a + (s.t - mt) * (s.v - mv), 0)
        const den = pts.reduce((a, s) => a + (s.t - mt) ** 2, 0)
        const a = den > 0 ? num / den : 0
        this.set(`slides, a = ${fmt(a, 'm/s²')}`, close(a, values.acceleration ?? 0, tol))
        return
      }

      case 'projectile_range': {
        if (!b || !b.impact) return
        const s0 = this.start[this.s.body!]
        const range = b.x - s0.x
        const ok =
          close(range, values.range ?? 0, tol) && close(o.t, values.flight_time ?? 0, tol)
        this.set(`R = ${fmt(range, 'm')}, t = ${fmt(o.t, 's')}`, ok)
        return
      }

      case 'shm_period':
      case 'pendulum_period': {
        if (!b) return
        this.samples.push({ t: o.t, v: 0, x: b.x, y: b.y, z: b.z })
        // Timed from its turning points over the first three periods, then
        // settled. Crossings of the mean misread a damped spring: its mean
        // moves while the swings shrink, and once they have died out the
        // crossings are noise (a 1.30 s bounce read 1.50 s). Successive turns
        // of a damped oscillation are half a damped period apart however fast
        // it decays.
        const turns = turnTimes(this.samples, this.s.axis).slice(0, 2 * PERIODS + 1)
        if (turns.length >= 3) {
          const period = (2 * (turns[turns.length - 1] - turns[0])) / (turns.length - 1)
          this.set(`T = ${fmt(period, 's')}`, close(period, values.period ?? 0, tol), turns.length > 2 * PERIODS)
        }
        return
      }

      case 'orbital_period': {
        const src = this.s.other ? o.bodies[this.s.other] : undefined
        if (!b || !src) return
        const rel: [number, number, number] = [b.x - src.x, b.y - src.y, b.z - src.z]
        if (this.lastRel) this.swept += angleBetween(this.lastRel, rel)
        this.lastRel = rel
        if (this.swept >= 2 * Math.PI) {
          this.set(`T = ${fmt(o.t, 's')}`, close(o.t, values.period ?? 0, tol))
        }
        return
      }

      case 'archimedes': {
        if (!b) return
        const predicted = values.submerged_fraction ?? 1
        const floats = this.s.booleans?.floats ?? predicted < 1
        // Settled is about depth, not motion: a stone that sank to the floor of
        // a pool rolled on at 5 m/s and was never "at rest", and a floating
        // block may drift sideways. A sinker is settled once fully under, a
        // floater once it stops bobbing.
        const still = floats ? Math.abs(b.vy) < 0.02 : b.submerged > 0.99
        if (still) this.settledSince ??= o.t
        else this.settledSince = null
        if (this.settledSince === null || o.t - this.settledSince < 1 || o.t < 1.5) return
        const ok = floats ? close(b.submerged, predicted, tol, 0.1) : b.submerged > 0.99
        this.set(`${(100 * b.submerged).toFixed(0)} % submerged`, ok)
        return
      }

      case 'momentum_conservation': {
        const other = this.s.other ? o.bodies[this.s.other] : undefined
        if (!b || !other || !(b.impact || other.impact)) return
        const scale = Math.max(Math.abs(values.v1_final ?? 0), Math.abs(values.v2_final ?? 0))
        const ok =
          close(b.vx, values.v1_final ?? 0, tol, scale) && close(other.vx, values.v2_final ?? 0, tol, scale)
        this.set(`v₁′ = ${fmt(b.vx, 'm/s')}, v₂′ = ${fmt(other.vx, 'm/s')}`, ok)
        return
      }

      // A motion given in advance. The renderer moves the body by the same
      // formula the prediction comes from, so this confirms the renderer;
      // the model's claims are checked by the validator (`physics/motion.py`).
      case 'path_motion': {
        if (!b) return
        this.lastPos ??= this.s.origin ?? null
        if (this.lastPos) this.travel += Math.hypot(b.x - this.lastPos.x, b.y - this.lastPos.y, b.z - this.lastPos.z)
        this.lastPos = { x: b.x, y: b.y, z: b.z }
        if (speed(b) > 0.05) this.moved = true
        if (!this.moved || speed(b) > 0.01) {
          this.settledSince = null
          return
        }
        this.settledSince ??= o.t
        if (o.t - this.settledSince < 0.3) return
        const s0 = this.s.origin ?? this.start[this.s.body!]
        const d = [b.x - s0.x, b.y - s0.y, b.z - s0.z]
        const disp = Math.hypot(d[0], d[1], d[2])
        const heading = ((values.ground ?? 1) ? Math.atan2(-d[2], d[0]) : Math.atan2(d[1], d[0])) * (180 / Math.PI)
        const turn = (((heading - (values.heading ?? 0) + 540) % 360) - 180)
        const ok =
          close(this.travel, values.path_length ?? 0, tol) &&
          close(disp, values.displacement ?? 0, tol, values.path_length ?? 0) &&
          Math.abs(turn) <= Math.max(1, tol * 57.3)
        this.set(`walked ${fmt(this.travel, 'm')}, displacement ${fmt(disp, 'm')} at ${heading.toFixed(1)}°`, ok)
        return
      }

      case 'uniform_acceleration': {
        if (!b) return
        if (values.stop_time !== undefined) {
          if (speed(b) > 0.05) this.moved = true
          if (!this.moved || speed(b) > 0.01) return
          const s0 = this.s.origin ?? this.start[this.s.body!]
          const dist = Math.hypot(b.x - s0.x, b.y - s0.y, b.z - s0.z)
          const ok = close(o.t, values.stop_time, tol) && close(dist, values.stop_distance ?? 0, tol)
          this.set(`stops after ${fmt(o.t, 's')}, ${fmt(dist, 'm')} on`, ok)
          return
        }
        // No stop: the acceleration, as the slope of speed over time.
        this.samples.push({ t: o.t, v: speed(b), x: 0, y: 0, z: 0 })
        if (o.t < 1.5) return
        const pts = this.samples.filter((q) => q.t >= 0.2 && q.t <= 1.5)
        const n = pts.length
        const mt = pts.reduce((a, q) => a + q.t, 0) / n
        const mv = pts.reduce((a, q) => a + q.v, 0) / n
        const num = pts.reduce((a, q) => a + (q.t - mt) * (q.v - mv), 0)
        const den = pts.reduce((a, q) => a + (q.t - mt) ** 2, 0)
        const a = den > 0 ? Math.abs(num / den) : 0
        this.set(`a = ${fmt(a, 'm/s²')}`, close(a, values.a ?? 0, tol, 0.05))
        return
      }

      // A push or a pull. The acceleration is the slope of vx over the start of
      // the motion; a body that friction stops is timed to the moment vx
      // reaches zero, interpolated between the two steps around it.
      case 'applied_force': {
        if (!b) return
        this.samples.push({ t: o.t, v: b.vx, x: b.x, y: 0, z: 0 })
        if (!(this.s.booleans?.moves ?? true)) {
          if (o.t < 1.5) return
          const top = Math.max(...this.samples.filter((q) => q.t > 0.3).map((q) => Math.abs(q.v)))
          this.set(top < 0.05 ? 'stays at rest' : `moves, ${fmt(top, 'm/s')}`, top < 0.05)
          return
        }
        const stopTime = values.stop_time
        const end = stopTime !== undefined ? Math.min(1.5, 0.8 * stopTime) : 1.5
        const fitted = () => slope(this.samples.filter((q) => q.t >= Math.min(0.2, 0.15 * end) && q.t <= end))
        if (stopTime === undefined) {
          if (o.t < end) return
          const a = fitted()
          this.set(`a = ${fmt(a, 'm/s²')}`, close(a, values.acceleration ?? 0, tol, 0.05))
          return
        }
        const direction = Math.sign(this.samples[0].v) || 1
        const n = this.samples.length
        if (n < 2 || direction * b.vx > 0.01) {
          if (o.t > 2 * stopTime + 2) this.set('does not stop', false)
          return
        }
        const before = this.samples[n - 2]
        const share = before.v !== b.vx ? before.v / (before.v - b.vx) : 1
        const stoppedAt = before.t + Math.max(0, Math.min(1, share)) * (o.t - before.t)
        const a = fitted()
        const ok = close(a, values.acceleration ?? 0, tol, 0.05) && close(stoppedAt, stopTime, tol, 0.1)
        this.set(`a = ${fmt(a, 'm/s²')}, stops after ${fmt(stoppedAt, 's')}`, ok)
        return
      }

      case 'energy_conservation':
      case 'momentum_total': {
        if (!o.total) return
        this.reference ??= o.total.value
        this.scale = Math.max(this.scale, o.total.scale)
        this.drift = Math.max(this.drift, Math.abs(o.total.value - this.reference))
        if (o.t < 2 || this.scale <= 0) return
        const share = this.drift / this.scale
        this.set(`drift ${(100 * share).toFixed(1)} %`, share <= tol, false)
        return
      }
    }
  }
}

/** The least-squares slope of `v` over `t`: an acceleration from velocities. */
function slope(points: { t: number; v: number }[]): number {
  const n = points.length
  if (n < 2) return 0
  const mt = points.reduce((a, q) => a + q.t, 0) / n
  const mv = points.reduce((a, q) => a + q.v, 0) / n
  const num = points.reduce((a, q) => a + (q.t - mt) * (q.v - mv), 0)
  const den = points.reduce((a, q) => a + (q.t - mt) ** 2, 0)
  return den > 0 ? num / den : 0
}

/**
 * The period of an oscillation from crossings of its mean, along `axis` when
 * given, else along the axis that oscillates most once any steady drift is
 * taken out (a body bouncing while it slides would otherwise be measured along
 * the slide, which never crosses its mean). Null until three crossings.
 */
export function meanCrossingPeriod(samples: Sample[], axis?: Axis): number | null {
  const ups = upCrossings(samples, axis)
  if (ups.length < 3) return null
  return (ups[ups.length - 1] - ups[0]) / (ups.length - 1)
}

/**
 * The times an oscillation turns, maxima and minima alike, half a period
 * apart: along `axis` when given (the raw coordinate, since a damped spring's
 * turning points are evenly spaced about any fixed rest position), else along
 * the axis that oscillates most once drift is removed. Both kinds are used
 * because a heavily damped body is put to sleep by the engine within a few
 * swings: a generated car turned five times and slept after 3.2 s, two maxima
 * too few for a peak-to-peak period. A turn counts only if it swings from the
 * last one by at least a fiftieth of the largest swing seen, so the noise left
 * after a bounce has died out adds none. Each time is refined by a parabola.
 */
export function turnTimes(samples: Sample[], axis?: Axis): number[] {
  if (samples.length < 8) return []
  let values: number[]
  if (axis) {
    values = samples.map((s) => s[axis] ?? 0)
  } else {
    let best: number[] = []
    let bestRange = -1
    for (const k of ['x', 'y', 'z'] as Axis[]) {
      const r = detrend(samples, k)
      const range = Math.max(...r) - Math.min(...r)
      if (range > bestRange) [best, bestRange] = [r, range]
    }
    values = best
  }
  const W = 3
  const times: number[] = []
  let last = values[0]
  let lastKind = 0
  let largest = 0
  for (let i = W; i < values.length - W; i++) {
    let max = true
    let min = true
    for (let j = i - W; j <= i + W; j++) {
      if (values[j] > values[i]) max = false
      if (values[j] < values[i]) min = false
    }
    const kind = max && !min ? 1 : min && !max ? -1 : 0
    if (kind === 0 || kind === lastKind) continue
    const swing = Math.abs(values[i] - last)
    largest = Math.max(largest, swing)
    if (swing < 1e-4 || swing < 0.02 * largest) continue
    const [a, b, c] = [values[i - 1], values[i], values[i + 1]]
    const denom = a - 2 * b + c
    const shift = denom !== 0 ? (0.5 * (a - c)) / denom : 0
    const dt = samples[i + 1].t - samples[i].t
    times.push(samples[i].t + Math.max(-1, Math.min(1, shift)) * dt)
    last = values[i]
    lastKind = kind
  }
  return times
}

/** How many periods an oscillation check averages before it settles. */
const PERIODS = 3

/** The times an oscillation crosses its mean upwards (see `meanCrossingPeriod`). */
export function upCrossings(samples: Sample[], axis?: Axis): number[] {
  if (samples.length < 8) return []
  const axes: Axis[] = axis ? [axis] : ['x', 'y', 'z']
  let best: { axis: Axis; residual: number[]; range: number } | null = null
  for (const k of axes) {
    const residual = detrend(samples, k)
    const range = Math.max(...residual) - Math.min(...residual)
    if (!best || range > best.range) best = { axis: k, residual, range }
  }
  if (!best || best.range < 1e-4) return []
  const r = best.residual
  const ups: number[] = []
  for (let i = 1; i < samples.length; i++) {
    const a = r[i - 1]
    const b = r[i]
    if (a < 0 && b >= 0) ups.push(samples[i - 1].t + (samples[i].t - samples[i - 1].t) * (-a / (b - a)))
  }
  return ups
}

/** One coordinate with its least-squares line removed: what is left oscillates about 0. */
function detrend(samples: Sample[], k: Axis): number[] {
  const values = samples.map((s) => s[k] ?? 0)
  const n = values.length
  const mt = samples.reduce((a, s) => a + s.t, 0) / n
  const mv = values.reduce((a, v) => a + v, 0) / n
  let num = 0
  let den = 0
  for (let i = 0; i < n; i++) {
    num += (samples[i].t - mt) * (values[i] - mv)
    den += (samples[i].t - mt) ** 2
  }
  const slope = den > 0 ? num / den : 0
  return values.map((v, i) => v - mv - slope * (samples[i].t - mt))
}

function angleBetween(a: [number, number, number], b: [number, number, number]): number {
  const cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
  return Math.atan2(Math.hypot(cross[0], cross[1], cross[2]), a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
}
