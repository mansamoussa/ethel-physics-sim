/**
 * Values held at a moment: the range at landing, the time to the top, the
 * distance a box slid before it stopped.
 *
 * A live readout is right for watching a scene and wrong for answering most
 * questions about it. "How far does it land" asks for one number at one
 * moment, and a live position has moved on — the ball rolls — by the time
 * anyone reads it. A reviewer asked for exactly that, the schema had no way to
 * say it, and the model built a second ball moving at 1 m/s as a stopwatch.
 *
 * This module decides *when* each moment happens and keeps the value from that
 * step. It is fed once per physics step, not per rendered frame: a frame comes
 * every 16 ms at best and every 50 ms for the readout panel, which would put a
 * 1.6 s flight time off by up to 3%. It has no imports, so the numerical suite
 * runs it under node as it is, with no transcribed copy to drift.
 */

export type Moment = 'live' | 'start' | 'peak' | 'impact' | 'rest' | 'max' | 'min' | 'end'

/** One readout the tracker holds a value for. */
export interface HeldDef {
  /** The readout's label, which is also its key on `window.__simReadouts`. */
  key: string
  moment: Moment
  body: string | null
}

/** What one physics step says about one body. */
export interface BodyObservation {
  /**
   * What the body is touching after this step: an identity per other body,
   * the ground or a fluid region. Any stable string will do.
   */
  touching: string[]
  /** Vertical velocity, m/s. */
  vy: number
  speed: number
}

/** A body has moved once its speed has passed this, m/s. */
export const MOVED_SPEED = 0.05
/** At rest below max(REST_SPEED, REST_FRACTION × its top speed)… */
export const REST_SPEED = 0.01
export const REST_FRACTION = 0.01
/** …for this long, in seconds of physics time. */
export const REST_HOLD_S = 0.2
/** Vertical speed below which a body counts as no longer rising, m/s. */
const RISING = 1e-6
/**
 * A contact counts as new if the two were apart for at least this long, in
 * seconds. Long enough that a resting contact flickering for a step is not an
 * impact, short enough that any landing is.
 */
export const APART_S = 0.05

interface BodyState {
  /**
   * When the body last touched each thing it has touched.
   *
   * An impact is a *new* contact: something never touched before, or touched
   * again after the two were apart. "Free at the start, then touching" would
   * not do. Carts on an air track touch the track throughout, and their
   * collision is still an impact; and the engine computes contacts from where
   * bodies were when a step began, so a ball launched from the floor still
   * reads as touching it after its first step.
   */
  lastTouched: Map<string, number>
  /** Contacts present at the first step: where the body started, not an impact. */
  first: boolean
  impact: boolean
  peak: boolean
  rest: boolean
  previousVy: number
  topSpeed: number
  /** When the current spell below the rest speed began, and the values then. */
  slowSince: number | null
  slowValues: Record<string, number> | null
}

export class MomentTracker {
  private readonly defs: HeldDef[]
  private readonly held = new Map<string, number>()
  /** When each held value was taken, physics time: the plots mark it. */
  private readonly heldAt = new Map<string, number>()
  private previousT = 0
  private readonly extremes = new Map<string, number>()
  private readonly bodies = new Map<string, BodyState>()
  private started = false
  /** The previous step's values, for placing a moment inside the step. */
  private previous: Record<string, number> | null = null

  constructor(defs: HeldDef[]) {
    this.defs = defs.filter((d) => d.moment !== 'live')
  }

  /** Whether any readout needs this tracker at all. */
  get active(): boolean {
    return this.defs.length > 0
  }

  /**
   * The values at t = 0, taken from the mount sample: the only moment the
   * initial state can be read exactly.
   */
  begin(values: Record<string, number>): void {
    this.held.clear()
    this.heldAt.clear()
    this.previousT = 0
    this.extremes.clear()
    this.bodies.clear()
    for (const d of this.defs) {
      const v = values[d.key]
      if (v === undefined) continue
      if (d.moment === 'start') {
        this.held.set(d.key, v)
        this.heldAt.set(d.key, 0)
      }
      if (d.moment === 'max' || d.moment === 'min') this.extremes.set(d.key, v)
    }
    this.started = true
    this.previous = { ...values }
  }

  /** Feed one physics step: its end time, each body's state, each readout's value. */
  step(t: number, bodies: Record<string, BodyObservation>, values: Record<string, number>): void {
    if (!this.started) this.begin(values)

    const fired = new Map<string, Set<Moment>>()
    const restValues = new Map<string, Record<string, number>>()
    const peakValues = new Map<string, Record<string, number>>()
    const when = new Map<string, number>() // `${body}:${moment}` -> physics time
    const previous = this.previous ?? values

    for (const [id, o] of Object.entries(bodies)) {
      let s = this.bodies.get(id)
      if (!s) {
        s = {
          lastTouched: new Map(),
          first: true,
          impact: false,
          peak: false,
          rest: false,
          previousVy: o.vy,
          topSpeed: o.speed,
          slowSince: null,
          slowValues: null,
        }
        this.bodies.set(id, s)
      }
      const now = new Set<Moment>()

      for (const other of o.touching) {
        const last = s.lastTouched.get(other)
        const isNew = last === undefined ? !s.first : t - last > APART_S
        if (isNew && !s.impact) {
          s.impact = true
          now.add('impact')
          when.set(`${id}:impact`, t)
        }
        s.lastTouched.set(other, t)
      }
      s.first = false

      if (!s.peak && s.previousVy > RISING && o.vy <= RISING) {
        s.peak = true
        now.add('peak')
        // The top falls inside the step, where the vertical velocity crossed
        // zero; reading it at the step's end put the time to the top 4% late
        // at 60 steps a second. Interpolate every value to the crossing.
        const f = s.previousVy / (s.previousVy - o.vy)
        const at: Record<string, number> = {}
        for (const [k, v] of Object.entries(values)) {
          const before = previous[k]
          at[k] = before === undefined ? v : before + f * (v - before)
        }
        peakValues.set(id, at)
        when.set(`${id}:peak`, this.previousT + f * (t - this.previousT))
      }
      s.previousVy = o.vy

      s.topSpeed = Math.max(s.topSpeed, o.speed)
      if (!s.rest && s.topSpeed > MOVED_SPEED) {
        const slow = o.speed < Math.max(REST_SPEED, REST_FRACTION * s.topSpeed)
        if (!slow) {
          s.slowSince = null
          s.slowValues = null
        } else if (s.slowSince === null) {
          // The moment it came to rest is when it slowed, not when the hold
          // confirmed it, so those values are the ones kept.
          s.slowSince = t
          s.slowValues = { ...values }
        } else if (t - s.slowSince >= REST_HOLD_S) {
          s.rest = true
          now.add('rest')
          restValues.set(id, s.slowValues ?? values)
          when.set(`${id}:rest`, s.slowSince)
        }
      }

      if (now.size) fired.set(id, now)
    }

    for (const d of this.defs) {
      const v = values[d.key]
      if (v === undefined) continue
      if (d.moment === 'max' || d.moment === 'min') {
        const best = this.extremes.get(d.key)
        const better = best === undefined || (d.moment === 'max' ? v > best : v < best)
        if (better) this.extremes.set(d.key, v)
        continue
      }
      if (!d.body || this.held.has(d.key)) continue
      if (!fired.get(d.body)?.has(d.moment)) continue
      const source =
        d.moment === 'rest' ? restValues.get(d.body)
        : d.moment === 'peak' ? peakValues.get(d.body)
        : values
      const kept = source?.[d.key]
      if (kept !== undefined) {
        this.held.set(d.key, kept)
        this.heldAt.set(d.key, when.get(`${d.body}:${d.moment}`) ?? t)
      }
    }
    this.previous = { ...values }
    this.previousT = t
  }

  /**
   * The run has ended, at its time limit or at rest: hold every `end`
   * readout at these values. Called once per run, by whoever ends it; later
   * calls change nothing.
   */
  end(t: number, values: Record<string, number>): void {
    for (const d of this.defs) {
      if (d.moment !== 'end' || this.held.has(d.key)) continue
      const v = values[d.key]
      if (v === undefined) continue
      this.held.set(d.key, v)
      this.heldAt.set(d.key, t)
    }
  }

  /** When a readout's value was held (physics time), or undefined before its
   *  moment. A maximum or minimum moves with the run and has no single time. */
  when(key: string): number | undefined {
    return this.heldAt.get(key)
  }

  /** The held value of a readout, or undefined before its moment. */
  value(key: string): number | undefined {
    return this.held.get(key) ?? this.extremes.get(key)
  }

  /** Every value held so far. */
  values(): Record<string, number> {
    const out: Record<string, number> = {}
    for (const d of this.defs) {
      const v = this.value(d.key)
      if (v !== undefined) out[d.key] = v
    }
    return out
  }
}

/** The short tag shown beside a held value. */
export const MOMENT_TAG: Record<Moment, string> = {
  live: '',
  start: 'at start',
  peak: 'at the top',
  impact: 'at impact',
  rest: 'at rest',
  max: 'maximum',
  min: 'minimum',
  end: 'at the end',
}
