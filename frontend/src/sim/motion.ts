/**
 * A motion given in advance: where a kinematic body is at time t.
 *
 * Mirrors `simchat/physics/motion.py`; the numerical suite runs the same cases
 * through both. `Kinematics.tsx` moves the body by this every physics step,
 * so the live check of a motion law measures the renderer against the same
 * function: it confirms the renderer, not the model (see the backend module).
 * Pure, with type-only imports, so node runs it directly.
 */

import type { Motion, Vec3 } from '@/types/spec'

export type Triple = [number, number, number]

const t3 = (v: Vec3 | null | undefined): Triple => (v ? [v.x, v.y, v.z] : [0, 0, 0])
const len = (v: Triple): number => Math.hypot(v[0], v[1], v[2])

export function pathDuration(m: Motion): number {
  if (m.kind !== 'path' || !m.speed || m.speed <= 0) return 0
  return m.legs.reduce((s, leg) => s + len(t3(leg)), 0) / m.speed
}

/** When a braking `uniform` motion comes to rest, or null if it never does. */
export function stopTime(m: Motion, v0: Vec3): number | null {
  if (m.kind !== 'uniform' || !m.stop_at_rest || !m.acceleration) return null
  const a = t3(m.acceleration)
  const v = t3(v0)
  const aa = a[0] ** 2 + a[1] ** 2 + a[2] ** 2
  const dot = v[0] * a[0] + v[1] * a[1] + v[2] * a[2]
  if (aa === 0 || dot >= 0) return null
  return -dot / aa
}

/** Position and velocity at time t. */
export function motionAt(m: Motion, start: Vec3, v0: Vec3, t: number): { p: Triple; v: Triple } {
  const p0 = t3(start)
  if (m.kind === 'path') {
    const speed = m.speed ?? 0
    let walked = Math.max(0, t) * speed
    let pos: Triple = [...p0]
    for (const leg of m.legs) {
      const d = t3(leg)
      const length = len(d)
      if (length === 0) continue
      if (walked < length) {
        const f = walked / length
        return {
          p: [pos[0] + d[0] * f, pos[1] + d[1] * f, pos[2] + d[2] * f],
          v: [(d[0] / length) * speed, (d[1] / length) * speed, (d[2] / length) * speed],
        }
      }
      walked -= length
      pos = [pos[0] + d[0], pos[1] + d[1], pos[2] + d[2]]
    }
    return { p: pos, v: [0, 0, 0] }
  }
  const a = t3(m.acceleration)
  const v = t3(v0)
  const stop = stopTime(m, v0)
  const tt = stop !== null ? Math.min(t, stop) : t
  const p: Triple = [0, 1, 2].map((i) => p0[i] + v[i] * tt + 0.5 * a[i] * tt * tt) as Triple
  const vel: Triple =
    stop !== null && t >= stop ? [0, 0, 0] : ([0, 1, 2].map((i) => v[i] + a[i] * tt) as Triple)
  return { p, v: vel }
}

/** Direction in degrees counter-clockwise from +x; in `xz` (north = -z) the
 *  angle north of east. Mirrors `heading_deg`. */
export function headingDeg(d: Triple, plane: 'xy' | 'xz'): number {
  return plane === 'xz'
    ? (Math.atan2(-d[2], d[0]) * 180) / Math.PI
    : (Math.atan2(d[1], d[0]) * 180) / Math.PI
}

/** The plane a route lies in: the ground unless a leg rises or falls. */
export const pathPlane = (m: Motion): 'xy' | 'xz' => (m.legs.some((l) => Math.abs(l.y) > 1e-9) ? 'xy' : 'xz')

/** Mirrors `path_values`. */
export function pathValues(m: Motion): Record<string, number> {
  const total = m.legs.reduce<Triple>((s, l) => [s[0] + l.x, s[1] + l.y, s[2] + l.z], [0, 0, 0])
  const ground = pathPlane(m) === 'xz'
  return {
    path_length: m.legs.reduce((s, l) => s + len(t3(l)), 0),
    displacement: len(total),
    heading: headingDeg(total, ground ? 'xz' : 'xy'),
    duration: pathDuration(m),
    ground: ground ? 1 : 0,
  }
}

/** Mirrors `uniform_values`. */
export function uniformValues(m: Motion, v0: Vec3): Record<string, number> {
  const a = t3(m.acceleration)
  const v = t3(v0)
  const out: Record<string, number> = { v0: len(v), a: len(a) }
  const stop = stopTime(m, v0)
  if (stop !== null) {
    out.stop_time = stop
    out.stop_distance = len(v) ** 2 / (2 * len(a))
  }
  return out
}

/** Every point a body's motion passes through, for framing a view: the
 *  route's corners, or the uniform motion sampled to its stop or to `until`. */
export function motionExtent(m: Motion, start: Vec3, v0: Vec3, until: number): Triple[] {
  if (m.kind === 'path') {
    const pts: Triple[] = [t3(start)]
    for (const leg of m.legs) {
      const last = pts[pts.length - 1]
      pts.push([last[0] + leg.x, last[1] + leg.y, last[2] + leg.z])
    }
    return pts
  }
  const end = stopTime(m, v0) ?? until
  return Array.from({ length: 21 }, (_, i) => motionAt(m, start, v0, (end * i) / 20).p)
}
