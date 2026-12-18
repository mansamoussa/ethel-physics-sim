/**
 * The arithmetic of a diagram, mirroring `backend/simchat/physics/vectors.py`.
 *
 * Where each vector starts and ends, the numbers its readouts show, and the
 * values its declared relation predicts, by the same hand-written formulas on
 * both sides; the numerical suite runs the same cases through each. Pure, with
 * type-only imports, so node runs it directly.
 *
 * Directions are counter-clockwise from +x in degrees: on a map with x east
 * and y north, a displacement's `angle_deg` is its angle north of east.
 */

import type { Curve, DiagramMath, DiagramReadout, DiagramSpec, Vector } from '@/types/diagram'

export type Vec2 = [number, number]

export class GeometryError extends Error {}

export interface Geometry {
  tails: Map<string, Vec2>
  vectors: Map<string, Vec2>
  points: Map<string, Vec2>
}

export function head(g: Geometry, id: string): Vec2 {
  const t = g.tails.get(id)!
  const v = g.vectors.get(id)!
  return [t[0] + v[0], t[1] + v[1]]
}

export function anchorOf(g: Geometry, ref: string | null): Vec2 {
  if (!ref) return [0, 0]
  if (ref.startsWith('head:')) return head(g, ref.slice(5))
  if (ref.startsWith('tail:')) return g.tails.get(ref.slice(5))!
  const p = g.points.get(ref)
  if (!p) throw new GeometryError(`${ref} is not a point or a vector's head or tail`)
  return p
}

export function resolve(spec: DiagramSpec): Geometry {
  const g: Geometry = {
    tails: new Map(),
    vectors: new Map(),
    points: new Map(spec.points.map((p) => [p.id, [p.x, p.y] as Vec2])),
  }
  const byId = new Map(spec.vectors.map((v) => [v.id, v]))
  const resolving = new Set<string>()

  const anchor = (ref: string | null): Vec2 => {
    if (ref && (ref.startsWith('head:') || ref.startsWith('tail:'))) {
      const vid = ref.slice(5)
      if (!byId.has(vid)) throw new GeometryError(`${ref}: no vector ${vid}`)
      solve(vid)
    }
    return anchorOf(g, ref)
  }

  const components = (v: Vector): Vec2 => {
    if (v.kind === 'components') {
      if (v.dx == null || v.dy == null) throw new GeometryError(`vector ${v.id} needs dx and dy`)
      return [v.dx, v.dy]
    }
    if (v.kind === 'polar') {
      if (v.magnitude == null || v.angle_deg == null) {
        throw new GeometryError(`vector ${v.id} needs magnitude and angle_deg`)
      }
      const a = (v.angle_deg * Math.PI) / 180
      return [v.magnitude * Math.cos(a), v.magnitude * Math.sin(a)]
    }
    if (v.of.length === 0) throw new GeometryError(`vector ${v.id} sums nothing`)
    let sx = 0
    let sy = 0
    for (const other of v.of) {
      if (!byId.has(other)) throw new GeometryError(`vector ${v.id} sums ${other}, which does not exist`)
      if (other === v.id) throw new GeometryError(`vector ${v.id} sums itself`)
      solve(other)
      const c = g.vectors.get(other)!
      sx += c[0]
      sy += c[1]
    }
    return [sx, sy]
  }

  function solve(vid: string): void {
    if (g.vectors.has(vid)) return
    if (resolving.has(vid)) throw new GeometryError(`vectors refer to each other in a loop through ${vid}`)
    resolving.add(vid)
    const v = byId.get(vid)!
    if (v.kind === 'between') {
      const s = anchor(v.start)
      const e = anchor(v.end)
      g.tails.set(vid, s)
      g.vectors.set(vid, [e[0] - s[0], e[1] - s[1]])
    } else {
      g.tails.set(vid, anchor(v.tail))
      g.vectors.set(vid, components(v))
    }
    resolving.delete(vid)
  }

  for (const v of spec.vectors) solve(v.id)
  return g
}

export const magnitude = (v: Vec2): number => Math.hypot(v[0], v[1])
export const angleDeg = (v: Vec2): number => (Math.atan2(v[1], v[0]) * 180) / Math.PI

function stopTime(c: Curve): number | null {
  const v0 = c.v0 ?? 0
  const a = c.a ?? 0
  if (c.kind !== 'kinematics' || !c.stops_at_rest || a === 0 || v0 * a >= 0) return null
  return -v0 / a
}

export function curveValue(c: Curve, x: number): number {
  if (c.kind === 'line') return (c.slope ?? 0) * x + (c.intercept ?? 0)
  if (c.kind === 'polynomial') return c.coefficients.reduce((s, k, i) => s + k * x ** i, 0)
  if (c.kind === 'kinematics') {
    const x0 = c.x0 ?? 0
    const v0 = c.v0 ?? 0
    const a = c.a ?? 0
    const stop = stopTime(c)
    if (stop !== null && x > stop) {
      if (c.quantity === 'velocity' || c.quantity === 'acceleration') return 0
      return x0 + v0 * stop + 0.5 * a * stop * stop
    }
    if (c.quantity === 'velocity') return v0 + a * x
    if (c.quantity === 'acceleration') return a
    return x0 + v0 * x + 0.5 * a * x * x
  }
  const pts = [...c.points].sort((p, q) => p.x - q.x)
  if (pts.length === 0) throw new GeometryError(`curve ${c.id} has no data points`)
  if (x <= pts[0].x) return pts[0].y
  for (let i = 1; i < pts.length; i++) {
    if (x <= pts[i].x) {
      const a = pts[i - 1]
      const b = pts[i]
      const f = b.x !== a.x ? (x - a.x) / (b.x - a.x) : 0
      return a.y + f * (b.y - a.y)
    }
  }
  return pts[pts.length - 1].y
}

export function readoutValue(spec: DiagramSpec, g: Geometry, r: DiagramReadout): number {
  const one = (): Vec2 => {
    const v = r.of.length === 1 ? g.vectors.get(r.of[0]) : undefined
    if (!v) throw new GeometryError(`readout ${r.label} needs one vector in of`)
    return v
  }
  switch (r.quantity) {
    case 'magnitude':
      return magnitude(one())
    case 'angle_deg':
      return angleDeg(one())
    case 'x_component':
      return one()[0]
    case 'y_component':
      return one()[1]
    case 'path_length':
      return r.of.reduce((s, id) => {
        const v = g.vectors.get(id)
        if (!v) throw new GeometryError(`readout ${r.label}: unknown vector ${id}`)
        return s + magnitude(v)
      }, 0)
    case 'distance': {
      if (r.of.length !== 2) throw new GeometryError(`readout ${r.label} needs two points`)
      const a = anchorOf(g, r.of[0])
      const b = anchorOf(g, r.of[1])
      return Math.hypot(b[0] - a[0], b[1] - a[1])
    }
    case 'value_at': {
      const c = spec.curves.find((k) => k.id === r.of[0])
      if (!c || r.at == null) throw new GeometryError(`readout ${r.label} needs one curve and at`)
      return curveValue(c, r.at)
    }
  }
}

export function predict(spec: DiagramSpec, g: Geometry, m: DiagramMath): Record<string, number> {
  if (m.law === 'vector_sum' || m.law === 'path_vs_displacement') {
    let sx = 0
    let sy = 0
    let path = 0
    for (const id of m.of) {
      const v = g.vectors.get(id)
      if (!v) throw new GeometryError(`${m.law}: unknown vector ${id}`)
      sx += v[0]
      sy += v[1]
      path += magnitude(v)
    }
    if (m.law === 'vector_sum') {
      return { dx: sx, dy: sy, magnitude: Math.hypot(sx, sy), angle_deg: angleDeg([sx, sy]) }
    }
    return { path_length: path, displacement: Math.hypot(sx, sy), angle_deg: angleDeg([sx, sy]) }
  }
  if (m.law === 'components') {
    const v = g.vectors.get(m.of[0])
    if (!v || m.of.length !== 1) throw new GeometryError('components: needs one vector')
    return { x: v[0], y: v[1], magnitude: magnitude(v), angle_deg: angleDeg(v) }
  }
  const c = spec.curves.find((k) => k.id === m.of[0])
  if (!c || c.kind !== 'kinematics') throw new GeometryError('uniform_acceleration: needs one kinematics curve')
  const v0 = c.v0 ?? 0
  const a = c.a ?? 0
  const out: Record<string, number> = {}
  if (a !== 0 && v0 * a < 0) {
    out.stop_time = -v0 / a
    out.stop_distance = (v0 * v0) / (2 * Math.abs(a))
  }
  if (c.x_max != null) {
    out.position = curveValue({ ...c, quantity: 'position' }, c.x_max)
    out.velocity = curveValue({ ...c, quantity: 'velocity' }, c.x_max)
  }
  return out
}

/** The prediction in words, as the diagram's Theory line. Mirrors `statement`. */
export function statement(m: DiagramMath, values: Record<string, number>): string {
  const f = (name: string, unit = ''): string => {
    const v = values[name]
    if (v === undefined) return '—'
    return Math.abs(v) < 1e-3 || Math.abs(v) >= 1e4 ? `${v.toPrecision(3)}${unit}` : `${v.toFixed(2)}${unit}`
  }
  switch (m.law) {
    case 'vector_sum':
      return `Resultant = sum of ${m.of.join(', ')}: (${f('dx')}, ${f('dy')}), |R| = ${f('magnitude')} at ${f('angle_deg', '°')}.`
    case 'path_vs_displacement':
      return `Path length = sum of the legs' lengths = ${f('path_length')}; displacement = length of their sum = ${f('displacement')} at ${f('angle_deg', '°')}.`
    case 'components':
      return `Components: x = |v| cos θ = ${f('x')}, y = |v| sin θ = ${f('y')} (|v| = ${f('magnitude')}, θ = ${f('angle_deg', '°')}).`
    case 'uniform_acceleration': {
      const parts: string[] = []
      if ('stop_time' in values) {
        parts.push(`stops after t = −v₀/a = ${f('stop_time', ' s')}, having covered v₀²/(2|a|) = ${f('stop_distance')}`)
      }
      if ('position' in values) parts.push(`at the end of the graph x = ${f('position')}, v = ${f('velocity')}`)
      return `Uniform acceleration: ${parts.join('; ') || 'x = x₀ + v₀t + ½at²'}.`
    }
  }
}

/** The box holding every point, vector end and curve sample, or null. */
export function extent(spec: DiagramSpec, g: Geometry): [number, number, number, number] | null {
  const xs: number[] = []
  const ys: number[] = []
  const add = (p: Vec2) => {
    xs.push(p[0])
    ys.push(p[1])
  }
  g.points.forEach(add)
  for (const id of g.vectors.keys()) {
    add(g.tails.get(id)!)
    add(head(g, id))
  }
  for (const c of spec.curves) for (const x of curveXs(c, spec)) add([x, curveValue(c, x)])
  if (xs.length === 0) return null
  return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
}

export function curveXs(c: Curve, spec: DiagramSpec, n = 50): number[] {
  if (c.kind === 'data') return c.points.map((p) => p.x)
  const lo = c.x_min ?? spec.axes.x.min
  const hi = c.x_max ?? spec.axes.x.max
  if (lo == null || hi == null || hi <= lo) return []
  return Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n)
}
