/**
 * A `DiagramSpec` drawn as SVG, with its sliders and readouts.
 *
 * The 2D counterpart of `SimulationRenderer`, laid out the same way: controls
 * on the left, the drawing in the middle, the values and the Theory lines on
 * the right. There is no physics loop. A slider writes through its dotted path
 * into a copy of the spec, and the drawing, the readouts and the theory are
 * recomputed from it by `geometry.ts`, the hand-written formulas the backend
 * validated the diagram with.
 *
 * Coordinates are mapped by hand from data to pixels rather than through an
 * SVG transform, so text and arrowheads keep their size whatever the scale.
 * With `equal_scale` one unit is the same number of pixels on both axes, as a
 * map or a vector diagram needs.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import type { DiagramSpec, Vector } from '@/types/diagram'
import { inferRange, SliderControl } from '@/sim/ControlsPanel'
import { resolveIn, setIn } from '@/sim/paths'
import {
  angleDeg,
  anchorOf,
  curveValue,
  curveXs,
  extent,
  GeometryError,
  head,
  magnitude,
  predict,
  readoutValue,
  resolve,
  statement,
  type Geometry,
  type Vec2,
} from '@/diagram/geometry'

/** Mirrors `DIAGRAM_ID_LISTS` in `backend/simchat/schema/diagram.py`. */
export const DIAGRAM_ID_LISTS = new Set(['points', 'vectors', 'angles', 'curves'])

declare global {
  interface Window {
    __diagramReady?: boolean
    __diagramReadouts?: Record<string, number>
    __diagramPredictions?: Record<string, number>[]
  }
}

const MARGIN = { left: 58, right: 18, top: 16, bottom: 42 }
/** Empty room around content whose axis range is chosen automatically. */
const PAD = 0.08

export function DiagramRenderer({
  spec: initial,
  height = 460,
  showControls = true,
}: {
  spec: DiagramSpec
  height?: number | string
  showControls?: boolean
}) {
  const [spec, setSpec] = useState(initial)
  useEffect(() => setSpec(initial), [initial])

  const onChange = useCallback((bind: string, value: number | string) => {
    setSpec((current) => {
      try {
        return setIn(current, bind, value, DIAGRAM_ID_LISTS)
      } catch {
        return current
      }
    })
  }, [])

  const computed = useMemo(() => {
    try {
      const g = resolve(spec)
      const readouts = spec.readouts.map((r) => {
        try {
          return { r, value: readoutValue(spec, g, r) }
        } catch {
          return { r, value: Number.NaN }
        }
      })
      const theory = spec.expected_math.map((m) => {
        try {
          const values = predict(spec, g, m)
          return { values, text: statement(m, values) }
        } catch {
          return null
        }
      })
      return { g, readouts, theory, error: null as string | null }
    } catch (e) {
      return { g: null, readouts: [], theory: [], error: e instanceof GeometryError ? e.message : String(e) }
    }
  }, [spec])

  // For the evaluation harness, as `__simReadouts` is for a scene.
  useEffect(() => {
    window.__diagramReadouts = Object.fromEntries(computed.readouts.map(({ r, value }) => [r.label, value]))
    window.__diagramPredictions = computed.theory.map((t) => t?.values ?? {})
    window.__diagramReady = true
  }, [computed])

  return (
    <div className="sim" style={{ '--sim-h': typeof height === 'number' ? `${height}px` : height } as React.CSSProperties}>
      <div className="sim-layout">
        {showControls && (
          <aside className="sim-side sim-controls">
            <div className="controls">
              <div className="controls-head">
                <span>Controls</span>
                <span className="controls-buttons">
                  <button type="button" className="reset" onClick={() => setSpec(initial)}>
                    Reset
                  </button>
                </span>
              </div>
              {spec.controls.map((control) => {
                let value = 0
                try {
                  const v = resolveIn(spec, control.bind, DIAGRAM_ID_LISTS)
                  if (typeof v === 'number') value = v
                } catch {
                  // An unresolvable bind was refused by the backend.
                }
                const range = inferRange(control, value)
                return (
                  <SliderControl key={control.bind} control={control} value={value} {...range} onChange={onChange} />
                )
              })}
            </div>
          </aside>
        )}
        <div className="sim-canvas diagram-canvas">
          {computed.g ? (
            <DiagramSvg spec={spec} g={computed.g} />
          ) : (
            <p className="error">This diagram cannot be drawn: {computed.error}</p>
          )}
        </div>
        <aside className="sim-side sim-values">
          <div className="readouts">
            {computed.readouts.length > 0 && (
              <table>
                <tbody>
                  {computed.readouts.map(({ r, value }) => (
                    <tr key={r.label}>
                      <th>{r.label}</th>
                      <td>
                        {Number.isFinite(value) ? formatValue(value) : '—'}
                        {r.unit ? <span className="unit"> {r.unit}</span> : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {computed.theory.map((t, i) =>
              t ? (
                <div className="prediction" key={i}>
                  <p>
                    <strong>Theory:</strong> {t.text}
                  </p>
                </div>
              ) : null,
            )}
          </div>
        </aside>
      </div>
    </div>
  )
}

function formatValue(v: number): string {
  const a = Math.abs(v)
  if (a !== 0 && (a < 0.01 || a >= 1e6)) return v.toExponential(2)
  return v.toFixed(a < 10 ? 2 : a < 1000 ? 1 : 0)
}

// ── the drawing ────────────────────────────────────────────────────────

function DiagramSvg({ spec, g }: { spec: DiagramSpec; g: Geometry }) {
  const box = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 600, h: 400 })
  useEffect(() => {
    const el = box.current
    if (!el) return
    const observe = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (width > 0 && height > 0) setSize({ w: width, h: height })
    })
    observe.observe(el)
    return () => observe.disconnect()
  }, [])

  const view = useMemo(() => frame(spec, g, size.w, size.h), [spec, g, size])
  const { sx, sy } = view
  const unit = spec.axes.equal_scale ? spec.axes.x.unit ?? '' : ''
  const colors = [...new Set(spec.vectors.map((v) => v.color))]
  const markerId = (color: string) => `arrow-${color.replace(/[^a-z0-9]/gi, '')}`
  // Every arrow's label, placed together so none lands on another (see `layoutLabels`).
  const labels = useMemo(
    () => layoutLabels(spec, g, sx, sy, unit, [MARGIN.left, MARGIN.top, size.w - MARGIN.right, size.h - MARGIN.bottom]),
    [spec, g, sx, sy, unit, size],
  )

  return (
    <div ref={box} className="diagram-box">
      <svg width={size.w} height={size.h} role="img" aria-label={spec.title}>
        <defs>
          {colors.map((c) => (
            <marker key={c} id={markerId(c)} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill={c} />
            </marker>
          ))}
        </defs>

        <Grid spec={spec} view={view} />

        {spec.curves.map((c) => {
          const xs = c.kind === 'data' ? curveXs(c, spec) : sampleXs(c.x_min ?? view.x0, c.x_max ?? view.x1)
          const pts = xs.map((x) => `${sx(x)},${sy(curveValue(c, x))}`).join(' ')
          return (
            <g key={c.id}>
              <polyline points={pts} fill="none" stroke={c.color} strokeWidth={2.2} />
              {c.kind === 'data' &&
                c.points.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={3.5} fill={c.color} />)}
              {c.label && xs.length > 0 && (
                <text x={sx(xs[xs.length - 1]) - 4} y={sy(curveValue(c, xs[xs.length - 1])) - 8} textAnchor="end" className="diagram-label" fill={c.color}>
                  {c.label}
                </text>
              )}
            </g>
          )
        })}

        {spec.vectors.map((v) => (
          <VectorArrow key={v.id} v={v} g={g} sx={sx} sy={sy} marker={markerId(v.color)} label={labels.get(v.id)} />
        ))}

        {spec.angles.map((a) => (
          <AngleArc key={a.id} between={a.between} label={a.label} g={g} sx={sx} sy={sy} />
        ))}

        {spec.points.map((p) => (
          <g key={p.id}>
            <circle cx={sx(p.x)} cy={sy(p.y)} r={4} className="diagram-point" />
            {p.label && (
              <text x={sx(p.x) + 7} y={sy(p.y) + 16} className="diagram-label">
                {p.label}
              </text>
            )}
          </g>
        ))}
      </svg>
    </div>
  )
}

interface View {
  sx: (x: number) => number
  sy: (y: number) => number
  x0: number
  x1: number
  y0: number
  y1: number
  w: number
  h: number
}

/** The data range shown and its mapping to pixels. */
function frame(spec: DiagramSpec, g: Geometry, w: number, h: number): View {
  const content = extent(spec, g) ?? [0, 10, 0, 10]
  const range = (lo: number | null, hi: number | null, c0: number, c1: number): [number, number] => {
    let a = lo ?? c0
    let b = hi ?? c1
    if (b - a < 1e-9) [a, b] = [a - 1, b + 1]
    const pad = PAD * (b - a)
    return [lo ?? a - pad, hi ?? b + pad]
  }
  let [x0, x1] = range(spec.axes.x.min, spec.axes.x.max, content[0], content[1])
  let [y0, y1] = range(spec.axes.y.min, spec.axes.y.max, content[2], content[3])
  const pw = Math.max(10, w - MARGIN.left - MARGIN.right)
  const ph = Math.max(10, h - MARGIN.top - MARGIN.bottom)
  let kx = pw / (x1 - x0)
  let ky = ph / (y1 - y0)
  if (spec.axes.equal_scale) {
    // The tighter scale on both axes, the other range widened about its centre.
    const k = Math.min(kx, ky)
    const cx = (x0 + x1) / 2
    const cy = (y0 + y1) / 2
    ;[x0, x1] = [cx - pw / k / 2, cx + pw / k / 2]
    ;[y0, y1] = [cy - ph / k / 2, cy + ph / k / 2]
    kx = ky = k
  }
  return {
    sx: (x) => MARGIN.left + (x - x0) * kx,
    sy: (y) => MARGIN.top + ph - (y - y0) * ky,
    x0,
    x1,
    y0,
    y1,
    w,
    h,
  }
}

function sampleXs(lo: number, hi: number, n = 200): number[] {
  if (!(hi > lo)) return []
  return Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n)
}

/** Round tick spacing: 1, 2 or 5 times a power of ten, about `target` ticks. */
function ticks(lo: number, hi: number, target = 7): number[] {
  const raw = (hi - lo) / target
  const p = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p
  const out: number[] = []
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9 * step; t += step) out.push(Math.abs(t) < 1e-12 ? 0 : t)
  return out
}

function Grid({ spec, view }: { spec: DiagramSpec; view: View }) {
  const { sx, sy, x0, x1, y0, y1, w, h } = view
  const xt = ticks(x0, x1)
  const yt = ticks(y0, y1)
  const left = MARGIN.left
  const right = w - MARGIN.right
  const top = MARGIN.top
  const bottom = h - MARGIN.bottom
  const fmt = (t: number) => (Math.abs(t) >= 1e5 || (Math.abs(t) < 1e-3 && t !== 0) ? t.toExponential(0) : String(+t.toPrecision(6)))
  const axisX = y0 <= 0 && 0 <= y1 ? sy(0) : bottom
  const axisY = x0 <= 0 && 0 <= x1 ? sx(0) : left
  return (
    <g className="diagram-grid">
      {spec.axes.grid &&
        xt.map((t) => <line key={`gx${t}`} x1={sx(t)} x2={sx(t)} y1={top} y2={bottom} className="diagram-gridline" />)}
      {spec.axes.grid &&
        yt.map((t) => <line key={`gy${t}`} x1={left} x2={right} y1={sy(t)} y2={sy(t)} className="diagram-gridline" />)}
      <line x1={left} x2={right} y1={axisX} y2={axisX} className="diagram-axis" />
      <line x1={axisY} x2={axisY} y1={top} y2={bottom} className="diagram-axis" />
      {xt.map((t) => (
        <text key={`lx${t}`} x={sx(t)} y={bottom + 16} textAnchor="middle" className="diagram-tick">
          {fmt(t)}
        </text>
      ))}
      {yt.map((t) => (
        <text key={`ly${t}`} x={left - 8} y={sy(t) + 4} textAnchor="end" className="diagram-tick">
          {fmt(t)}
        </text>
      ))}
      <text x={(left + right) / 2} y={h - 6} textAnchor="middle" className="diagram-axis-label">
        {spec.axes.x.label}
        {spec.axes.x.unit ? ` (${spec.axes.x.unit})` : ''}
      </text>
      <text transform={`translate(14 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle" className="diagram-axis-label">
        {spec.axes.y.label}
        {spec.axes.y.unit ? ` (${spec.axes.y.unit})` : ''}
      </text>
    </g>
  )
}

function VectorArrow({
  v,
  g,
  sx,
  sy,
  marker,
  label,
}: {
  v: Vector
  g: Geometry
  sx: (x: number) => number
  sy: (y: number) => number
  marker: string
  label?: LabelSpot
}) {
  const t = g.tails.get(v.id)
  const c = g.vectors.get(v.id)
  if (!t || !c) return null
  const h = head(g, v.id)
  const length = magnitude(c)
  const [x1, y1, x2, y2] = [sx(t[0]), sy(t[1]), sx(h[0]), sy(h[1])]
  return (
    <g>
      {v.show_components && (
        <g className="diagram-components" stroke={v.color}>
          <line x1={x1} y1={y1} x2={sx(t[0] + c[0])} y2={y1} />
          <line x1={sx(t[0] + c[0])} y1={y1} x2={x2} y2={y2} />
        </g>
      )}
      {length > 0 && (
        <line
          x1={x1}
          y1={y1}
          x2={x2}
          y2={y2}
          stroke={v.color}
          strokeWidth={2.6}
          strokeDasharray={v.dashed ? '8 5' : undefined}
          markerEnd={`url(#${marker})`}
        />
      )}
      {label && (
        <text x={label.x} y={label.y} textAnchor={label.anchor} className="diagram-label" fill={v.color}>
          {label.text}
        </text>
      )}
    </g>
  )
}

interface LabelSpot {
  x: number
  y: number
  anchor: 'start' | 'middle' | 'end'
  text: string
}

/**
 * Where each arrow's label goes. Each label tries spots beside its arrow, at
 * the middle and then a third of the way from either end, on the side away
 * from the drawing's centre first, and takes the first that lies inside the
 * plot and clear of every label placed before it. A label that fits nowhere
 * takes its first spot pushed inside the plot. Widths are estimated from the
 * text, which is close enough at this font size.
 */
function layoutLabels(
  spec: DiagramSpec,
  g: Geometry,
  sx: (x: number) => number,
  sy: (y: number) => number,
  unit: string,
  plot: [number, number, number, number],
): Map<string, LabelSpot> {
  const out = new Map<string, LabelSpot>()
  const taken: [number, number, number, number][] = []
  const mids = [...g.vectors.keys()].map((id) => {
    const t = g.tails.get(id)!
    const h = head(g, id)
    return [sx((t[0] + h[0]) / 2), sy((t[1] + h[1]) / 2)]
  })
  const centre = mids.length
    ? [mids.reduce((a, m) => a + m[0], 0) / mids.length, mids.reduce((a, m) => a + m[1], 0) / mids.length]
    : [0, 0]
  const overlaps = (b: [number, number, number, number]) =>
    taken.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])
  // The arrows themselves are obstacles too, as small boxes along each line,
  // so a label does not sit across another vector.
  const lines: [number, number, number, number][] = []
  for (const id of g.vectors.keys()) {
    const t = g.tails.get(id)!
    const h = head(g, id)
    const [ax, ay, bx, by] = [sx(t[0]), sy(t[1]), sx(h[0]), sy(h[1])]
    const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / 10))
    for (let i = 0; i <= n; i++) {
      const x = ax + ((bx - ax) * i) / n
      const y = ay + ((by - ay) * i) / n
      lines.push([x - 3, y - 3, x + 3, y + 3])
    }
  }
  // And every angle mark: its arc and label sit within ~46 px of the vertex.
  for (const a of spec.angles) {
    const vec = a.between.find((r) => g.vectors.has(r))
    if (!vec) continue
    const v = g.tails.get(vec)!
    lines.push([sx(v[0]) - 48, sy(v[1]) - 48, sx(v[0]) + 48, sy(v[1]) + 48])
  }
  const crosses = (b: [number, number, number, number]) =>
    lines.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])

  for (const v of spec.vectors) {
    const c = g.vectors.get(v.id)
    const t = g.tails.get(v.id)
    if (!c || !t) continue
    const length = magnitude(c)
    const text = [v.label, v.show_magnitude ? `${formatValue(length)}${unit ? ` ${unit}` : ''}` : null]
      .filter(Boolean)
      .join(' = ')
    if (!text) continue
    const h = head(g, v.id)
    const [x1, y1, x2, y2] = [sx(t[0]), sy(t[1]), sx(h[0]), sy(h[1])]
    const norm = Math.hypot(x2 - x1, y2 - y1) || 1
    let nx = -(y2 - y1) / norm
    let ny = (x2 - x1) / norm
    const mx = (x1 + x2) / 2
    const my = (y1 + y2) / 2
    if (nx * (centre[0] - mx) + ny * (centre[1] - my) > 0) [nx, ny] = [-nx, -ny]
    const width = text.length * 6.6
    const candidates: { spot: LabelSpot; box: [number, number, number, number] }[] = []
    for (const along of [0.5, 0.3, 0.7]) {
      for (const side of [1, -1]) {
        const ax = x1 + (x2 - x1) * along
        const ay = y1 + (y2 - y1) * along
        const ex = nx * side
        const ey = ny * side
        const anchor = ex > 0.3 ? 'start' : ex < -0.3 ? 'end' : 'middle'
        const x = ax + ex * 10
        const y = ay + ey * 12 + 4
        const left = anchor === 'start' ? x : anchor === 'end' ? x - width : x - width / 2
        candidates.push({ spot: { x, y, anchor, text }, box: [left - 2, y - 13, left + width + 2, y + 3] })
      }
    }
    const inside = (b: [number, number, number, number]) => b[0] >= plot[0] && b[2] <= plot[2] && b[1] >= plot[1] && b[3] <= plot[3]
    const chosen =
      candidates.find((k) => inside(k.box) && !overlaps(k.box) && !crosses(k.box)) ??
      candidates.find((k) => inside(k.box) && !overlaps(k.box)) ??
      candidates.find((k) => inside(k.box)) ??
      candidates[0]
    // Pushed inside the plot if it still runs over an edge.
    const dx = Math.max(plot[0] - chosen.box[0], Math.min(0, plot[2] - chosen.box[2]))
    const dy = Math.max(plot[1] - chosen.box[1], Math.min(0, plot[3] - chosen.box[3]))
    const spot = { ...chosen.spot, x: chosen.spot.x + dx, y: chosen.spot.y + dy }
    taken.push([chosen.box[0] + dx, chosen.box[1] + dy, chosen.box[2] + dx, chosen.box[3] + dy])
    out.set(v.id, spot)
  }
  return out
}

/** An arc between two directions at their common start. */
function AngleArc({
  between,
  label,
  g,
  sx,
  sy,
}: {
  between: string[]
  label: string | null
  g: Geometry
  sx: (x: number) => number
  sy: (y: number) => number
}) {
  if (between.length !== 2) return null
  const direction = (ref: string): number | null => {
    const axes: Record<string, number> = { 'axis:x': 0, 'axis:y': 90, 'axis:-x': 180, 'axis:-y': -90 }
    if (ref in axes) return axes[ref]
    const v = g.vectors.get(ref)
    return v ? angleDeg(v) : null
  }
  const a = direction(between[0])
  const b = direction(between[1])
  const vec = between.find((r) => g.vectors.has(r))
  if (a === null || b === null || !vec) return null
  const vertex: Vec2 = anchorOf(g, `tail:${vec}`)
  let start = a
  let sweep = ((b - a + 540) % 360) - 180 // the shorter way round, signed
  if (sweep < 0) {
    start = b
    sweep = -sweep
  }
  const r = 34
  const cx = sx(vertex[0])
  const cy = sy(vertex[1])
  const at = (deg: number): [number, number] => [cx + r * Math.cos((deg * Math.PI) / 180), cy - r * Math.sin((deg * Math.PI) / 180)]
  const [ax, ay] = at(start)
  const [bx, by] = at(start + sweep)
  const [tx, ty] = (() => {
    const mid = start + sweep / 2
    return [cx + (r + 12) * Math.cos((mid * Math.PI) / 180), cy - (r + 12) * Math.sin((mid * Math.PI) / 180)]
  })()
  return (
    <g className="diagram-angle">
      <path d={`M ${ax} ${ay} A ${r} ${r} 0 0 0 ${bx} ${by}`} fill="none" />
      {label && (
        <text x={tx} y={ty + 4} textAnchor="middle" className="diagram-label">
          {label}
        </text>
      )}
    </g>
  )
}
