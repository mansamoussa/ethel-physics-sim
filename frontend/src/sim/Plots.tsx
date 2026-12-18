/**
 * Plots of the live readouts over time, under the simulation.
 *
 * A reviewer's priority for judging a scene was to make its behaviour
 * measurable: values over time, and the moments that matter marked on them.
 * Each chosen readout gets its own chart (their units differ), time on x in
 * the scene's physics clock, so a chart stays right under pause and slow
 * motion. By default a chart shows a moving window, four periods of the
 * declared law or 30 s, so an orbit running for minutes still shows a few
 * clear cycles; "Whole run" shows everything since t = 0, thinned to keep the
 * buffer bounded. (A single buffer that dropped its oldest points left the
 * chart of a 375 s orbit half empty, its axis still starting at 0 s.) A held value (the range at impact, the height at the top) is marked
 * where it was taken. There is no theory curve: the plots show what the
 * scene does, and the comparison with the declared law stays in the panel.
 *
 * Samples arrive through the readout store at 20 Hz and are drawn on a
 * canvas by reference, never through React state (see `readoutStore.ts`).
 */

import { useEffect, useMemo, useRef, useState } from 'react'

import type { ReadoutFrame, ReadoutStore } from '@/sim/readoutStore'

/** Charts shown at once; more than this and each gets too narrow to read. */
const MAX_CHARTS = 3
/** Points kept per readout for the whole run; past this, every other is dropped. */
const MAX_POINTS = 3600
/** The moving window when the declared law has no period, seconds. */
const DEFAULT_WINDOW_S = 30
const CHART_HEIGHT = 120

type Point = { t: number; v: number }
type Mark = NonNullable<ReadoutFrame['marks']>[number]

export function Plots({
  store,
  labels,
  units,
  period,
}: {
  store: ReadoutStore
  /** The live numeric readouts, in the panel's order. */
  labels: string[]
  units: Record<string, string | null | undefined>
  /** The longest period a declared law predicts, if any, seconds. */
  period?: number
}) {
  const windowS =
    period && period > 0 ? Math.min(600, Math.max(10, 4 * period)) : DEFAULT_WINDOW_S
  const [wholeRun, setWholeRun] = useState(false)
  const [chosen, setChosen] = useState<string[]>(() => labels.slice(0, 1))
  const [open, setOpen] = useState(true)
  // Two buffers per readout: the recent stretch at full rate, for the moving
  // window, and the whole run, thinned whenever it fills.
  const series = useRef(new Map<string, Point[]>())
  const recent = useRef(new Map<string, Point[]>())
  const marks = useRef<Mark[]>([])
  const lastT = useRef(-1)
  const canvases = useRef(new Map<string, HTMLCanvasElement>())
  const pending = useRef(0)

  // A readout that left the scene (a new spec) is dropped from the choice.
  useEffect(() => {
    setChosen((c) => {
      const kept = c.filter((l) => labels.includes(l))
      return kept.length > 0 ? kept : labels.slice(0, 1)
    })
  }, [labels])

  const draw = useMemo(
    () => () => {
      pending.current = 0
      for (const [label, canvas] of canvases.current) {
        const points = (wholeRun ? series : recent).current.get(label) ?? []
        const tEnd = points.length ? points[points.length - 1].t : 0
        const tStart = wholeRun ? 0 : Math.max(0, tEnd - windowS)
        drawChart(canvas, points, marks.current, units[label] ?? '', tStart, Math.max(tStart + 1, tEnd))
      }
    },
    [units, wholeRun, windowS],
  )

  useEffect(() => {
    const onFrame = () => {
      const frame = store.getSnapshot()
      if (frame.t === undefined) return
      // A relaunch or a reset starts the physics clock again.
      if (frame.t < lastT.current - 1e-6) {
        series.current.clear()
        recent.current.clear()
        marks.current = []
      }
      // A stopped run (paused, or at rest) keeps publishing the same moment;
      // it adds nothing to a chart.
      if (frame.t === lastT.current && frame.t > 0) return
      lastT.current = frame.t
      for (const s of frame.samples) {
        if (s.tag || typeof s.value !== 'number' || !Number.isFinite(s.value)) continue
        const point = { t: frame.t, v: s.value }
        let all = series.current.get(s.label) ?? []
        if (all.length >= MAX_POINTS) all = all.filter((_, i) => i % 2 === 0)
        all.push(point)
        series.current.set(s.label, all)
        const near = recent.current.get(s.label) ?? []
        near.push(point)
        while (near.length > 1 && near[0].t < frame.t - windowS) near.shift()
        recent.current.set(s.label, near)
      }
      marks.current = frame.marks ?? []
      if (open && pending.current === 0) pending.current = requestAnimationFrame(draw)
    }
    const unsubscribe = store.subscribe(onFrame)
    return () => {
      unsubscribe()
      if (pending.current) cancelAnimationFrame(pending.current)
      pending.current = 0
    }
  }, [store, draw, open, windowS])

  // Redraw once when the choice or the width changes, not only on new data.
  useEffect(() => {
    if (!open) return
    const id = requestAnimationFrame(draw)
    const resize = new ResizeObserver(() => requestAnimationFrame(draw))
    for (const c of canvases.current.values()) resize.observe(c)
    return () => {
      cancelAnimationFrame(id)
      resize.disconnect()
    }
  }, [chosen, open, draw])

  if (labels.length === 0) return null

  const toggle = (label: string) =>
    setChosen((c) =>
      c.includes(label) ? c.filter((l) => l !== label) : [...c, label].slice(-MAX_CHARTS),
    )

  return (
    <section className="sim-plots">
      <div className="sim-plots-head">
        <button type="button" className="sim-plots-toggle" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          {open ? '▾' : '▸'} Plots
        </button>
        {open && (
          <div className="sim-plot-range" role="radiogroup" aria-label="Time shown">
            {[false, true].map((whole) => (
              <button
                key={String(whole)}
                type="button"
                role="radio"
                aria-checked={wholeRun === whole}
                className={wholeRun === whole ? 'speed-option speed-option-on' : 'speed-option'}
                onClick={() => setWholeRun(whole)}
              >
                {whole ? 'Whole run' : `Last ${windowS < 60 ? windowS.toFixed(0) + ' s' : (windowS / 60).toFixed(windowS % 60 ? 1 : 0) + ' min'}`}
              </button>
            ))}
          </div>
        )}
        {open && (
          <div className="sim-plot-chips" role="group" aria-label="Readouts to plot">
            {labels.map((label) => (
              <button
                key={label}
                type="button"
                className={chosen.includes(label) ? 'sim-plot-chip sim-plot-chip-on' : 'sim-plot-chip'}
                aria-pressed={chosen.includes(label)}
                onClick={() => toggle(label)}
              >
                {label}
              </button>
            ))}
          </div>
        )}
      </div>
      {open && chosen.length > 0 && (
        <div className="sim-plot-row">
          {chosen.map((label) => (
            <figure key={label} className="sim-plot">
              <figcaption>
                {label}
                {units[label] ? ` (${units[label]})` : ''}
              </figcaption>
              <canvas
                ref={(el) => {
                  if (el) canvases.current.set(label, el)
                  else canvases.current.delete(label)
                }}
                style={{ height: CHART_HEIGHT }}
                aria-label={`${label} over time`}
              />
            </figure>
          ))}
        </div>
      )}
    </section>
  )
}

/** One chart: the series, its range, the time axis and the held moments. */
function drawChart(
  canvas: HTMLCanvasElement,
  all: Point[],
  marks: Mark[],
  unit: string,
  tMin: number,
  tMax: number,
) {
  const points = all.filter((p) => p.t >= tMin)
  const dpr = window.devicePixelRatio || 1
  const w = canvas.clientWidth
  const h = canvas.clientHeight
  if (w === 0 || h === 0) return
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr)
    canvas.height = Math.round(h * dpr)
  }
  const g = canvas.getContext('2d')
  if (!g) return
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, w, h)

  const css = getComputedStyle(canvas)
  const accent = css.getPropertyValue('--accent').trim() || '#2563eb'
  const muted = css.getPropertyValue('--muted').trim() || '#6b7280'
  const line = css.getPropertyValue('--line').trim() || '#e5e7eb'

  const left = 46
  const right = 10
  const top = 8
  const bottom = 18
  const pw = w - left - right
  const ph = h - top - bottom

  let lo = Infinity
  let hi = -Infinity
  for (const p of points) {
    lo = Math.min(lo, p.v)
    hi = Math.max(hi, p.v)
  }
  if (!Number.isFinite(lo)) [lo, hi] = [0, 1]
  // Never zoomed in below a hundredth of the value's size: a total momentum
  // that is constant up to float noise (2.000001) otherwise drew as a jump.
  const minSpan = Math.max(1e-9, 0.01 * Math.max(Math.abs(lo), Math.abs(hi)), hi === lo && lo === 0 ? 1 : 0)
  if (hi - lo < minSpan) {
    const mid = (hi + lo) / 2
    ;[lo, hi] = [mid - minSpan / 2, mid + minSpan / 2]
  }
  const pad = 0.08 * (hi - lo)
  lo -= pad
  hi += pad
  const x = (t: number) => left + ((t - tMin) / (tMax - tMin)) * pw
  const clock = (t: number) => `${t.toFixed(tMax < 10 ? 1 : 0)} s`
  const y = (v: number) => top + (1 - (v - lo) / (hi - lo)) * ph

  g.font = '10px system-ui, sans-serif'
  g.lineWidth = 1
  g.strokeStyle = line
  g.fillStyle = muted
  for (let i = 0; i <= 2; i++) {
    const v = lo + ((hi - lo) * i) / 2
    const yy = Math.round(y(v)) + 0.5
    g.beginPath()
    g.moveTo(left, yy)
    g.lineTo(w - right, yy)
    g.stroke()
    g.textAlign = 'right'
    g.textBaseline = 'middle'
    g.fillText(format(v, hi - lo), left - 6, yy)
  }
  g.textAlign = 'left'
  g.textBaseline = 'top'
  g.fillText(clock(tMin), left, h - bottom + 4)
  g.textAlign = 'right'
  g.fillText(clock(tMax), w - right, h - bottom + 4)

  // Held moments: one dashed line per distinct moment and time.
  const seen = new Set<string>()
  g.setLineDash([3, 3])
  for (const m of marks) {
    const key = `${m.moment}@${m.t.toFixed(2)}`
    if (seen.has(key) || m.t > tMax || m.t < tMin) continue
    seen.add(key)
    const xx = Math.round(x(m.t)) + 0.5
    g.strokeStyle = muted
    g.beginPath()
    g.moveTo(xx, top)
    g.lineTo(xx, top + ph)
    g.stroke()
    g.textAlign = 'left'
    g.textBaseline = 'top'
    g.fillText(m.moment, xx + 3, top)
  }
  g.setLineDash([])

  if (points.length > 1) {
    g.strokeStyle = accent
    g.lineWidth = 1.6
    g.beginPath()
    points.forEach((p, i) => (i === 0 ? g.moveTo(x(p.t), y(p.v)) : g.lineTo(x(p.t), y(p.v))))
    g.stroke()
    const last = points[points.length - 1]
    g.fillStyle = accent
    g.beginPath()
    g.arc(x(last.t), y(last.v), 2.5, 0, 2 * Math.PI)
    g.fill()
    g.textAlign = 'right'
    g.textBaseline = 'top'
    // The current value at the chart's own precision: a box at rest read
    // "5.8e-7 m/s", engine noise for zero.
    const shown = Math.abs(last.v) < 1e-3 * (hi - lo) ? 0 : last.v
    g.fillText(`${format(shown, hi - lo)}${unit ? ` ${unit}` : ''}`, w - right, top)
  }
}

/**
 * A value as the chart shows it. Given the chart's span, an axis label gets
 * the decimals that tell its lines apart: a total momentum moving between
 * 1.996 and 2.004 labelled every line "2.00".
 */
function format(v: number, span?: number): string {
  const a = Math.abs(v)
  if (a !== 0 && (a < 0.01 || a >= 1e5) && !(span && span < a * 1e-3)) return v.toExponential(1)
  if (span !== undefined && span > 0) {
    const decimals = Math.min(6, Math.max(0, Math.ceil(-Math.log10(span / 2)) + 1))
    return v.toFixed(decimals)
  }
  return v.toFixed(a < 1 ? 3 : a < 100 ? 2 : 0)
}
