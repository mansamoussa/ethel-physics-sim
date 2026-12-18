/**
 * The benchmark simulations, one by one, for review by hand.
 *
 * Every simulation of the main run (final prompts) on both models and both
 * strategies, replayed from the stored evaluation results: the same scenes the
 * Results chapter counts, so no model is called. Beside each one, what the
 * benchmark decided about it, and under it the two questions the experts
 * answer. The author grades; anyone else holding a key sees the author's
 * grades without being able to change them.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'

import { useSession } from '@/access/AccessGate'
import {
  getReviewGrades,
  getReviewItem,
  listReviewItems,
  type ReviewChecks,
  type ReviewGrade,
  type ReviewItem,
} from '@/api/client'
import { JsSimulationMessage, SimulationMessage } from '@/chat/SimulationMessage'

/** Scenario names and order as in the thesis tables. */
const SCENARIOS: [string, string][] = [
  ['inclined_plane', 'Inclined plane'],
  ['projectile', 'Projectile motion'],
  ['spring', 'Spring oscillation'],
  ['collision', 'Collision'],
  ['icy_slope', 'Icy slope'],
  ['football_kick', 'Football kick'],
  ['car_suspension', 'Car suspension'],
  ['air_track_carts', 'Air-track carts'],
  ['pendulum', 'Pendulum'],
  ['orbit', 'Planet orbit'],
  ['nested_orbit', 'Nested orbit'],
  ['buoyancy', 'Buoyancy'],
  ['charged_particle', 'Charged particle'],
  ['piston_gas', 'Gas piston'],
]
const SCENARIO_LABEL = Object.fromEntries(SCENARIOS)
const SCENARIO_ORDER = Object.fromEntries(SCENARIOS.map(([id], i) => [id, i]))
const GROUP_LABEL = { anchor: 'anchor', held_out: 'held out', out_of_domain: 'out of domain' }
const STRATEGY_LABEL = { json: 'Structured JSON', js: 'Direct JavaScript' }

function isGraded(grade?: ReviewGrade): boolean {
  return Boolean(grade && (grade.matches_request !== null || grade.physics_correct !== null))
}

function gradeMark(item: ReviewItem, grade?: ReviewGrade): { text: string; title: string; cls: string } {
  if (item.declined) return { text: '–', title: 'Declined: nothing to grade', cls: 'declined' }
  if (!isGraded(grade)) return { text: '○', title: 'Not graded yet', cls: 'open' }
  const answers = [grade!.matches_request, grade!.physics_correct]
  if (answers.includes(false)) return { text: '✗', title: 'At least one "No"', cls: 'no' }
  if (answers.includes(null)) return { text: '◐', title: 'One question answered', cls: 'part' }
  if (grade!.physics_correct === 'unclear') return { text: '?', title: 'Physics unclear', cls: 'part' }
  return { text: '✓', title: 'Both "Yes"', cls: 'yes' }
}

export function Review() {
  const session = useSession()
  const readOnly = session.role !== 'author'
  const [items, setItems] = useState<ReviewItem[] | null>(null)
  const [grades, setGrades] = useState<Record<string, ReviewGrade>>({})
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<ReviewItem | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([listReviewItems(), getReviewGrades()])
      .then(([list, stored]) => {
        const sorted = [...list.items].sort(
          (a, b) =>
            a.model.localeCompare(b.model) ||
            a.strategy.localeCompare(b.strategy) ||
            (SCENARIO_ORDER[a.scenario] ?? 99) - (SCENARIO_ORDER[b.scenario] ?? 99) ||
            a.run - b.run,
        )
        setItems(sorted)
        setGrades(stored.grades)
        const first = sorted.find((i) => !i.declined && !isGraded(stored.grades[i.trace_id]))
        setSelected((first ?? sorted[0])?.trace_id ?? null)
      })
      .catch((e: Error) => setError(e.message))
  }, [])

  useEffect(() => {
    if (!selected) return
    setDetail(null)
    getReviewItem(selected)
      .then(setDetail)
      .catch((e: Error) => setError(e.message))
  }, [selected])

  const gradable = useMemo(() => (items ?? []).filter((i) => !i.declined), [items])
  const gradedCount = gradable.filter((i) => isGraded(grades[i.trace_id])).length

  const nextUngraded = useCallback(() => {
    if (!items) return
    const start = items.findIndex((i) => i.trace_id === selected)
    const ordered = [...items.slice(start + 1), ...items.slice(0, start + 1)]
    const next = ordered.find((i) => !i.declined && !isGraded(grades[i.trace_id]))
    if (next) setSelected(next.trace_id)
  }, [items, selected, grades])

  // Groups for the list: model, then strategy.
  const groups = useMemo(() => {
    const out: { key: string; title: string; items: ReviewItem[] }[] = []
    for (const item of items ?? []) {
      const key = `${item.model}/${item.strategy}`
      let group = out.find((g) => g.key === key)
      if (!group) {
        group = { key, title: `${item.model} · ${STRATEGY_LABEL[item.strategy]}`, items: [] }
        out.push(group)
      }
      group.items.push(item)
    }
    return out
  }, [items])

  if (error) {
    return (
      <div className="page">
        <p className="error">Could not load the benchmark simulations: {error}</p>
      </div>
    )
  }
  if (!items) return <div className="page">Loading…</div>

  return (
    <div className="page review-page">
      <header className="topbar">
        <h1>Benchmark review</h1>
        <p>
          {readOnly
            ? "The author's grades of every benchmark simulation"
            : 'Grade every benchmark simulation with the two expert questions'}
        </p>
        <Link to="/" className="topbar-link">Back to chat</Link>
      </header>

      <div className="review-layout">
        <aside className="review-list">
          <div className="review-progress">
            <span>
              {gradedCount} of {gradable.length} graded
            </span>
            {!readOnly && (
              <button type="button" onClick={nextUngraded} disabled={gradedCount === gradable.length}>
                Next ungraded
              </button>
            )}
          </div>
          {groups.map((group) => (
            <section key={group.key}>
              <h3>{group.title}</h3>
              <ul>
                {group.items.map((item) => {
                  const mark = gradeMark(item, grades[item.trace_id])
                  return (
                    <li key={item.trace_id}>
                      <button
                        type="button"
                        className={item.trace_id === selected ? 'active' : undefined}
                        onClick={() => setSelected(item.trace_id)}
                        title={item.prompt}
                      >
                        <span className={`review-mark ${mark.cls}`} title={mark.title}>
                          {mark.text}
                        </span>
                        {SCENARIO_LABEL[item.scenario] ?? item.scenario}
                        <small>#{item.run + 1}</small>
                      </button>
                    </li>
                  )
                })}
              </ul>
            </section>
          ))}
        </aside>

        <main className="review-detail">
          {!detail ? (
            <p>Loading…</p>
          ) : (
            <>
              <div className="review-meta">
                <span className="badge">{detail.model}</span>
                <span className="badge">{STRATEGY_LABEL[detail.strategy]}</span>
                {detail.group && <span className="badge">{GROUP_LABEL[detail.group]}</span>}
                <span>
                  {SCENARIO_LABEL[detail.scenario] ?? detail.scenario}, phrasing {detail.run + 1} of 3
                  {detail.law ? ` · law: ${detail.law.replace(/_/g, ' ')}` : ''}
                </span>
              </div>
              <blockquote className="review-request">{detail.prompt}</blockquote>

              {detail.declined ? (
                <div className="review-declined">
                  <strong>Declined.</strong> {detail.declined_reason}
                  <p className="admin-subtle">
                    The structured pipeline answered in text; there is no simulation to grade.
                  </p>
                </div>
              ) : detail.spec ? (
                <SimulationMessage
                  key={detail.trace_id}
                  spec={detail.spec}
                  attempts={(detail.checks.repairs ?? 0) + 1}
                  traceId={detail.trace_id}
                  feedback={{
                    initial: grades[detail.trace_id] ?? null,
                    readOnly,
                    onSaved: (grade) => setGrades((g) => ({ ...g, [detail.trace_id]: grade })),
                  }}
                />
              ) : detail.html ? (
                <JsSimulationMessage
                  key={detail.trace_id}
                  html={detail.html}
                  traceId={detail.trace_id}
                  feedback={{
                    initial: grades[detail.trace_id] ?? null,
                    readOnly,
                    onSaved: (grade) => setGrades((g) => ({ ...g, [detail.trace_id]: grade })),
                  }}
                />
              ) : (
                <p className="error">This simulation has no stored scene.</p>
              )}

              <ChecksPanel strategy={detail.strategy} declined={detail.declined} checks={detail.checks} />
            </>
          )}
        </main>
      </div>
    </div>
  )
}

function yesNo(value: boolean | null | undefined, unknown = 'not scored'): string {
  return value === true ? 'yes' : value === false ? 'no' : unknown
}

function fmt(value: number | boolean | null | undefined): string {
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(3)
  if (typeof value === 'boolean') return value ? 'yes' : 'no'
  return '—'
}

/** What the benchmark decided about this simulation. */
function ChecksPanel({
  strategy,
  declined,
  checks,
}: {
  strategy: 'json' | 'js'
  declined: boolean
  checks: ReviewChecks
}) {
  const errors = checks.issues.filter((i) => i.severity !== 'warning')
  const warnings = checks.issues.filter((i) => i.severity === 'warning')

  return (
    <section className="review-checks">
      <h2>Benchmark checks</h2>
      <dl>
        {!declined && (
          <>
            <dt>Rendered</dt>
            <dd>
              {yesNo(checks.rendered)}
              {checks.render_errors.length > 0 && (
                <ul>
                  {checks.render_errors.map((e, i) => <li key={i}>{e}</li>)}
                </ul>
              )}
            </dd>

            <dt>Physics against theory</dt>
            <dd>
              {checks.physics.scored ? (
                <>
                  <span className={checks.physics.ok ? 'check-ok' : 'check-fail'}>
                    {checks.physics.ok ? 'matches' : 'does not match'}
                  </span>
                  {checks.physics.statement && <p className="admin-subtle">{checks.physics.statement}</p>}
                  {checks.physics.checks.length > 0 && (
                    <table className="review-physics">
                      <thead>
                        <tr><th>Quantity</th><th>Predicted</th><th>Measured</th><th>When</th><th /></tr>
                      </thead>
                      <tbody>
                        {checks.physics.checks.map((c, i) => (
                          <tr key={i}>
                            <td>{c.readout ?? c.quantity}</td>
                            <td>{fmt(c.predicted)}</td>
                            <td>{fmt(c.measured)}</td>
                            <td>{c.measured_at ?? ''}</td>
                            <td className={c.agrees ? 'check-ok' : 'check-fail'}>{c.agrees ? '✓' : '✗'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </>
              ) : strategy === 'js' ? (
                'not measurable: a JavaScript document declares no law to check against'
              ) : (
                'not scored'
              )}
            </dd>
          </>
        )}

        {strategy === 'json' && !declined && (
          <>
            <dt>Declared law</dt>
            <dd>
              {checks.law.declared ?? 'none'}
              {checks.law.expected && ` (scenario: ${checks.law.expected})`}
              {checks.law.match !== null && (
                <span className={checks.law.match ? 'check-ok' : 'check-fail'}>
                  {' '}{checks.law.match ? '✓' : '✗'}
                </span>
              )}
            </dd>
          </>
        )}

        {checks.fidelity && (
          <>
            <dt>Fidelity judge</dt>
            <dd>
              {checks.fidelity.verdict ?? 'not run'}
              {checks.fidelity.reason && <p className="admin-subtle">{checks.fidelity.reason}</p>}
            </dd>
          </>
        )}

        {checks.controls && (
          <>
            <dt>Expected controls</dt>
            <dd>
              {checks.controls.found} of {checks.controls.total}
              {checks.controls.missing.length > 0 && <> · missing: {checks.controls.missing.join(', ')}</>}
              {checks.controls.approximate && (
                <p className="admin-subtle">Counted as sliders and inputs; what each one changes is unknown.</p>
              )}
            </dd>
          </>
        )}

        {strategy === 'json' && (
          <>
            <dt>Repairs</dt>
            <dd>{checks.repairs ?? 0}</dd>
            <dt>Validator issues</dt>
            <dd>
              {errors.length === 0 && warnings.length === 0 ? 'none' : (
                <ul>
                  {[...errors, ...warnings].map((issue, i) => (
                    <li key={i} className={issue.severity === 'warning' ? 'admin-subtle' : undefined}>
                      [{issue.tier}/{issue.code}] {issue.message}
                      {issue.severity === 'warning' ? ' (warning)' : ''}
                    </li>
                  ))}
                </ul>
              )}
            </dd>
          </>
        )}

        {checks.defects && (
          <>
            <dt>Static defects</dt>
            <dd>
              {checks.defects.findings.length === 0 ? 'none found' : checks.defects.findings.join(', ')}
              {checks.defects.explicit_timestep !== null && (
                <p className="admin-subtle">
                  Fixed time step set explicitly: {yesNo(checks.defects.explicit_timestep)}
                </p>
              )}
            </dd>
          </>
        )}
      </dl>
    </section>
  )
}
