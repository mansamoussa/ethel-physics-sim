/**
 * An expert's evaluation, shared read-only with every key holder.
 *
 * The first expert evaluated in the chat: each question of a textbook asked
 * once with each strategy, every simulation graded below it. Exported from the
 * logs, anonymised, by `eval/export_expert_set.py`. Shown here as a tab of the
 * evaluation page, with the expert's grades and comments beside each
 * simulation. Nothing on it can be graded or changed.
 */

import { useEffect, useMemo, useState } from 'react'

import {
  getSharedAnswer,
  getSharedEvaluation,
  type SharedAnswer,
  type SharedAnswerDetail,
  type SharedArm,
  type SharedEvaluation as Shared,
} from '@/api/evaluation'
import type { ModelProfile } from '@/api/client'
import { Markdown } from '@/chat/Markdown'
import { JsSimulationMessage, SimulationMessage } from '@/chat/SimulationMessage'
import { DiagramMessage } from '@/chat/DiagramMessage'

const ARM_LABEL: Record<SharedArm, string> = {
  json: 'Structured JSON',
  js: 'Direct JavaScript',
  json_fallback: 'JSON → JS fallback',
  text: 'Answered in text',
}
const ARM_NOTE: Record<SharedArm, string> = {
  json: 'Built by the structured strategy and checked against theory.',
  js: 'Written as code by the model, with no checks.',
  json_fallback:
    'Asked of the structured strategy, which could not build it; the model then wrote it as code, with no checks.',
  text: 'No simulation: the request was answered in words.',
}
const MODEL_LABEL: Record<ModelProfile, string> = { astra: 'gpt-6-astra', ethel56: 'Ethel_56sol' }

function mark(a: SharedAnswer): { text: string; title: string; cls: string } {
  if (a.arm === 'text') return { text: 'T', title: 'Answered in text', cls: 'declined' }
  const g = a.grade
  if (!g || (g.matches_request === null && g.physics_correct === null))
    return { text: '–', title: 'Not graded', cls: 'open' }
  if (g.matches_request === false || g.physics_correct === false) return { text: '✗', title: 'At least one "No"', cls: 'no' }
  if (g.physics_correct === 'unclear') return { text: '?', title: 'Physics unclear', cls: 'part' }
  if (g.matches_request === null || g.physics_correct === null) return { text: '◐', title: 'One question answered', cls: 'part' }
  return { text: '✓', title: 'Both "Yes"', cls: 'yes' }
}

const answer = (v: boolean | 'unclear' | null | undefined) =>
  v === true ? 'Yes' : v === false ? 'No' : v === 'unclear' ? 'Unclear' : '—'

export function SharedEvaluation() {
  const [data, setData] = useState<Shared | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<SharedAnswerDetail | null>(null)

  useEffect(() => {
    getSharedEvaluation()
      .then((d) => {
        setData(d)
        setSelected(d.questions[0]?.answers[0]?.id ?? null)
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Could not load the shared evaluation.'))
  }, [])

  useEffect(() => {
    if (!selected) return
    setDetail(null)
    getSharedAnswer(selected)
      .then(setDetail)
      .catch(() => setDetail(null))
  }, [selected])

  // How each arm fared, for the line above the list.
  const totals = useMemo(() => {
    const out: Partial<Record<SharedArm, { n: number; graded: number; both: number }>> = {}
    for (const q of data?.questions ?? []) {
      for (const a of q.answers) {
        const t = (out[a.arm] ??= { n: 0, graded: 0, both: 0 })
        t.n++
        if (a.grade && (a.grade.matches_request !== null || a.grade.physics_correct !== null)) t.graded++
        if (a.grade?.matches_request === true && a.grade?.physics_correct === true) t.both++
      }
    }
    return out
  }, [data])

  if (error) return <p className="error">{error}</p>
  if (!data) return <p>Loading…</p>
  if (data.questions.length === 0) return <p className="admin-subtle">No shared evaluation yet.</p>
  const label = data.label ?? 'Expert'

  return (
    <div className="review-layout">
      <aside className="review-list">
        <div className="review-progress shared-summary">
          <span>
            {label}, {data.from === data.to ? data.from : `${data.from} to ${data.to}`}: {data.questions.length} questions
          </span>
          {(['json', 'json_fallback', 'js', 'text'] as SharedArm[]).map((arm) =>
            totals[arm] ? (
              <small key={arm}>
                {ARM_LABEL[arm]}: {totals[arm]!.n}
                {arm !== 'text' && ` · both “Yes” ${totals[arm]!.both} of ${totals[arm]!.graded} graded`}
              </small>
            ) : null,
          )}
        </div>
        <ul className="eval-questions">
          {data.questions.map((q) => (
            <li key={q.n}>
              <span className="eval-question-text" title={q.question}>
                {q.n}. {q.question}
              </span>
              <ul>
                {q.answers.map((a) => {
                  const m = mark(a)
                  return (
                    <li key={a.id}>
                      <button
                        type="button"
                        className={a.id === selected ? 'active' : undefined}
                        onClick={() => setSelected(a.id)}
                      >
                        <span className={`review-mark ${m.cls}`} title={m.title}>{m.text}</span>
                        {ARM_LABEL[a.arm]}
                        {a.follow_up && <small>follow-up</small>}
                      </button>
                    </li>
                  )
                })}
              </ul>
            </li>
          ))}
        </ul>
      </aside>

      <main className="review-detail">
        {!detail ? (
          <p>Loading…</p>
        ) : (
          <SharedAnswerView detail={detail} label={label} />
        )}
      </main>
    </div>
  )
}

function SharedAnswerView({ detail, label }: { detail: SharedAnswerDetail; label: string }) {
  const g = detail.grade
  return (
    <>
      <div className="review-meta">
        <span className="badge">{ARM_LABEL[detail.arm]}</span>
        {detail.model && <span className="badge">{MODEL_LABEL[detail.model] ?? detail.model}</span>}
        {detail.duration_ms !== null && <span>{(detail.duration_ms / 1000).toFixed(0)} s</span>}
      </div>
      <blockquote className="review-request">
        {detail.n}. {detail.question}
      </blockquote>
      {detail.follow_up && (
        <p className="admin-subtle">
          Answer to the follow-up: <em>{detail.follow_up}</em>
        </p>
      )}
      <p className="admin-subtle">{ARM_NOTE[detail.arm]}</p>
      {detail.declined && (detail.arm === 'json_fallback' || detail.arm === 'text') && (
        <p className="admin-subtle">
          Why the structured strategy built nothing: {detail.declined.reason ?? detail.declined.requested_physics}
        </p>
      )}

      <div className="shared-grade">
        <strong>{label}’s grade</strong>
        {g ? (
          <>
            <span>Matches the request: {answer(g.matches_request)}</span>
            <span>Physics correct: {answer(g.physics_correct)}</span>
            {g.comment && <q>{g.comment}</q>}
          </>
        ) : (
          <span>{detail.arm === 'text' ? 'Nothing to grade.' : 'Not graded.'}</span>
        )}
      </div>

      {/* No trace id: these are shown, not graded. */}
      {detail.spec ? (
        <SimulationMessage spec={detail.spec} />
      ) : detail.diagram ? (
        <DiagramMessage diagram={detail.diagram} />
      ) : detail.html ? (
        <JsSimulationMessage html={detail.html} />
      ) : (
        <div className="review-declined">
          <Markdown>{detail.arm === 'text' ? 'This request was answered in words, so there is no simulation to show.' : 'The simulation is not available.'}</Markdown>
        </div>
      )}
    </>
  )
}
