/**
 * Expert evaluation: paste a list of questions, grade the answers as they come.
 *
 * Each question is answered once per chosen strategy, in the background and in
 * order, through exactly the pipeline the chat uses. The list on the left fills
 * in as answers arrive, so an expert can grade the first simulations while the
 * rest are still being generated, or close the page and come back. Questions
 * still waiting can be edited; any question can be stopped, resumed or removed,
 * and the whole list cleared. A grade already given stays in the logs, since it
 * is stored with the generation's trace rather than with the list.
 *
 * Open to the author and to keys without a request limit.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'

import { useSession } from '@/access/AccessGate'
import type { ModelProfile, ReviewGrade, Strategy } from '@/api/client'
import {
  editEvalQuestion,
  getEvalGrades,
  getEvalItem,
  listEvalItems,
  clearEval,
  removeEvalItem,
  retryEvalItem,
  stopAllEval,
  stopEvalItem,
  splitQuestions,
  submitEvalQuestions,
  type EvalItem,
} from '@/api/evaluation'
import { Markdown } from '@/chat/Markdown'
import { JsSimulationMessage, SimulationMessage } from '@/chat/SimulationMessage'
import { DiagramMessage } from '@/chat/DiagramMessage'
import { SharedEvaluation } from '@/routes/SharedEvaluation'

const STRATEGY_LABEL: Record<Strategy, string> = { json: 'Structured JSON', js: 'Direct JavaScript' }
const MODEL_LABEL: Record<ModelProfile, string> = { astra: 'gpt-6-astra', ethel56: 'Ethel_56sol' }
const POLL_MS = 4000

function isGraded(grade?: ReviewGrade): boolean {
  return Boolean(grade && (grade.matches_request !== null || grade.physics_correct !== null))
}

function statusMark(item: EvalItem, grade?: ReviewGrade): { text: string; title: string; cls: string } {
  if (item.status === 'queued') return { text: '…', title: 'Waiting', cls: 'open' }
  if (item.status === 'running') return { text: '⟳', title: 'Being generated', cls: 'part' }
  if (item.status === 'failed') return { text: '!', title: 'Failed', cls: 'no' }
  if (item.status === 'stopped') return { text: '■', title: 'Stopped', cls: 'declined' }
  if ((item.answer_kind !== 'simulation' && item.answer_kind !== 'diagram') || !item.trace_id)
    return { text: 'T', title: 'Answered in text: nothing to grade', cls: 'declined' }
  if (!isGraded(grade)) return { text: '○', title: 'Ready to grade', cls: 'open' }
  const answers = [grade!.matches_request, grade!.physics_correct]
  if (answers.includes(false)) return { text: '✗', title: 'At least one "No"', cls: 'no' }
  if (answers.includes(null)) return { text: '◐', title: 'One question answered', cls: 'part' }
  if (grade!.physics_correct === 'unclear') return { text: '?', title: 'Physics unclear', cls: 'part' }
  return { text: '✓', title: 'Both "Yes"', cls: 'yes' }
}

export function Evaluation() {
  const session = useSession()
  const [items, setItems] = useState<EvalItem[] | null>(null)
  const [grades, setGrades] = useState<Record<string, ReviewGrade>>({})
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<EvalItem | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [composing, setComposing] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)
  // A key with a request limit cannot submit a batch, but may read the
  // expert's shared evaluation, which costs no model call.
  const canSubmit = !(session.role !== 'author' && session.quota)
  const [tab, setTab] = useState<'mine' | 'shared'>(canSubmit ? 'mine' : 'shared')

  const refresh = useCallback(async () => {
    try {
      const [list, stored] = await Promise.all([listEvalItems(), getEvalGrades()])
      setItems(list.items)
      setGrades(stored.grades)
      setError(null)
      return list.items
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load your questions.')
      return null
    }
  }, [])

  useEffect(() => {
    if (!canSubmit) return
    void refresh().then((list) => {
      if (!list || list.length === 0) setComposing(true)
      else setSelected((current) => current ?? list[0].id)
    })
  }, [refresh, canSubmit])

  // Poll while anything is still waiting or being generated.
  const pending = (items ?? []).some((i) => i.status === 'queued' || i.status === 'running')
  useEffect(() => {
    if (!pending) return
    const id = window.setInterval(() => void refresh(), POLL_MS)
    return () => window.clearInterval(id)
  }, [pending, refresh])

  // Reload the shown item whenever its status changes (e.g. it just finished).
  const selectedStatus = items?.find((i) => i.id === selected)?.status
  useEffect(() => {
    if (!selected) return
    getEvalItem(selected)
      .then(setDetail)
      .catch(() => setDetail(null))
  }, [selected, selectedStatus])

  // One entry per question (in submission order), with its strategies.
  const questions = useMemo(() => {
    const out: { key: string; question: string; items: EvalItem[] }[] = []
    for (const item of [...(items ?? [])].sort((a, b) => a.created_at.localeCompare(b.created_at))) {
      const key = `${item.batch_id}/${item.question}`
      let entry = out.find((q) => q.key === key)
      if (!entry) {
        entry = { key, question: item.question, items: [] }
        out.push(entry)
      }
      entry.items.push(item)
    }
    return out
  }, [items])

  const all = items ?? []
  const ready = all.filter(
    (i) => i.status === 'done' && (i.answer_kind === 'simulation' || i.answer_kind === 'diagram') && i.trace_id,
  )
  const gradedCount = ready.filter((i) => isGraded(grades[i.trace_id!])).length
  const waiting = all.filter((i) => i.status === 'queued' || i.status === 'running').length

  const header = (
    <>
      <header className="topbar">
        <h1>Expert evaluation</h1>
        <p>
          {tab === 'mine'
            ? 'Submit your questions, then grade each simulation as it arrives'
            : 'An expert’s grades of the simulations, shared read-only'}
        </p>
        <Link to="/" className="topbar-link">Back to chat</Link>
      </header>
      <nav className="tabs" aria-label="Evaluation views">
        {canSubmit && (
          <button type="button" className={tab === 'mine' ? 'active' : undefined} onClick={() => setTab('mine')}>
            My questions
          </button>
        )}
        <button type="button" className={tab === 'shared' ? 'active' : undefined} onClick={() => setTab('shared')}>
          Expert A’s evaluation <small>read-only</small>
        </button>
      </nav>
    </>
  )

  if (tab === 'shared' || !canSubmit) {
    return (
      <div className="page review-page">
        {header}
        {!canSubmit && (
          <p className="admin-subtle">Submitting questions needs a key without a request limit. Ask the author.</p>
        )}
        <SharedEvaluation />
      </div>
    )
  }

  return (
    <div className="page review-page">
      {header}

      {error && <p className="error">{error}</p>}

      <div className="review-layout">
        <aside className="review-list">
          <div className="review-progress">
            <span>
              {gradedCount} of {ready.length} graded
              {waiting > 0 && <> · {waiting} in progress</>}
            </span>
            <button type="button" onClick={() => setComposing(true)}>
              Add questions
            </button>
          </div>
          {all.length > 0 && (
            <div className="review-progress eval-list-actions">
              {waiting > 0 && (
                <button type="button" onClick={() => void stopAllEval().then(refresh)}>
                  Stop all
                </button>
              )}
              {confirmClear ? (
                <>
                  <span>Remove all your questions?</span>
                  <button
                    type="button"
                    className="danger"
                    onClick={() =>
                      void clearEval().then(async () => {
                        setConfirmClear(false)
                        setSelected(null)
                        setDetail(null)
                        await refresh()
                        setComposing(true)
                      })
                    }
                  >
                    Remove all
                  </button>
                  <button type="button" onClick={() => setConfirmClear(false)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button type="button" onClick={() => setConfirmClear(true)} title="Grades already given stay in the logs">
                  Clear list
                </button>
              )}
            </div>
          )}
          {questions.length === 0 && <p className="admin-subtle">No questions yet.</p>}
          <ul className="eval-questions">
            {questions.map((q, n) => (
              <li key={q.key}>
                <span className="eval-question-text" title={q.question}>
                  {n + 1}. {q.question}
                </span>
                <ul>
                  {q.items.map((item) => {
                    const mark = statusMark(item, item.trace_id ? grades[item.trace_id] : undefined)
                    return (
                      <li key={item.id}>
                        <button
                          type="button"
                          className={item.id === selected && !composing ? 'active' : undefined}
                          onClick={() => {
                            setSelected(item.id)
                            setComposing(false)
                          }}
                        >
                          <span className={`review-mark ${mark.cls}`} title={mark.title}>{mark.text}</span>
                          {STRATEGY_LABEL[item.strategy]}
                          <small>{MODEL_LABEL[item.profile]}</small>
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
          {composing ? (
            <Composer
              onSubmitted={async (created) => {
                setComposing(false)
                await refresh()
                if (created[0]) setSelected(created[0].id)
              }}
              onCancel={items && items.length > 0 ? () => setComposing(false) : undefined}
            />
          ) : !detail ? (
            <p>{items && items.length > 0 ? 'Loading…' : ''}</p>
          ) : (
            <ItemDetail
              key={detail.id}
              item={detail}
              grade={detail.trace_id ? grades[detail.trace_id] : undefined}
              onGraded={(grade) =>
                detail.trace_id && setGrades((g) => ({ ...g, [detail.trace_id!]: grade }))
              }
              onChanged={async (removed) => {
                const list = await refresh()
                if (removed) setSelected(list?.[0]?.id ?? null)
                else if (selected) setDetail(await getEvalItem(selected))
              }}
            />
          )}
        </main>
      </div>
    </div>
  )
}

function Composer({
  onSubmitted,
  onCancel,
}: {
  onSubmitted: (created: EvalItem[]) => void | Promise<void>
  onCancel?: () => void
}) {
  const [paste, setPaste] = useState('')
  const [drafts, setDrafts] = useState<string[]>([])
  const [strategies, setStrategies] = useState<Record<Strategy, boolean>>({ json: true, js: true })
  const [model, setModel] = useState<ModelProfile>('astra')
  const [forceSimulation, setForceSimulation] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const chosen = (Object.keys(strategies) as Strategy[]).filter((s) => strategies[s])
  // Text still in the paste box counts too, as one question: a reviewer who
  // pastes one and submits should not have to find the split button first.
  // Blank lines are not split here, since a single question may have several
  // paragraphs; `---` lines are split as they appear (see `takeSeparated`).
  const questions = [...drafts, paste].map((d) => d.trim()).filter(Boolean)

  // Everything before the last `---` line is moved into the list the moment
  // that line is there, pasted or typed; what follows stays in the box.
  function takeSeparated(text: string) {
    const parts = text.replace(/\r\n?/g, '\n').split(/^[ \t]*---[ \t]*$/m)
    if (parts.length === 1) {
      setPaste(text)
      return
    }
    const done = parts.slice(0, -1).map((q) => q.trim()).filter(Boolean)
    setDrafts((d) => [...d.filter((x) => x.trim()), ...done])
    setPaste(parts[parts.length - 1].replace(/^\n/, ''))
  }

  async function submit() {
    if (questions.length === 0 || chosen.length === 0) return
    setBusy(true)
    try {
      const created = await submitEvalQuestions({
        questions,
        strategies: chosen,
        model,
        force_simulation: forceSimulation,
      })
      setDrafts([])
      setPaste('')
      await onSubmitted(created.items)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The questions were not submitted.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="admin-card eval-composer">
      <h2>Add questions</h2>
      <p className="admin-subtle">
        Paste or type your questions below and submit them. A line containing only{' '}
        <code>---</code> separates two questions: everything above it moves into the list at once.
        For questions separated by blank lines instead, use <em>Split into questions</em>. You can
        edit, add or remove questions in the list before submitting.
      </p>
      <textarea
        rows={6}
        value={paste}
        onChange={(e) => takeSeparated(e.target.value)}
        placeholder={'A box slides down a 30° ramp with friction…\n---\nA pendulum of length 1 m…'}
      />
      <div className="eval-row">
        <button
          type="button"
          disabled={!paste.trim()}
          onClick={() => {
            setDrafts((d) => [...d.filter((x) => x.trim()), ...splitQuestions(paste)])
            setPaste('')
          }}
        >
          Split into questions
        </button>
        <button type="button" onClick={() => setDrafts((d) => [...d, ''])}>
          Add a question
        </button>
      </div>

      {drafts.length > 0 && (
        <ol className="eval-drafts">
          {drafts.map((draft, i) => (
            <li key={i}>
              <textarea
                rows={Math.min(6, Math.max(2, draft.split('\n').length))}
                value={draft}
                onChange={(e) => setDrafts((d) => d.map((x, j) => (j === i ? e.target.value : x)))}
              />
              <button type="button" className="danger" onClick={() => setDrafts((d) => d.filter((_, j) => j !== i))}>
                Remove
              </button>
            </li>
          ))}
        </ol>
      )}

      <div className="eval-options">
        <fieldset className="strategy-group">
          <legend>Strategies</legend>
          {(['json', 'js'] as Strategy[]).map((s) => (
            <label key={s}>
              <input
                type="checkbox"
                checked={strategies[s]}
                onChange={(e) => setStrategies((v) => ({ ...v, [s]: e.target.checked }))}
              />
              {STRATEGY_LABEL[s]}
            </label>
          ))}
        </fieldset>
        <fieldset className="strategy-group">
          <legend>Model</legend>
          {(['astra', 'ethel56'] as ModelProfile[]).map((m) => (
            <label key={m}>
              <input type="radio" name="eval-model" checked={model === m} onChange={() => setModel(m)} />
              {MODEL_LABEL[m]}
            </label>
          ))}
        </fieldset>
      </div>
      <label className="eval-force">
        <input
          type="checkbox"
          checked={forceSimulation}
          onChange={(e) => setForceSimulation(e.target.checked)}
        />
        Always generate something (never answer in text)
        <span className="admin-subtle">
          Recommended for textbook examples pasted as they are, which can read like questions to
          answer in text. Each question becomes a simulation, or a 2D diagram when it asks for one.
          Unchecked, each question goes through intent detection as in the chat.
        </span>
      </label>

      {error && <p className="error">{error}</p>}
      <div className="eval-row">
        <button
          type="button"
          className="eval-submit"
          disabled={busy || questions.length === 0 || chosen.length === 0}
          onClick={() => void submit()}
        >
          Submit {questions.length} question{questions.length === 1 ? '' : 's'}
          {chosen.length > 1 && ` × ${chosen.length} strategies = ${questions.length * chosen.length} simulations`}
        </button>
        {onCancel && (
          <button type="button" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </section>
  )
}

function ItemDetail({
  item,
  grade,
  onGraded,
  onChanged,
}: {
  item: EvalItem
  grade?: ReviewGrade
  onGraded: (grade: ReviewGrade) => void
  onChanged: (removed: boolean) => void | Promise<void>
}) {
  const [text, setText] = useState(item.question)
  const [error, setError] = useState<string | null>(null)

  async function act(action: () => Promise<unknown>, removed = false) {
    try {
      await action()
      setError(null)
      await onChanged(removed)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The change was not saved.')
    }
  }

  return (
    <>
      <div className="review-meta">
        <span className="badge">{MODEL_LABEL[item.profile]}</span>
        <span className="badge">{STRATEGY_LABEL[item.strategy]}</span>
        {item.duration_ms !== null && <span>{(item.duration_ms / 1000).toFixed(0)} s</span>}
      </div>

      {item.status === 'queued' ? (
        <div className="eval-edit">
          <textarea rows={4} value={text} onChange={(e) => setText(e.target.value)} />
          <div className="eval-row">
            <button
              type="button"
              disabled={!text.trim() || text.trim() === item.question}
              onClick={() => void act(() => editEvalQuestion(item.id, text))}
            >
              Save question
            </button>
            <button type="button" onClick={() => void act(() => stopEvalItem(item.id))}>
              Stop
            </button>
            <button type="button" className="danger" onClick={() => void act(() => removeEvalItem(item.id), true)}>
              Remove
            </button>
            <span className="admin-subtle">
              Waiting{item.queue_position ? `: ${item.queue_position} before it` : ', next in line'}.
            </span>
          </div>
        </div>
      ) : (
        <blockquote className="review-request">{item.question}</blockquote>
      )}

      {error && <p className="error">{error}</p>}

      {item.status === 'running' && (
        <div className="eval-row">
          <span className="admin-subtle">Being generated…</span>
          <button type="button" onClick={() => void act(() => stopEvalItem(item.id))}>
            Stop
          </button>
        </div>
      )}

      {item.status === 'stopped' && (
        <div className="review-declined">
          <strong>Stopped.</strong> This question was not answered.
          <div className="eval-row">
            <button type="button" onClick={() => void act(() => retryEvalItem(item.id))}>
              Resume
            </button>
            <button type="button" className="danger" onClick={() => void act(() => removeEvalItem(item.id), true)}>
              Remove
            </button>
          </div>
        </div>
      )}

      {item.status === 'failed' && (
        <div className="review-declined">
          <strong>Failed.</strong> {item.error}
          <div className="eval-row">
            <button type="button" onClick={() => void act(() => retryEvalItem(item.id))}>
              Try again
            </button>
            <button type="button" className="danger" onClick={() => void act(() => removeEvalItem(item.id), true)}>
              Remove
            </button>
          </div>
        </div>
      )}

      {item.status === 'done' &&
        (item.spec ? (
          <SimulationMessage
            spec={item.spec}
            traceId={item.trace_id}
            feedback={{ initial: grade ?? null, onSaved: onGraded }}
          />
        ) : item.diagram ? (
          <DiagramMessage
            diagram={item.diagram}
            traceId={item.trace_id}
            feedback={{ initial: grade ?? null, onSaved: onGraded }}
          />
        ) : item.html ? (
          <JsSimulationMessage
            html={item.html}
            traceId={item.trace_id}
            feedback={{ initial: grade ?? null, onSaved: onGraded }}
          />
        ) : (
          <div className="review-declined">
            <Markdown>{item.text ?? ''}</Markdown>
            <p className="admin-subtle">
              {item.out_of_scope
                ? 'The system declined: this physics is outside what it can simulate.'
                : 'This request was answered in text, so there is no simulation to grade. If you meant a simulation, add it again as a new question, phrased as a request to see it.'}
            </p>
          </div>
        ))}

      {item.status === 'done' && (
        <div className="eval-row">
          <button type="button" className="danger" onClick={() => void act(() => removeEvalItem(item.id), true)}>
            Remove from my list
          </button>
          <span className="admin-subtle">A grade already given stays in the logs.</span>
        </div>
      )}
    </>
  )
}
