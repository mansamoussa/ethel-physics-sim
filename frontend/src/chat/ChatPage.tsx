import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import { useSession } from '@/access/AccessGate'
import {
  getSession,
  sendMessage,
  type ChatMessage,
  type IntentInfo,
  type ModelProfile,
  type Quota,
  type Strategy,
} from '@/api/client'
import type { SimulationSpec } from '@/types/spec'
import { Markdown } from '@/chat/Markdown'
import { JsSimulationMessage, SimulationMessage } from '@/chat/SimulationMessage'
import { DiagramMessage } from '@/chat/DiagramMessage'
import { ConversationList } from '@/chat/ConversationList'
import {
  deleteConversation,
  getConversation,
  listConversations,
  newConversationId,
  renameConversation,
  type ConversationSummary,
} from '@/api/conversations'
import type { DiagramSpec } from '@/types/diagram'

interface Message {
  id: string
  role: 'user' | 'assistant'
  /** `pending`: the server's placeholder for a reply it is still writing
   *  (`backend/simchat/conversations.py`), seen in a reopened conversation. */
  kind: 'text' | 'simulation' | 'diagram' | 'error' | 'pending'
  text: string
  /** When a `pending` reply was asked for (ISO time). */
  startedAt?: string
  spec?: SimulationSpec | null
  /** A 2D diagram, when the visualization branch produced this turn. */
  diagram?: DiagramSpec | null
  /** The `js` baseline's standalone document, when that strategy produced this turn. */
  html?: string | null
  intent?: IntentInfo | null
  attempts?: number
  /** Identifies the generation behind this turn, so learner feedback can be
   *  joined to its prompt, repairs, fidelity verdict and latency. */
  traceId?: string | null
  /** Strategy the backend reported running, recorded per message: a mid-thread
   *  switch must not relabel the turns that came before it. */
  strategy?: Strategy | null
  /** Model profile the backend reported answering with, per message. */
  model?: ModelProfile | null
  /** Asked of `json`, written by `js` because the structured strategy built nothing. */
  fellBack?: boolean
  /** Wall-clock time the answer took, milliseconds. Assistant turns only. */
  durationMs?: number
}

/** `3.4 s` below a minute, `1 m 12 s` above it. */
function formatDuration(ms: number): string {
  const seconds = ms / 1000
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  return `${Math.floor(seconds / 60)} m ${String(Math.floor(seconds % 60)).padStart(2, '0')} s`
}

/**
 * A live counter that re-renders only itself.
 *
 * Its own component on purpose. `ChatPage` renders the whole thread, and a
 * thread can contain several mounted `SimulationRenderer`s with physics
 * running; ticking a counter in ChatPage's state would re-render all of them
 * ten times a second. That is the same hazard `sim/readoutStore.ts` exists to
 * avoid — keep high-frequency updates out of any tree holding a canvas.
 */
function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 100)
    return () => window.clearInterval(id)
  }, [])

  return <span className="elapsed">{formatDuration(Math.max(0, now - since))}</span>
}

const SUGGESTIONS = [
  'Show me what happens to a steel box on a 30° wooden ramp',
  'Can I see two balls colliding elastically?',
  'What is the difference between static and kinetic friction?',
  'Visualise a mass oscillating on a spring',
]

/** Offered to any signed-in role — `can_switch_strategy` is `role is not None`,
 *  and both keys may generate either way; it is hidden from a session with no
 *  role at all. Radios rather than a `select`: two options, both worth reading
 *  at a glance, in a sidebar with room for them. */
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'json', label: 'json — structured spec' },
  { value: 'js', label: 'js — llm code' },
]

/** Same gate and same form as the strategy: every model call of the next
 *  message goes to the chosen deployment. */
const MODELS: { value: ModelProfile; label: string }[] = [
  { value: 'astra', label: 'gpt-6-astra' },
  { value: 'ethel56', label: 'Ethel_56sol' },
]

/** How often a reply still being written is looked for, ms. */
const POLL_MS = 3000

/** The conversation open in this browser, kept across reloads. A convenience
 *  only: storage can be blocked, and then the page starts on a new chat. */
const OPEN_KEY = 'simchat.openConversation'
function readOpenConversation(): string | null {
  try {
    return window.localStorage.getItem(OPEN_KEY)
  } catch {
    return null
  }
}
function writeOpenConversation(id: string | null): void {
  try {
    if (id) window.localStorage.setItem(OPEN_KEY, id)
    else window.localStorage.removeItem(OPEN_KEY)
  } catch {
    // Storage blocked: the conversation is still saved, just not reopened.
  }
}

// Random rather than counted: a reopened conversation brings its own ids, and
// a counter restarted by a reload would hand out the same ones again.
let counter = 0
const nextId = () => `m${Date.now().toString(36)}${(++counter).toString(36)}${Math.random().toString(36).slice(2, 6)}`

export function ChatPage() {
  const session = useSession()
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  // The conversation on screen, saved after every answer; null until the first
  // message of a new one.
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [saveError, setSaveError] = useState<string | null>(null)
  const [startedAt, setStartedAt] = useState(0)
  const [strategy, setStrategy] = useState<Strategy>(session.default_strategy)
  const [model, setModel] = useState<ModelProfile>(session.model_profile ?? 'astra')
  // Requests left on a limited key; `null` for unlimited keys and the author.
  const [quota, setQuota] = useState<Quota | null>(session.quota ?? null)
  // Shown as soon as the last allowed answer arrives, rather than after a
  // refused attempt: the composer is disabled and says why.
  const limitReached = quota !== null && quota.remaining === 0
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, busy])

  // A reply the server is still writing in the conversation on screen, asked
  // for from a page that has since closed or moved on: shown as it comes.
  const waiting = !busy && messages.some((m) => m.kind === 'pending')

  function refreshList() {
    listConversations()
      .then(setConversations)
      .catch(() => undefined)
  }

  // The conversation last open comes back with the page: a reply asked for
  // before leaving is then there, or on its way.
  useEffect(() => {
    refreshList()
    const last = readOpenConversation()
    if (last) void openConversation(last, true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => writeOpenConversation(conversationId), [conversationId])

  // Until it lands, the conversation is read again every few seconds, as the
  // evaluation page reads its queue.
  useEffect(() => {
    if (!waiting || !conversationId) return
    const id = conversationId
    const timer = window.setInterval(() => {
      getConversation<Message>(id)
        .then((saved) => {
          if (saved.messages.some((m) => m.kind === 'pending')) return
          setMessages(saved.messages)
          refreshList()
        })
        .catch(() => undefined)
    }, POLL_MS)
    return () => window.clearInterval(timer)
  }, [waiting, conversationId])

  /** Start a new conversation. The server keeps the one on screen, so nothing
   *  is lost and nothing needs confirming. */
  function newChat() {
    setMessages([])
    setInput('')
    setConversationId(null)
    setSaveError(null)
  }

  async function openConversation(id: string, restoring = false) {
    if (busy || (!restoring && id === conversationId)) return
    try {
      const saved = await getConversation<Message>(id)
      setMessages(saved.messages)
      setConversationId(id)
      setInput('')
      setSaveError(null)
    } catch (error) {
      if (restoring) writeOpenConversation(null)
      else setSaveError(error instanceof Error ? error.message : 'This conversation could not be opened.')
    }
  }

  function renameOne(id: string, title: string) {
    renameConversation(id, title)
      .then((saved) => setConversations((list) => list.map((c) => (c.id === id ? { ...c, title: saved.title } : c))))
      .catch(() => undefined)
  }

  /** Deletes the saved conversation; its traces and request log stay. */
  function deleteOne(id: string) {
    deleteConversation(id)
      .then(() => {
        setConversations((list) => list.filter((c) => c.id !== id))
        if (id === conversationId) newChat()
      })
      .catch(() => undefined)
  }

  async function submit(text: string) {
    const trimmed = text.trim()
    if (!trimmed || busy || limitReached) return

    const id = conversationId ?? newConversationId()
    setConversationId(id)
    const outgoing: Message = { id: nextId(), role: 'user', kind: 'text', text: trimmed }
    // The server records the turn; the list shows it at once.
    setConversations((list) => {
      const known = list.find((c) => c.id === id)
      const now = new Date().toISOString()
      const entry: ConversationSummary = known
        ? { ...known, updated_at: now, pending: true }
        : { id, title: trimmed.length > 80 ? `${trimmed.slice(0, 79)}…` : trimmed, created_at: now, updated_at: now, count: 2, pending: true }
      return [entry, ...list.filter((c) => c.id !== id)]
    })
    const history = [...messages, outgoing]
    setMessages(history)
    setInput('')
    setBusy(true)

    const began = Date.now()
    setStartedAt(began)

    try {
      const payload: ChatMessage[] = history.map((m) => ({
        role: m.role,
        // Assistant turns carry the explanation, not the spec — the model does
        // not need to re-read a scene it already produced.
        content: m.text,
      }))
      // Only send an override when this session is allowed one; otherwise the
      // server's configured default applies.
      // The simulation already on screen travels with the request, so a
      // follow-up such as "make the ramp steeper" edits that scene instead of
      // generating a new one from the text alone. The most recent one only,
      // even when a text answer came after it.
      const latest = [...messages].reverse().find((m) => m.spec || m.html || m.diagram)
      const previous = latest
        ? { spec: latest.spec ?? null, html: latest.html ?? null, diagram: latest.diagram ?? null }
        : undefined
      const response = await sendMessage(
        payload,
        session.can_switch_strategy
          ? { strategy, model, previous, conversationId: id }
          : { previous, conversationId: id },
      )
      const reply: Message = {
          id: nextId(),
          role: 'assistant',
          kind: response.kind,
          text: response.text,
          spec: response.spec,
          html: response.html,
          diagram: response.diagram ?? null,
          intent: response.intent,
          attempts: response.generation_attempts,
          traceId: response.trace_id,
          strategy: response.strategy,
          model: response.model,
          fellBack: response.fell_back ?? false,
          durationMs: Date.now() - began,
        }
      setMessages([...history, reply])
      refreshList()
      if (response.quota !== undefined) setQuota(response.quota ?? null)
    } catch (error) {
      // A refused message (limit reached) did not count, but the counter may be
      // stale if the limit was changed meanwhile: ask the server.
      void getSession()
        .then((s) => setQuota(s.quota ?? null))
        .catch(() => undefined)
      const failure: Message = {
        id: nextId(),
        role: 'assistant',
        kind: 'error',
        text: error instanceof Error ? error.message : 'Something went wrong.',
        // Timed too: how long a failure took is diagnostic. A timeout and a
        // rejected request look identical in the text and nothing alike here.
        durationMs: Date.now() - began,
      }
      setMessages([...history, failure])
      refreshList()
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page page-chat">
      {/* Navigation and settings live here rather than in the top bar, which had
          grown to six controls competing with the title. The bar now carries
          identity only. */}
      <aside className="sidebar">
        <button
          type="button"
          className="sidebar-action"
          onClick={newChat}
          disabled={busy || messages.length === 0}
          title="Start a new conversation; this one stays in the list below"
        >
          New chat
        </button>

        <Link to="/gallery" className="sidebar-action">
          Reference scenarios
        </Link>

        <Link to="/review" className="sidebar-action">
          Benchmark review
        </Link>

        {/* Every key may read the shared expert evaluation; only keys without
            a request limit may submit their own questions there. */}
        {session.role && (
          <Link to="/evaluation" className="sidebar-action">
            Expert evaluation
          </Link>
        )}

        {session.can_switch_strategy && (
          // `fieldset` rather than a wrapping div: it groups the two radios for
          // a screen reader, and `disabled` on it disables both inputs, which is
          // what `busy` needs to do while an answer is in flight.
          <fieldset className="strategy-group" disabled={busy}>
            <legend title="Generation strategy for the next message">Strategy</legend>
            {STRATEGIES.map(({ value, label }) => (
              <label key={value}>
                <input
                  type="radio"
                  name="strategy"
                  value={value}
                  checked={strategy === value}
                  onChange={() => setStrategy(value)}
                />
                {label}
              </label>
            ))}
          </fieldset>
        )}

        {session.can_switch_strategy && (
          <fieldset className="strategy-group" disabled={busy}>
            <legend title="Model deployment for the next message">Model</legend>
            {MODELS.map(({ value, label }) => (
              <label key={value}>
                <input
                  type="radio"
                  name="model"
                  value={value}
                  checked={model === value}
                  onChange={() => setModel(value)}
                />
                {label}
              </label>
            ))}
          </fieldset>
        )}

        {quota && (
          <div
            className={quota.remaining === 0 ? 'quota-counter empty' : 'quota-counter'}
            role="status"
            title="Every message counts against your key"
          >
            <span className="quota-label">Requests left</span>
            <span className="quota-value">
              {quota.remaining} of {quota.limit}
            </span>
          </div>
        )}

        {session.role === 'author' && session.auth_required && (
          <Link to="/admin" className="sidebar-action">
            Manage keys
          </Link>
        )}

        <ConversationList
          conversations={conversations}
          activeId={conversationId}
          disabled={busy}
          onOpen={(id) => void openConversation(id)}
          onRename={renameOne}
          onDelete={deleteOne}
        />
        {saveError && <p className="conversations-error" role="status">{saveError}</p>}

        {session.auth_required && (
          <button type="button" className="sidebar-action sidebar-foot" onClick={session.signOut}>
            Sign out
          </button>
        )}
      </aside>

      <div className="column">
        <header className="topbar">
          <h1>simchat</h1>
          {/* Which build is actually being served. Inlined by Vite at build time
              from the `VITE_APP_VERSION` arg the Dockerfile receives, so it says
              `dev` under `npm run dev` and `2026-08-08_1` on a deployed image —
              enough to tell a landed deploy from a cached page without opening
              the Azure portal. */}
          <span className="build-tag" title="Deployed build">
            build {import.meta.env.VITE_APP_VERSION ?? 'dev'}
          </span>
          <p>AI-generated interactive physics simulations</p>
        </header>

        <main className="thread">
          {messages.length === 0 && (
            <div className="empty">
              <h2>Ask to see some physics.</h2>
              <p>
                Ordinary questions get an ordinary answer. Ask to <em>see</em> something and
                you get a simulation you can adjust.
              </p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} type="button" onClick={() => submit(s)} disabled={limitReached}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <article key={message.id} className={`msg ${message.role} ${message.kind}`}>
              {message.role === 'user' ? (
                <p>{message.text}</p>
              ) : message.kind === 'simulation' && message.spec ? (
                <SimulationMessage
                    spec={message.spec}
                    attempts={message.attempts}
                    traceId={message.traceId}
                  />
              ) : message.kind === 'diagram' && message.diagram ? (
                <DiagramMessage
                  diagram={message.diagram}
                  attempts={message.attempts}
                  traceId={message.traceId}
                />
              ) : message.kind === 'simulation' && message.html ? (
                <JsSimulationMessage
                  html={message.html}
                  note={message.text}
                  traceId={message.traceId}
                />
              ) : message.kind === 'error' ? (
                <p className="error">{message.text}</p>
              ) : message.kind === 'pending' ? (
                <p className="pending-remote">
                  Answering… <Elapsed since={Date.parse(message.startedAt ?? '') || Date.now()} />
                </p>
              ) : (
                <Markdown>{message.text}</Markdown>
              )}

              {(message.intent || message.durationMs !== undefined) && (
                <footer className="msg-meta">
                  {message.strategy && session.can_switch_strategy && (
                    <span title={message.fellBack
                      ? 'Asked of json, which could not build it; written by js without the theory checks'
                      : 'Strategy that generated this turn'}>
                      {message.fellBack ? 'json → js (unchecked)' : message.strategy}
                    </span>
                  )}
                  {message.model && session.can_switch_strategy && (
                    <span title="Model that answered this turn">
                      {MODELS.find((m) => m.value === message.model)?.label ?? message.model}
                    </span>
                  )}
                  {message.intent && (
                    <span title="Intent classification for this turn">
                      {message.intent.intent} · {(message.intent.confidence * 100).toFixed(0)}%
                      {message.intent.matched ? '' : ' (below threshold)'}
                    </span>
                  )}
                  {message.durationMs !== undefined && (
                    <span className="elapsed" title="Time from sending to this answer">
                      {formatDuration(message.durationMs)}
                    </span>
                  )}
                </footer>
              )}
            </article>
          ))}

          {busy && (
            <div className="msg assistant pending">
              Thinking… <Elapsed since={startedAt} />
            </div>
          )}
          <div ref={bottomRef} />
        </main>

        {limitReached && (
          <p className="limit-notice" role="alert">
            Your request limit has been reached. Ask the author for more.
          </p>
        )}
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault()
            void submit(input)
          }}
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void submit(input)
              }
            }}
            placeholder={
              limitReached ? 'Request limit reached' : 'Ask a question, or ask to see something…'
            }
            rows={2}
            disabled={busy || waiting || limitReached}
          />
          <button type="submit" disabled={busy || waiting || limitReached || !input.trim()}>
            Send
          </button>
        </form>
      </div>
    </div>
  )
}
