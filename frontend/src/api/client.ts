import type { SimulationSpec } from '@/types/spec'
import type { DiagramSpec } from '@/types/diagram'
import { clearAccessKey, getAccessKey } from '@/api/access'

const BASE = '/api'

/** Generation strategy. `js` is the RQ2 baseline: gated behind holding a key at
 *  all, not behind the author's specifically — either role may choose it. */
export type Strategy = 'json' | 'js'

/** Model profile, one per Azure OpenAI deployment: `ethel56` is the deployment
 *  Ethel uses (`Ethel_56sol`), `astra` the newer `gpt-6-astra`. */
export type ModelProfile = 'ethel56' | 'astra'

/** Requests left on a limited key; absent for unlimited keys and the author. */
export interface Quota {
  limit: number
  used: number
  remaining: number
}

export interface Session {
  /** False when no keys are configured — i.e. local development, where the
   *  gate renders nothing and everything is treated as the author. */
  auth_required: boolean
  authenticated: boolean
  role: 'author' | 'reviewer' | null
  /** `author`, or the name of the issued key. */
  name?: string | null
  quota?: Quota | null
  default_strategy: Strategy
  /** The configured `MODEL_PROFILE`, preselected in the model choice. */
  model_profile: ModelProfile
  can_switch_strategy: boolean
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system'
  content: string
}

export interface IntentInfo {
  intent: string
  confidence: number
  topic: string | null
  language: string | null
  matched: boolean
}

export interface ChatResponse {
  kind: 'text' | 'simulation' | 'diagram' | 'error'
  text: string
  spec: SimulationSpec | null
  /** Set with `kind: 'diagram'`: a 2D diagram, drawn as SVG. */
  diagram?: DiagramSpec | null
  /** Set instead of `spec` by the `js` baseline; mounted in a sandboxed frame. */
  html: string | null
  intent: IntentInfo | null
  trace_id: string | null
  generation_attempts: number
  /** The strategy the backend actually ran, which is what the trace recorded. */
  strategy: Strategy | null
  /** The model profile that answered. */
  model: ModelProfile | null
  /** Requests left on the caller's key after this one, when it is limited. */
  quota?: Quota | null
  /** The `json` strategy built nothing, and `html` was written by the `js`
   *  generator instead, without the theory checks. */
  fell_back?: boolean
}

/** `RequestInit` with headers narrowed to a plain object, so the access key can
 *  be merged in below without the `Headers | string[][]` cases of `HeadersInit`. */
type Init = Omit<RequestInit, 'headers'> & { headers?: Record<string, string> }

export async function request<T>(path: string, init?: Init): Promise<T> {
  const key = getAccessKey()
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    // Merged after `init`, not before: the previous spread order let an `init`
    // carrying its own headers drop the content type — and now the key with it.
    headers: {
      'Content-Type': 'application/json',
      ...(key ? { 'X-Access-Key': key } : {}),
      ...(init?.headers ?? {}),
    },
  })
  if (response.status === 401) {
    // The key was rejected: rotated, revoked, or mistyped. Drop it so the gate
    // comes back instead of leaving a chat box that fails on every message.
    clearAccessKey()
    throw new Error('Your access key is no longer valid. Enter it again.')
  }
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText)
    let message = detail
    try {
      message = JSON.parse(detail).detail ?? detail
    } catch {
      /* not JSON; use the raw body */
    }
    throw new Error(message || `Request failed with ${response.status}`)
  }
  return response.json() as Promise<T>
}

export const sendMessage = (
  messages: ChatMessage[],
  options: {
    strategy?: Strategy
    model?: ModelProfile
    /** The most recent simulation in the conversation, so a follow-up can edit it. */
    previous?: { spec?: SimulationSpec | null; html?: string | null; diagram?: DiagramSpec | null }
    /** The saved conversation, recorded on the request log and the trace. */
    conversationId?: string | null
  } = {},
): Promise<ChatResponse> =>
  request<ChatResponse>('/chat', {
    method: 'POST',
    // `strategy` and `model` travel with the request rather than being set on
    // the server, so switching them cannot affect a request already in flight —
    // and the trace and request log record what ran for this message.
    body: JSON.stringify({
      messages,
      strategy: options.strategy ?? null,
      model: options.model ?? null,
      previous_spec: options.previous?.spec ?? null,
      previous_html: options.previous?.html ?? null,
      previous_diagram: options.previous?.diagram ?? null,
      conversation_id: options.conversationId ?? null,
    }),
  })

/** Answer to "Is the physics correct?": `'unclear'` when the scene did not
 *  show enough to judge. */
export type PhysicsAnswer = boolean | 'unclear' | null

export interface FeedbackPayload {
  trace_id: string
  matches_request: boolean | null
  physics_correct: PhysicsAnswer
  comment: string | null
}

/** Record what a rater thought of one simulation. Joined to its generation
 *  by `trace_id` on the backend, so nothing about the scene is sent again. */
export const sendFeedback = (payload: FeedbackPayload): Promise<{ stored: boolean }> =>
  request<{ stored: boolean }>('/feedback', {
    method: 'POST',
    body: JSON.stringify(payload),
  })

export const getSession = (): Promise<Session> => request<Session>('/session')

export interface ExampleScenario {
  name: string
  law: string
  spec: SimulationSpec
}

export const listExamples = (): Promise<{ scenarios: ExampleScenario[] }> =>
  request('/examples')

export const getExample = (name: string): Promise<SimulationSpec> =>
  request(`/examples/${name}`)

export const health = (): Promise<{ ok: boolean; configured: boolean; strategy: string }> =>
  request('/health')

// ── key management (author only) ───────────────────────────────────

export interface KeyUsage {
  requests: number
  prompt_tokens: number
  completion_tokens: number
  last_request_at: string | null
}

export interface AccessKeyEntry {
  id: string
  name: string
  limit: number | null
  used: number
  remaining: number | null
  revoked: boolean
  note: string
  created_at: string
  last_used_at: string | null
  /** Whether the key is stored encrypted and can be shown again. */
  retrievable: boolean
  log: KeyUsage
}

export const listKeys = (): Promise<{ keys: AccessKeyEntry[] }> =>
  request<{ keys: AccessKeyEntry[] }>('/admin/keys')

/** Returns the new key in plain text. */
export const createKey = (body: {
  name: string
  limit: number | null
  note?: string
}): Promise<{ key: string; entry: AccessKeyEntry }> =>
  request('/admin/keys', { method: 'POST', body: JSON.stringify(body) })

export const updateKey = (
  id: string,
  body: {
    name?: string
    limit?: number
    unlimited?: boolean
    revoked?: boolean
    note?: string
    reset_usage?: boolean
  },
): Promise<{ entry: AccessKeyEntry }> =>
  request(`/admin/keys/${id}`, { method: 'PATCH', body: JSON.stringify(body) })

export const deleteKey = (id: string): Promise<{ deleted: boolean }> =>
  request(`/admin/keys/${id}`, { method: 'DELETE' })

// ── benchmark review ───────────────────────────────────────────────

export interface PhysicsCheck {
  quantity: string
  readout?: string
  predicted: number | boolean | null
  measured: number | boolean | null
  measured_at?: string
  agrees: boolean
}

/** What the benchmark decided about one stored simulation. */
export interface ReviewChecks {
  rendered: boolean | null
  render_errors: string[]
  physics:
    | { scored: false }
    | { scored: true; ok: boolean; statement?: string; checks: PhysicsCheck[]; trials?: number }
  law: { declared: string | null; expected: string | null; match: boolean | null }
  /** Absent for JavaScript, which the fidelity judge does not run on. */
  fidelity: { verdict: string | null; reason: string | null } | null
  controls: {
    found: number | null
    total: number | null
    complete: boolean | null
    missing: string[]
    approximate: boolean
  } | null
  repairs: number | null
  issues: { tier?: string; code?: string; severity?: string; path?: string; message?: string }[]
  defects: { findings: string[]; explicit_timestep: boolean | null } | null
}

export interface ReviewItem {
  trace_id: string
  scenario: string
  group: 'anchor' | 'held_out' | 'out_of_domain' | null
  law: string
  prompt: string
  run: number
  strategy: Strategy
  profile: ModelProfile
  model: string
  declined: boolean
  declined_reason?: string
  checks: ReviewChecks
  /** Only in the single-item response. */
  spec?: SimulationSpec | null
  html?: string | null
}

export interface ReviewGrade {
  matches_request: boolean | null
  physics_correct: PhysicsAnswer
  comment: string | null
  created_at?: string
}

export const listReviewItems = (): Promise<{ items: ReviewItem[] }> =>
  request('/review/items')

export const getReviewItem = (traceId: string): Promise<ReviewItem> =>
  request(`/review/items/${traceId}`)

/** The author's grades, keyed by trace id. */
export const getReviewGrades = (): Promise<{ grades: Record<string, ReviewGrade> }> =>
  request('/review/grades')

/** The key itself again, for keys stored encrypted under the author key. */
export const showKey = (id: string): Promise<{ key: string }> =>
  request(`/admin/keys/${id}/key`)

/** A new secret for an existing key; the old one stops working at once. */
export const regenerateKey = (id: string): Promise<{ key: string; entry: AccessKeyEntry }> =>
  request(`/admin/keys/${id}/regenerate`, { method: 'POST' })
