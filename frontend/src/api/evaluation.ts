/** Expert evaluation: submit questions in a batch, read back their answers. */

import type { SimulationSpec } from '@/types/spec'
import type { DiagramSpec } from '@/types/diagram'
import { request, type ModelProfile, type ReviewGrade, type Strategy } from '@/api/client'

export type EvalStatus = 'queued' | 'running' | 'done' | 'failed' | 'stopped'

export interface EvalItem {
  id: string
  batch_id: string
  question: string
  strategy: Strategy
  profile: ModelProfile
  status: EvalStatus
  /** How many items are answered before this one; 0 is next. */
  queue_position: number | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  duration_ms: number | null
  answer_kind: 'simulation' | 'diagram' | 'text' | 'error' | null
  text: string | null
  trace_id: string | null
  intent: { intent: string; confidence: number; matched: boolean; forced?: boolean } | null
  /** Something is always built: the classifier only chooses a simulation or a diagram. */
  force_simulation: boolean
  out_of_scope: boolean
  error: string | null
  /** Only in the single-item response. */
  spec?: SimulationSpec | null
  html?: string | null
  diagram?: DiagramSpec | null
}

export const listEvalItems = (): Promise<{ items: EvalItem[] }> => request('/evaluation/items')

export const getEvalItem = (id: string): Promise<EvalItem> => request(`/evaluation/items/${id}`)

export const submitEvalQuestions = (body: {
  questions: string[]
  strategies: Strategy[]
  model: ModelProfile
  force_simulation: boolean
}): Promise<{ items: EvalItem[] }> =>
  request('/evaluation/items', { method: 'POST', body: JSON.stringify(body) })

export const editEvalQuestion = (id: string, question: string): Promise<{ item: EvalItem }> =>
  request(`/evaluation/items/${id}`, { method: 'PATCH', body: JSON.stringify({ question }) })

export const removeEvalItem = (id: string): Promise<{ removed: boolean }> =>
  request(`/evaluation/items/${id}`, { method: 'DELETE' })

export const retryEvalItem = (id: string): Promise<{ item: EvalItem }> =>
  request(`/evaluation/items/${id}/retry`, { method: 'POST' })

/** Stop one waiting or running question. */
export const stopEvalItem = (id: string): Promise<{ stopped: number }> =>
  request(`/evaluation/items/${id}/stop`, { method: 'POST' })

/** Stop all my waiting and running questions. */
export const stopAllEval = (): Promise<{ stopped: number }> =>
  request('/evaluation/stop', { method: 'POST' })

/** Remove all my questions; grades already given stay in the logs. */
export const clearEval = (): Promise<{ removed: number }> =>
  request('/evaluation/items', { method: 'DELETE' })

/** My grades of my evaluation answers, keyed by trace id. */
export const getEvalGrades = (): Promise<{ grades: Record<string, ReviewGrade> }> =>
  request('/evaluation/grades')

/**
 * Split pasted text into questions. A line holding only `---` separates
 * questions, so a question may run over several lines; without any such line,
 * each paragraph (text between blank lines) is one question.
 */
export function splitQuestions(text: string): string[] {
  const normalised = text.replace(/\r\n?/g, '\n')
  const parts = /^\s*---\s*$/m.test(normalised)
    ? normalised.split(/^\s*---\s*$/m)
    : normalised.split(/\n\s*\n/)
  return parts.map((p) => p.trim()).filter(Boolean)
}

/** An expert's evaluation, shared read-only (`eval/export_expert_set.py`). */
export type SharedArm = 'json' | 'js' | 'json_fallback' | 'text'

export interface SharedAnswer {
  id: string
  arm: SharedArm
  strategy: Strategy | null
  model: ModelProfile | null
  asked_at: string
  duration_ms: number | null
  /** A follow-up message that produced this answer ("Show as a simulation"). */
  follow_up: string | null
  trace_id: string | null
  answer_kind: string | null
  out_of_scope: boolean
  /** The fidelity judge's reading, when JSON built nothing. */
  declined: { verdict?: string; requested_physics?: string; reason?: string } | null
  has_simulation: boolean
  grade: {
    matches_request: boolean | null
    physics_correct: boolean | 'unclear' | null
    comment: string | null
    graded_at: string | null
  } | null
}

export interface SharedQuestion {
  n: number
  question: string
  answers: SharedAnswer[]
}

export interface SharedEvaluation {
  label: string | null
  from: string | null
  to: string | null
  questions: SharedQuestion[]
}

export interface SharedAnswerDetail extends SharedAnswer {
  n: number
  question: string
  spec: SimulationSpec | null
  html: string | null
  diagram: DiagramSpec | null
}

export const getSharedEvaluation = (): Promise<SharedEvaluation> => request('/evaluation/shared')

export const getSharedAnswer = (id: string): Promise<SharedAnswerDetail> =>
  request(`/evaluation/shared/${encodeURIComponent(id)}`)
