/**
 * A simulation rendered inline in the conversation.
 *
 * The card carries the explanation, the live scene, and a collapsed view of
 * the raw spec. That last part is not decoration: when a generated simulation
 * looks wrong, the spec is the first thing worth reading, and having it one
 * click away in the chat is the difference between a five-second diagnosis and
 * a trip through the trace files.
 */

import { useState } from 'react'
import type { SimulationSpec } from '@/types/spec'
import { SimulationRenderer } from '@/sim/SimulationRenderer'
import { JsSandbox } from '@/sim/JsSandbox'
import { Markdown } from '@/chat/Markdown'
import { SimulationFeedback } from '@/chat/SimulationFeedback'
import type { ReviewGrade } from '@/api/client'

/** Passed through to the grading questions; used by the benchmark review page. */
export interface FeedbackOptions {
  initial?: ReviewGrade | null
  readOnly?: boolean
  onSaved?: (grade: ReviewGrade) => void
}

export function SimulationMessage({
  spec,
  attempts = 0,
  traceId,
  feedback,
}: {
  spec: SimulationSpec
  attempts?: number
  /** Joins any feedback to the generation that produced this scene. */
  traceId?: string | null
  feedback?: FeedbackOptions
}) {
  const [expanded, setExpanded] = useState(false)
  const [showSpec, setShowSpec] = useState(false)

  return (
    <div className={`sim-card${expanded ? ' expanded' : ''}`}>
      <header className="sim-card-head">
        <h3>{spec.title}</h3>
        <div className="sim-card-actions">
          {attempts > 1 && (
            <span className="badge" title="Validation failures that were repaired before rendering">
              {attempts - 1} repair{attempts - 1 === 1 ? '' : 's'}
            </span>
          )}
          <button type="button" onClick={() => setExpanded((v) => !v)}>
            {expanded ? 'Collapse' : 'Expand'}
          </button>
        </div>
      </header>

      {spec.explanation && (
        <div className="sim-card-explanation">
          <Markdown>{spec.explanation}</Markdown>
        </div>
      )}

      <SimulationRenderer spec={spec} height={expanded ? '70vh' : 420} />

      {/* Directly beneath the scene, so the two read as one thing: the
          questions are about *this* simulation, not about the session. */}
      <SimulationFeedback traceId={traceId} {...feedback} />

      <details
        className="sim-card-spec"
        open={showSpec}
        onToggle={(e) => setShowSpec((e.target as HTMLDetailsElement).open)}
      >
        <summary>Show specification</summary>
        <pre>{JSON.stringify(spec, null, 2)}</pre>
      </details>
    </div>
  )
}

/**
 * The same card for the direct-JavaScript baseline (RQ2 only).
 *
 * Deliberately a separate component rather than a branch inside
 * `SimulationMessage`: the two paths share almost nothing. There is no spec to
 * show, no repair count to report — that path has no repair loop by design —
 * and the payload is model-written code that must go into `JsSandbox`'s
 * isolated frame rather than anywhere near this document.
 *
 * `html` is never interpolated into markup here. It is handed to the sandbox,
 * which sets it as the `srcDoc` of an iframe carrying `sandbox="allow-scripts"`
 * without `allow-same-origin`.
 */
export function JsSimulationMessage({
  html,
  note,
  traceId,
  feedback,
}: {
  html: string
  note?: string
  /** Joins any feedback to the generation that produced this document. */
  traceId?: string | null
  feedback?: FeedbackOptions
}) {
  const [expanded, setExpanded] = useState(false)
  const [showSource, setShowSource] = useState(false)

  return (
    <div className={`sim-card js${expanded ? ' expanded' : ''}`}>
      <header className="sim-card-head">
        <h3>Generated simulation</h3>
        <div className="sim-card-actions">
          <span className="badge" title="JavaScript written directly by the model">
            llm code
          </span>
          <button type="button" onClick={() => setExpanded((v) => !v)}>
            {expanded ? 'Collapse' : 'Expand'}
          </button>
        </div>
      </header>

      {note && <div className="sim-card-explanation">{note}</div>}

      <JsSandbox html={html} height={expanded ? '70vh' : 420} />

      <details
        className="sim-card-spec"
        open={showSource}
        onToggle={(e) => setShowSource((e.target as HTMLDetailsElement).open)}
      >
        <summary>Show generated source</summary>
        <pre>{html}</pre>
      </details>

      <SimulationFeedback traceId={traceId} {...feedback} />
    </div>
  )
}
