/**
 * A 2D diagram rendered inline in the conversation: the `visualization`
 * intent's answer, built like `SimulationMessage`, with the explanation, the
 * drawing and its sliders, the grading questions and the raw spec.
 */

import { useState } from 'react'

import type { DiagramSpec } from '@/types/diagram'
import { DiagramRenderer } from '@/diagram/DiagramRenderer'
import { Markdown } from '@/chat/Markdown'
import { SimulationFeedback } from '@/chat/SimulationFeedback'
import type { FeedbackOptions } from '@/chat/SimulationMessage'

export function DiagramMessage({
  diagram,
  attempts = 0,
  traceId,
  feedback,
}: {
  diagram: DiagramSpec
  attempts?: number
  traceId?: string | null
  feedback?: FeedbackOptions
}) {
  const [expanded, setExpanded] = useState(false)
  const [showSpec, setShowSpec] = useState(false)

  return (
    <div className={`sim-card diagram${expanded ? ' expanded' : ''}`}>
      <header className="sim-card-head">
        <h3>{diagram.title}</h3>
        <div className="sim-card-actions">
          <span className="badge" title="A 2D diagram drawn from a structured description">
            diagram
          </span>
          {attempts > 1 && (
            <span className="badge" title="Validation failures that were repaired before drawing">
              {attempts - 1} repair{attempts - 1 === 1 ? '' : 's'}
            </span>
          )}
          <button type="button" onClick={() => setExpanded((v) => !v)}>
            {expanded ? 'Collapse' : 'Expand'}
          </button>
        </div>
      </header>

      {diagram.explanation && (
        <div className="sim-card-explanation">
          <Markdown>{diagram.explanation}</Markdown>
        </div>
      )}

      <DiagramRenderer spec={diagram} height={expanded ? '70vh' : 460} />

      <SimulationFeedback traceId={traceId} {...feedback} />

      <details
        className="sim-card-spec"
        open={showSpec}
        onToggle={(e) => setShowSpec((e.target as HTMLDetailsElement).open)}
      >
        <summary>Show specification</summary>
        <pre>{JSON.stringify(diagram, null, 2)}</pre>
      </details>
    </div>
  )
}
