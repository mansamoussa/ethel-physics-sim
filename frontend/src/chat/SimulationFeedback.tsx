/**
 * Two questions, asked directly under the simulation they are about, for the
 * expert evaluation (RQ4). Shown under both kinds of card: a structured
 * simulation and a JavaScript document.
 *
 * Placement is the design. Asked beneath one scene the rater is still looking
 * at, the answer is about that scene and joins, by `trace_id`, to the
 * generation that produced it: its prompt, repairs, validator issues and
 * fidelity verdict. That is what makes it usable as data.
 *
 * Yes or no, not a scale. Geisler and Kortemeyer found relevance judged
 * reliably as yes/no and poorly as a degree ($F_1 = 0.47$ for graded
 * relevance). The physics question also offers "Unclear", for a scene that did
 * not show enough to judge: a forced yes or no there would be a guess.
 *
 * The two questions are separate because each checks something different:
 * whether the scene corresponds to the request (the fidelity judge's
 * question), and whether its physics is correct (the validators' and the
 * evaluation's question, and the only verdict at all for JavaScript).
 */

import { useCallback, useId, useRef, useState } from 'react'

import { sendFeedback, type PhysicsAnswer, type ReviewGrade } from '@/api/client'

type Answer = boolean | null

const YES_NO: { v: boolean; text: string }[] = [
  { v: true, text: 'Yes' },
  { v: false, text: 'No' },
]
const YES_NO_UNCLEAR: { v: boolean | 'unclear'; text: string }[] = [
  ...YES_NO,
  { v: 'unclear', text: 'Unclear' },
]

export function SimulationFeedback({
  traceId,
  initial,
  readOnly = false,
  onSaved,
}: {
  traceId?: string | null
  /** A grade already stored, shown pre-filled (the benchmark review page). */
  initial?: ReviewGrade | null
  /** Show the grade without letting it be changed: professors viewing the
   *  author's review see the answers, not the buttons' effect. */
  readOnly?: boolean
  /** Called after each successful save with the grade as stored. */
  onSaved?: (grade: ReviewGrade) => void
}) {
  const [matchesRequest, setMatchesRequest] = useState<Answer>(initial?.matches_request ?? null)
  const [physicsCorrect, setPhysicsCorrect] = useState<PhysicsAnswer>(initial?.physics_correct ?? null)
  const [comment, setComment] = useState(initial?.comment ?? '')
  // The comment as last stored on the server; the save button is active only
  // while the text differs from it.
  const [savedComment, setSavedComment] = useState(initial?.comment ?? '')
  const [showComment, setShowComment] = useState(Boolean(initial?.comment))
  const [state, setState] = useState<'idle' | 'saving' | 'saved' | 'failed'>('idle')
  const commentId = useId()
  const saveButton = useRef<HTMLButtonElement>(null)

  // Each answer is sent as it is given rather than behind a submit button. A
  // rater who answers one question and moves on has still told us something,
  // and a form that must be completed to count is a form most people abandon.
  const send = useCallback(
    async (next: { matchesRequest?: Answer; physicsCorrect?: PhysicsAnswer; comment?: string }) => {
      if (!traceId || readOnly) return
      setState('saving')
      // Every save carries the comment as it stands, so answering a question
      // also stores a comment typed before it.
      const sentComment = next.comment !== undefined ? next.comment : comment
      const grade: ReviewGrade = {
        matches_request:
          next.matchesRequest !== undefined ? next.matchesRequest : matchesRequest,
        physics_correct:
          next.physicsCorrect !== undefined ? next.physicsCorrect : physicsCorrect,
        comment: sentComment.trim() || null,
      }
      try {
        await sendFeedback({ trace_id: traceId, ...grade })
        setSavedComment(sentComment)
        setState('saved')
        onSaved?.(grade)
      } catch {
        // Losing a data point is not worth showing an error over a working
        // simulation; the state is recorded so the rater is not told it
        // saved when it did not.
        setState('failed')
      }
    },
    [traceId, readOnly, onSaved, matchesRequest, physicsCorrect, comment],
  )

  // Without a trace id there is nothing to attach an answer to — the reference
  // gallery and the embed view both render specifications that were never
  // generated in this session.
  if (!traceId) return null

  const commentDirty = comment !== savedComment

  const choice = <T extends boolean | 'unclear'>(
    label: string,
    value: T | null,
    options: { v: T; text: string }[],
    onPick: (v: T) => void,
    name: string,
  ) => (
    <div className="feedback-row">
      <span className="feedback-question">{label}</span>
      <span className="feedback-choices" role="group" aria-label={label}>
        {options.map((option) => (
          <button
            key={option.text}
            type="button"
            className={value === option.v ? 'feedback-pick chosen' : 'feedback-pick'}
            aria-pressed={value === option.v}
            onClick={() => onPick(option.v)}
            disabled={readOnly}
            name={name}
          >
            {option.text}
          </button>
        ))}
      </span>
    </div>
  )

  return (
    <div className="feedback">
      <div className="feedback-head">
        <span>{readOnly ? "Author's grade" : 'About this simulation'}</span>
        {state === 'saved' && <span className="feedback-state">saved</span>}
        {state === 'failed' && (
          <span className="feedback-state failed">not saved</span>
        )}
      </div>

      {choice(
        'Does the simulation correspond to your request?',
        matchesRequest,
        YES_NO,
        (v) => {
          setMatchesRequest(v)
          void send({ matchesRequest: v })
        },
        'matches_request',
      )}
      {choice(
        'Is the physics correct?',
        physicsCorrect,
        YES_NO_UNCLEAR,
        (v) => {
          setPhysicsCorrect(v)
          void send({ physicsCorrect: v })
        },
        'physics_correct',
      )}

      {readOnly ? (
        comment && <p className="feedback-readonly-comment">{comment}</p>
      ) : showComment ? (
        <div className="feedback-comment">
          <label htmlFor={commentId}>Additional comment</label>
          <textarea
            id={commentId}
            rows={2}
            value={comment}
            maxLength={2000}
            onChange={(e) => setComment(e.target.value)}
            onBlur={(e) => {
              // Also saved when the rater leaves the box, so a comment is not
              // lost to a forgotten click. A move to the save button is left
              // to the button, so the comment is not sent twice.
              if (commentDirty && e.relatedTarget !== saveButton.current) void send({ comment })
            }}
            placeholder="Optional — what is wrong, missing or worth noting"
          />
          <button
            ref={saveButton}
            type="button"
            className="feedback-save"
            disabled={!commentDirty || state === 'saving'}
            onClick={() => void send({ comment })}
          >
            {commentDirty ? 'Save comment' : 'Comment saved'}
          </button>
        </div>
      ) : (
        <button
          type="button"
          className="feedback-more"
          onClick={() => setShowComment(true)}
        >
          Add a comment
        </button>
      )}
    </div>
  )
}
