/**
 * `spec.controls` -> live inputs.
 *
 * Every control writes through its `bind` path into a spec clone; the parent
 * remounts `<Physics>` from the result. That is the same reset mechanism the
 * benchmarks use (`physicsKey` in `InclinedPlane.tsx`) — restarting the world
 * rather than mutating a running one, which Rapier does not support for
 * geometry changes.
 *
 * The backend has already proved every `bind` resolves to a field of the right
 * type, so nothing here needs to guess.
 */

import { useId, useRef, useState } from 'react'

import type { Control, SimulationSpec } from '@/types/spec'
import { decimalsFor, effectiveStep } from '@/sim/decimals'
import { resolvePath } from '@/sim/paths'
import { MATERIAL_NAMES } from '@/sim/materials'
import type { Speed } from '@/sim/SimulationRenderer'

const SPEEDS: { value: Speed; label: string }[] = [
  { value: 1, label: '1×' },
  { value: 0.5, label: '½×' },
  { value: 0.25, label: '¼×' },
]

function currentValue(spec: SimulationSpec, control: Control): number | string {
  try {
    const value = resolvePath(spec.scene, control.bind)
    if (typeof value === 'number' || typeof value === 'string') return value
  } catch {
    // Unresolvable binds are rejected by the backend; if one slips through,
    // the control renders inert rather than taking down the simulation.
  }
  return 0
}

export function inferRange(control: Control, value: number): { min: number; max: number; step: number } {
  const min = control.min ?? Math.min(0, value * 2)
  const max = control.max ?? Math.max(1, value * 2 || 1)
  const step = control.step ?? (max - min) / 100
  return { min, max, step }
}

export function ControlsPanel({
  spec,
  onChange,
  onRelaunch,
  onReset,
  showTrails,
  onToggleTrails,
  showVelocity = false,
  onToggleVelocity,
  showForce = false,
  onToggleForce,
  arrowsShown,
  movingCount = 0,
  onAllArrows,
  paused = false,
  onTogglePause,
  speed = 1,
  onSpeed,
  hasCurvedPath = false,
}: {
  spec: SimulationSpec
  onChange: (bind: string, value: number | string) => void
  /** Run the scene again from the start with the current values. */
  onRelaunch: () => void
  /** Restore the generated values and run the scene again. */
  onReset: () => void
  showTrails: boolean
  onToggleTrails: (next: boolean) => void
  /** Velocity and net-force arrows on the moving bodies. */
  showVelocity?: boolean
  onToggleVelocity?: (next: boolean) => void
  /** Net-force arrows on the moving bodies, drawn solid to tell them apart. */
  showForce?: boolean
  onToggleForce?: (next: boolean) => void
  /** How many moving bodies have their arrows drawn, of `movingCount`. */
  arrowsShown?: number
  movingCount?: number
  onAllArrows?: (on: boolean) => void
  /** Pause and slow motion (see `PhysicsClock`). */
  paused?: boolean
  onTogglePause?: () => void
  speed?: Speed
  onSpeed?: (speed: Speed) => void
  /** Whether anything in the scene travels on a curve. A control that can only
   *  show nothing is worse than no control: it invites the reader to wonder
   *  what they are missing. */
  hasCurvedPath?: boolean
}) {
  const trailsId = useId()
  const velocityId = useId()
  const forceId = useId()

  // The trail toggle is a view option rather than one of `spec.controls`, so
  // it survives a scene that declares no controls at all — an orbit is exactly
  // the kind of scene where the path is worth seeing whether or not there is
  // anything to adjust.
  //
  // Input and label are siblings, not nested: the switch is drawn entirely
  // from the label's two pseudo-elements, and the `:checked + label` selector
  // that moves it needs the input to precede its label. The real checkbox is
  // still there, laid transparently over the row — so the whole row is the hit
  // target, and keyboard focus, screen readers and form semantics are the
  // browser's own rather than something reimplemented with a div.
  //
  // The id comes from `useId` because a chat transcript can hold many
  // simulations at once, and a hard-coded id would point every switch on the
  // page at the first one's checkbox.
  const trailToggle = !hasCurvedPath ? null : (
    <div className="control control-toggle">
      <input
        id={trailsId}
        type="checkbox"
        checked={showTrails}
        onChange={(e) => onToggleTrails(e.target.checked)}
      />
      <label htmlFor={trailsId}>Show paths</label>
    </div>
  )
  // Offered whenever something moves: what a body does is what an arrow shows.
  const moves = spec.scene.bodies.some((b) => b.type === 'dynamic')
  const arrowToggle = (
    id: string,
    label: string,
    checked: boolean,
    onToggle: ((next: boolean) => void) | undefined,
  ) =>
    !onToggle || !moves ? null : (
      <div className="control control-toggle">
        <input id={id} type="checkbox" checked={checked} onChange={(e) => onToggle(e.target.checked)} />
        <label htmlFor={id}>{label}</label>
      </div>
    )
  // In a crowded scene the arrows start hidden, so the switches alone could
  // read "on" with nothing drawn; this line says whose arrows are shown.
  const partial =
    onAllArrows && moves && arrowsShown !== undefined && arrowsShown < movingCount ? (
      <p className="control-note">
        Arrows on {arrowsShown} of {movingCount} bodies ·{' '}
        <button type="button" className="link-button" onClick={() => onAllArrows(true)}>
          Show all
        </button>
      </p>
    ) : onAllArrows && moves && movingCount > 3 && arrowsShown === movingCount ? (
      <p className="control-note">
        Arrows on all {movingCount} bodies ·{' '}
        <button type="button" className="link-button" onClick={() => onAllArrows(false)}>
          Hide all
        </button>
      </p>
    ) : null
  const vectorToggle = (
    <>
      {arrowToggle(velocityId, 'Show velocity', showVelocity, onToggleVelocity)}
      {arrowToggle(forceId, 'Show forces', showForce, onToggleForce)}
      {partial}
    </>
  )

  // Relaunch replays the scene with the values as they are; Reset also puts
  // the generated values back. Both are kept even in a scene with nothing to
  // adjust, since replaying is what a viewer who missed the motion needs.
  const buttons = (
    <span className="controls-buttons">
      {onTogglePause && (
        <button type="button" onClick={onTogglePause} className="reset" aria-pressed={paused}>
          {paused ? 'Resume' : 'Pause'}
        </button>
      )}
      <button type="button" onClick={onRelaunch} className="reset">
        Relaunch
      </button>
      {spec.controls.length > 0 && (
        <button type="button" onClick={onReset} className="reset">
          Reset
        </button>
      )}
    </span>
  )

  // Slow motion for watching an impact or the top of a flight; the physics is
  // the same at every speed, only stepped more slowly (see `PhysicsClock`).
  const speedPicker = !onSpeed ? null : (
    <div className="control-speed" role="radiogroup" aria-label="Playback speed">
      <span>Speed</span>
      {SPEEDS.map((sp) => (
        <button
          key={sp.value}
          type="button"
          role="radio"
          aria-checked={speed === sp.value}
          className={speed === sp.value ? 'speed-option speed-option-on' : 'speed-option'}
          onClick={() => onSpeed(sp.value)}
        >
          {sp.label}
        </button>
      ))}
    </div>
  )

  if (spec.controls.length === 0) {
    return (
      <div className="controls">
        <div className="controls-head">
          <span>{trailToggle ? 'View' : 'Simulation'}</span>
          {buttons}
        </div>
        {speedPicker}
        {trailToggle}
        {vectorToggle}
      </div>
    )
  }

  return (
    <div className="controls">
      <div className="controls-head">
        <span>Controls</span>
        {buttons}
      </div>
      {speedPicker}

      {spec.controls.map((control) => {
        const value = currentValue(spec, control)

        if (control.options || typeof value === 'string') {
          const options = control.options ?? MATERIAL_NAMES
          return (
            <label key={control.bind} className="control">
              <span className="control-label">{control.label}</span>
              <select
                value={String(value)}
                onChange={(e) => onChange(control.bind, e.target.value)}
              >
                {options.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </label>
          )
        }

        const range = inferRange(control, value)
        return <SliderControl key={control.bind} control={control} value={value} {...range} onChange={onChange} />
      })}

      {trailToggle}
      {vectorToggle}
    </div>
  )
}

/**
 * One numeric control: a slider, and its value, which can be clicked and typed.
 *
 * The slider moves in a step that fits the value it holds (`effectiveStep`),
 * so a 38.7° launch reads 38.7 rather than its rounding. Typing is for a value
 * a slider cannot reach exactly; it is clamped to the slider's range, the one
 * the validator checked, so a typed number cannot take the scene outside what
 * was found plausible (no zero mass, no negative stiffness).
 */
export function SliderControl({
  control,
  value,
  min,
  max,
  step,
  onChange,
}: {
  control: Control
  value: number
  min: number
  max: number
  step: number
  onChange: (bind: string, value: number) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  // Enter commits and removes the field, and the removal can blur it: without
  // this the same number was written twice and the scene relaunched twice.
  const editing = useRef(false)
  const fine = effectiveStep(step, min, value)
  const shown = value.toFixed(decimalsFor(fine))
  const unit = control.unit ? ` ${control.unit}` : ''

  const begin = () => {
    editing.current = true
    setDraft(String(Number(value.toFixed(4))))
  }
  const cancel = () => {
    editing.current = false
    setDraft(null)
  }
  const commit = () => {
    if (draft === null || !editing.current) return
    editing.current = false
    const typed = Number(draft.replace(',', '.'))
    setDraft(null)
    if (draft.trim() === '' || !Number.isFinite(typed)) return
    const next = Math.min(max, Math.max(min, typed))
    if (next !== value) onChange(control.bind, next)
  }

  return (
    <div className="control">
      <span className="control-label">
        {control.label}
        {draft === null ? (
          <button
            type="button"
            className="control-value"
            onClick={begin}
            aria-label={`Edit ${control.label}`}
            title="Click to type a value"
          >
            {shown}
            {unit}
          </button>
        ) : (
          <span className="control-value">
            <input
              className="control-value-input"
              type="number"
              inputMode="decimal"
              min={min}
              max={max}
              step="any"
              value={draft}
              autoFocus
              onFocus={(e) => e.target.select()}
              onChange={(e) => setDraft(e.target.value)}
              onBlur={commit}
              onKeyDown={(e) => {
                if (e.key === 'Enter') commit()
                if (e.key === 'Escape') cancel()
              }}
              aria-label={`${control.label}, between ${min} and ${max}`}
            />
            {unit}
          </span>
        )}
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={fine}
        value={value}
        onChange={(e) => onChange(control.bind, Number(e.target.value))}
        aria-label={control.label}
      />
    </div>
  )
}
