/**
 * How many decimals a control's value is shown with. Kept apart from
 * `ControlsPanel.tsx` so the numerical suite can run it under node.
 */

/**
 * The decimals a slider's value needs to show its own step: the decimals the
 * step itself has. 0.0001 → 4, so a perturbation of 0.001 m/s reads 0.0010
 * rather than 0.00; 0.025 → 3; a step of 1 or 100 shows none, so 10000 reads
 * 10000. Capped at 4, beyond which nobody reads.
 */
export function decimalsFor(step: number): number {
  if (!(step > 0)) return 2
  for (let d = 0; d < 4; d++) {
    const scaled = step * 10 ** d
    if (Math.abs(scaled - Math.round(scaled)) < 1e-6 * Math.max(1, scaled)) return d
  }
  return 4
}

/**
 * The step a slider moves in, given the value it holds. A value off the
 * slider's own grid gets a step ten times finer: a launch of 38.7° on a 1°
 * slider read "39 °" beside a Theory line saying 38.7°, and dragging it could
 * never return to 38.7. A value on the grid keeps the step it was given, so
 * 38 stays on a 1° slider, and a value dragged back on to the coarse grid
 * returns to it.
 */
export function effectiveStep(step: number, min: number, value: number): number {
  if (!(step > 0) || !Number.isFinite(value)) return step
  const k = (value - min) / step
  return Math.abs(k - Math.round(k)) < 1e-6 * Math.max(1, Math.abs(k)) ? step : step / 10
}
