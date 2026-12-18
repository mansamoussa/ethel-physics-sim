/**
 * The pan that keeps moving bodies in a top or side view (`PlanKeepInView`).
 *
 * Pure and free of imports, so the numerical suite runs it under node.
 */

/** Share of the visible half-span the moving bodies are kept within. */
const KEEP_WITHIN = 0.4
/**
 * The shift, in the view's two axes, that brings `box` back inside the inner
 * `margin` share of a view centred on `center` with half-spans `half`. Zero
 * while it is inside; a box too large to fit is centred.
 */
export function keepInView(
  center: [number, number],
  half: [number, number],
  box: { min: [number, number]; max: [number, number] },
  margin = KEEP_WITHIN,
): [number, number] {
  const shift: [number, number] = [0, 0]
  for (const i of [0, 1] as const) {
    const inner = half[i] * margin
    const [lo, hi] = [box.min[i], box.max[i]]
    if (hi - lo > 2 * inner) shift[i] = (lo + hi) / 2 - center[i]
    else if (hi > center[i] + inner) shift[i] = hi - (center[i] + inner)
    else if (lo < center[i] - inner) shift[i] = lo - (center[i] - inner)
  }
  return shift
}
