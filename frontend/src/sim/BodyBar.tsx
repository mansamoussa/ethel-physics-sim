/**
 * The scene's bodies, listed along the top of the canvas.
 *
 * Clicking a body pins its details, but a moving one is hard to hit: a planet
 * crosses the screen while the pointer chases it. The bar names every body
 * with its colour, moving ones first, and a chip does what clicking the body
 * does. The selected chip also offers Focus, which moves the camera to the
 * body and follows it (`CameraFollow`), and, for a moving body, Arrows, which
 * shows or hides its velocity and force arrows: in a crowded scene they start
 * hidden, and this is how one particle's are picked out.
 */

import { isMoving, type Scene } from '@/types/spec'

export function BodyBar({
  scene,
  selectedId,
  followId,
  onSelect,
  onFollow,
  arrowBodies,
  onToggleArrows,
}: {
  scene: Scene
  selectedId: string | null
  followId: string | null
  onSelect: (id: string) => void
  onFollow: (id: string | null) => void
  /** Moving bodies whose velocity and force arrows are drawn. */
  arrowBodies?: Set<string>
  onToggleArrows?: (id: string) => void
}) {
  const bodies = [
    ...scene.bodies.filter(isMoving),
    ...scene.bodies.filter((b) => !isMoving(b)),
  ]
  if (bodies.length === 0) return null

  return (
    <div className="sim-bodybar" role="toolbar" aria-label="Bodies in the scene">
      {bodies.map((body) => {
        const selected = body.id === selectedId
        const following = body.id === followId
        return (
          <span key={body.id} className={selected ? 'sim-chip sim-chip-selected' : 'sim-chip'}>
            <button
              type="button"
              className="sim-chip-name"
              onClick={() => onSelect(body.id)}
              aria-pressed={selected}
              title={selected ? `Close ${body.id} details` : `Show ${body.id} details`}
            >
              <span className="sim-chip-swatch" style={{ background: body.color }} />
              {body.id}
            </button>
            {selected && isMoving(body) && onToggleArrows && (
              <button
                type="button"
                className="sim-chip-arrows"
                onClick={() => onToggleArrows(body.id)}
                aria-pressed={arrowBodies?.has(body.id) ?? false}
                title={arrowBodies?.has(body.id) ? `Hide ${body.id}'s arrows` : `Show ${body.id}'s arrows`}
              >
                Arrows
              </button>
            )}
            {selected && (
              <button
                type="button"
                className="sim-chip-focus"
                onClick={() => onFollow(following ? null : body.id)}
                aria-pressed={following}
              >
                {following ? 'Stop' : 'Focus'}
              </button>
            )}
          </span>
        )
      })}
    </div>
  )
}
