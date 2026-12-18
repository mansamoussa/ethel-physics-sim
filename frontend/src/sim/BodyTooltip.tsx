/**
 * Hover a body, see what it is.
 *
 * A generated scene names its bodies — `oak_block`, `orbital_arm`, `moon` —
 * and until now those names existed only in the JSON. On screen a scene is a
 * set of coloured shapes, and the readout panel refers to bodies by labels the
 * model wrote separately. Hovering closes that gap: it is the only place the
 * thing on screen is joined to the thing in the spec.
 *
 * What it shows is chosen by what the scene is *about*. Mass is always
 * relevant; density only matters where there is a fluid, and it is the whole
 * argument there; friction coefficients matter on a ramp and are noise in
 * orbit. So the rows are assembled per scene rather than fixed.
 *
 * **Nothing live goes through React state.** The hovered body's id does — it
 * changes on enter and leave, a few times a second at worst. Its speed and
 * distance do not: those are written straight into the DOM each frame. Both
 * the pointer position and the live values would otherwise re-render the
 * scene at frame rate, and a re-render re-applies every body's
 * `linearVelocity` prop, which presents as gravity switching off mid-flight.
 * See `readoutStore.ts`; this is the same trap, reached two more ways.
 */

import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'

import type { Scene, SimulationSpec } from '@/types/spec'
import { fieldFor, fluidReached } from '@/types/spec'
import { halfExtents, shapeVolume, submergedVolume } from '@/sim/geometry'
import type { BodyRegistry } from '@/sim/SceneGraph'

/** A row whose value never changes while the scene runs. */
type StaticRow = { label: string; value: string }
/** A row the sampler rewrites each frame, keyed by `data-live`. */
type LiveRow = { key: string; label: string; unit: string }

export type BodyFacts = {
  id: string
  color: string
  subtitle: string
  rows: StaticRow[]
  live: LiveRow[]
}

const num = (v: number, dp = 2) =>
  Math.abs(v) >= 1000 ? v.toPrecision(4) : v.toFixed(dp)

/**
 * What is worth saying about one body, given the scene it is in.
 *
 * Pure and spec-only: no physics world is consulted, so this can be computed
 * once when the hover changes rather than every frame.
 */
export function describeBody(scene: Scene, bodyId: string): BodyFacts | null {
  const body = scene.bodies.find((b) => b.id === bodyId)
  if (!body) return null

  const rows: StaticRow[] = []
  const live: LiveRow[] = []

  const [hx, hy, hz] = halfExtents(body.shape)
  const size =
    body.shape.kind === 'sphere'
      ? `r = ${num(Math.abs(body.shape.radius ?? hx))} m`
      : body.shape.kind === 'cylinder'
        ? `r = ${num(hx)} m, h = ${num(hy * 2)} m`
        : `${num(hx * 2)} × ${num(hy * 2)} × ${num(hz * 2)} m`

  const field = fieldFor(scene, body.id)
  const fluid = fluidReached(scene, body.id)
  const isAttractor = (scene.force_fields ?? []).some((f) => f.source === body.id)

  const subtitle = isAttractor
    ? 'centre of attraction'
    : body.type === 'fixed'
      ? 'fixed'
      : body.type === 'kinematic'
        ? 'kinematic'
        : 'dynamic'

  rows.push({ label: 'shape', value: `${body.shape.kind}, ${size}` })

  if (body.mass_kg != null && body.type === 'dynamic') {
    rows.push({ label: 'mass', value: `${num(body.mass_kg)} kg` })
    // Density is the whole argument in a fluid scene — it is what decides
    // whether this body floats — and meaningless clutter anywhere else.
    if ((scene.fluid_regions?.length ?? 0) > 0) {
      const volume = shapeVolume(body.shape)
      if (volume > 0) {
        rows.push({ label: 'density', value: `${num(body.mass_kg / volume, 0)} kg/m³` })
      }
    }
  }

  if (isAttractor) {
    const own = (scene.force_fields ?? []).find((f) => f.source === body.id)
    if (own) rows.push({ label: 'μ = GM', value: `${num(own.mu, 1)} m³/s²` })
  }

  // Friction is what a ramp or a collision is about, and noise in orbit.
  if (!field && body.material && (body.material.mu_s > 0 || body.material.mu_k > 0)) {
    rows.push({
      label: 'friction',
      value: `μs ${num(body.material.mu_s)} / μk ${num(body.material.mu_k)}`,
    })
    if (body.material.restitution > 0) {
      rows.push({ label: 'restitution', value: num(body.material.restitution) })
    }
  }

  if (body.type === 'dynamic') {
    if (field) {
      // Relative to what it orbits, not to the world origin — the same reason
      // the readouts and the closed form measure it that way.
      rows.push({ label: 'orbits', value: field.source })
      live.push({ key: 'radius', label: `distance to ${field.source}`, unit: 'm' })
      live.push({ key: 'orbital_speed', label: 'orbital speed', unit: 'm/s' })
    } else {
      live.push({ key: 'speed', label: 'speed', unit: 'm/s' })
    }
    if (fluid) {
      rows.push({ label: 'fluid', value: `${fluid.id}, ${num(fluid.density, 0)} kg/m³` })
      live.push({ key: 'submerged', label: 'submerged', unit: '%' })
    }
  }

  return { id: body.id, color: body.color || '#0077ff', subtitle, rows, live }
}

/**
 * Writes the live rows each frame, straight into the DOM.
 *
 * Lives inside `<Canvas>` because `useFrame` requires it, and renders nothing.
 * The nodes it writes into are looked up once per hover rather than per frame.
 */
export function TooltipSampler({
  spec,
  registry,
  hoveredId,
  container,
}: {
  spec: SimulationSpec
  registry: BodyRegistry
  hoveredId: string | null
  container: React.RefObject<HTMLDivElement | null>
}) {
  const nodes = useRef<Map<string, HTMLElement>>(new Map())

  useEffect(() => {
    const map = new Map<string, HTMLElement>()
    const root = container.current
    if (root && hoveredId) {
      for (const el of Array.from(root.querySelectorAll<HTMLElement>('[data-live]'))) {
        const key = el.dataset.live
        if (key) map.set(key, el)
      }
    }
    nodes.current = map
  }, [hoveredId, container])

  useFrame(() => {
    if (!hoveredId || nodes.current.size === 0) return
    const rb = registry.get(hoveredId)?.current
    if (!rb) return

    const scene = spec.scene
    const p = rb.translation()
    const v = rb.linvel()

    const speedNode = nodes.current.get('speed')
    if (speedNode) speedNode.textContent = num(Math.hypot(v.x, v.y, v.z))

    const field = fieldFor(scene, hoveredId)
    if (field) {
      const source = registry.get(field.source)?.current
      const c = source?.translation() ?? { x: 0, y: 0, z: 0 }
      const cv = source?.linvel() ?? { x: 0, y: 0, z: 0 }
      const radiusNode = nodes.current.get('radius')
      if (radiusNode) {
        radiusNode.textContent = num(Math.hypot(p.x - c.x, p.y - c.y, p.z - c.z))
      }
      const orbitalNode = nodes.current.get('orbital_speed')
      if (orbitalNode) {
        orbitalNode.textContent = num(Math.hypot(v.x - cv.x, v.y - cv.y, v.z - cv.z))
      }
    }

    const submergedNode = nodes.current.get('submerged')
    if (submergedNode) {
      const region = fluidReached(scene, hoveredId)
      const body = scene.bodies.find((b) => b.id === hoveredId)
      if (region && body) {
        const surfaceY = region.center.y + region.half_extents.y
        const total = shapeVolume(body.shape)
        const wet = submergedVolume(body.shape, surfaceY - p.y).volume
        submergedNode.textContent = total > 0 ? num((100 * wet) / total, 0) : '0'
      }
    }
  })

  return null
}

/**
 * The tooltip itself: a plain DOM overlay, not a `<Html>` inside the canvas.
 *
 * Positioned by the parent writing `style.left/top` on this element, so
 * following the pointer costs no React render at all.
 */
export function BodyTooltip({
  scene,
  hoveredId,
  pinned = false,
  onUnpin,
  innerRef,
}: {
  scene: Scene
  hoveredId: string | null
  /** Pinned by a click: the panel stays put and becomes interactive. */
  pinned?: boolean
  onUnpin?: () => void
  innerRef: React.RefObject<HTMLDivElement | null>
}) {
  const facts = useMemo(
    () => (hoveredId ? describeBody(scene, hoveredId) : null),
    [scene, hoveredId],
  )

  return (
    <div
      className={pinned ? 'sim-tooltip sim-tooltip-pinned' : 'sim-tooltip'}
      ref={innerRef}
      hidden={!facts}
    >
      {facts && (
        <>
          <div className="sim-tooltip-head">
            <span className="sim-tooltip-swatch" style={{ background: facts.color }} />
            <span className="sim-tooltip-name">{facts.id}</span>
            {pinned ? (
              <button
                type="button"
                className="sim-tooltip-close"
                onClick={onUnpin}
                aria-label={`Close ${facts.id} details`}
              >
                ×
              </button>
            ) : (
              <span className="sim-tooltip-kind">{facts.subtitle}</span>
            )}
          </div>
          <dl className="sim-tooltip-rows">
            {facts.rows.map((row) => (
              <div key={row.label}>
                <dt>{row.label}</dt>
                <dd>{row.value}</dd>
              </div>
            ))}
            {facts.live.map((row) => (
              <div key={row.key} className="sim-tooltip-live">
                <dt>{row.label}</dt>
                <dd>
                  <span data-live={row.key}>—</span>
                  {row.unit ? ` ${row.unit}` : ''}
                </dd>
              </div>
            ))}
          </dl>
          {pinned && <div className="sim-tooltip-foot">{facts.subtitle}</div>}
        </>
      )}
    </div>
  )
}
