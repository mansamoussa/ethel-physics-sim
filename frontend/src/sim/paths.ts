/**
 * Dotted-path resolution — the TypeScript half of the contract.
 *
 * Mirrors `_walk` in `backend/simchat/schema/spec.py`. The grammar is part of
 * the spec contract: the backend validates that every `Control.bind` resolves,
 * and this is what actually resolves it at render time. If the two disagree,
 * the backend green-lights bindings the renderer cannot honour.
 *
 * Inside `bodies`, `joints`, `force_fields`, `fluid_regions` and `attachments`
 * the next segment is an `id` (for attachments an index is still accepted), so a path survives
 * the model reordering those arrays.
 * Mirrors `_ID_LISTS` in the backend; the two must list the same collections
 * or the backend green-lights a binding the renderer cannot resolve.
 */

import type { Scene, SimulationSpec } from '@/types/spec'

const ID_LISTS = new Set(['bodies', 'joints', 'force_fields', 'fluid_regions', 'attachments'])

type Container = Record<string, unknown> | unknown[]

export class PathError extends Error {}

function walk(
  root: Record<string, unknown>,
  path: string,
  idLists: Set<string> = ID_LISTS,
): [Container, string | number] {
  const parts = path.split('.').filter(Boolean)
  if (parts.length === 0) throw new PathError('empty path')

  let node: unknown = root
  let container: Container | null = null
  let key: string | number = ''

  for (let i = 0; i < parts.length; i++) {
    const segment = parts[i]

    if (Array.isArray(node)) {
      const index = Number(segment)
      if (!Number.isInteger(index) || index < 0 || index >= node.length) {
        throw new PathError(`${path}: bad list index ${segment}`)
      }
      container = node
      key = index
      node = node[index]
      continue
    }

    if (node === null || typeof node !== 'object') {
      throw new PathError(`${path}: cannot descend into ${typeof node} at "${segment}"`)
    }

    const record = node as Record<string, unknown>
    if (!(segment in record)) {
      throw new PathError(`${path}: no field "${segment}"`)
    }

    container = record
    key = segment
    let child = record[segment]

    if (idLists.has(segment) && Array.isArray(child) && i + 1 < parts.length) {
      const ident = parts[i + 1]
      let index = child.findIndex(
        (item) => item !== null && typeof item === 'object' && (item as { id?: string }).id === ident,
      )
      if (index === -1 && segment === 'attachments' && /^\d+$/.test(ident) && Number(ident) < child.length) index = Number(ident)
      if (index === -1) {
        throw new PathError(`${path}: no ${segment.slice(0, -1)} with id "${ident}"`)
      }
      container = child
      key = index
      child = child[index]
      i++
    }

    node = child
  }

  if (container === null) throw new PathError(`${path}: unresolvable`)
  return [container, key]
}

/** `....shape.size.x` is a box's full width: twice `shape.half_extents.x`. */
const SIZE_ALIAS = /^(.+\.shape)\.size\.([xyz])$/

/**
 * The `half_extents` path a full-size path stands for, or null.
 *
 * A box is stored by its half-extents, so a slider bound to one showed a
 * building 6 m tall as "half-height 3.0 m". A control may bind to
 * `shape.size.y` instead: it reads twice the half-extent and writes half of
 * what it is given, so the slider shows the size a person would measure.
 * Mirrors `size_alias` in `backend/simchat/schema/spec.py`.
 */
export function sizeAlias(path: string): string | null {
  const match = path.match(SIZE_ALIAS)
  return match ? `${match[1]}.half_extents.${match[2]}` : null
}

/** `....linear_velocity.speed` / `.angle_deg`: a launch as a person states it,
 *  and `....applied_force.magnitude` / `.angle_deg`: a pull at an angle. */
const VELOCITY_ALIAS = /^(.+\.(?:linear_velocity|applied_force))\.(speed|magnitude|angle_deg)$/

/**
 * `[velocity path, 'speed' | 'angle_deg']` for a launch path, or null.
 *
 * A launch is stored as velocity components, so a request about how the
 * launch angle changes the range got sliders for vx and vy, and no angle. A
 * control may bind to `linear_velocity.speed` or `linear_velocity.angle_deg`
 * (degrees above the horizontal, in the x-y plane): reading gives the speed or
 * angle of the stored components, and writing one keeps the other and
 * recomputes them. Mirrors `velocity_alias` in `backend/simchat/schema/spec.py`.
 */
export function velocityAlias(path: string): [string, 'speed' | 'angle_deg'] | null {
  const match = path.match(VELOCITY_ALIAS)
  if (!match) return null
  // `magnitude` is an applied force's size, read and written as a speed is.
  return [match[1], match[2] === 'angle_deg' ? 'angle_deg' : 'speed']
}

function launchOf(velocity: unknown, path: string): [number, number] {
  const v = velocity as { x?: unknown; y?: unknown } | null
  if (!v || typeof v.x !== 'number' || typeof v.y !== 'number') {
    throw new PathError(`${path}: the vector has no numeric x and y`)
  }
  return [v.x, v.y]
}

/** A leg of a route by compass direction (`legs.1.north` = -z). Mirrors
 *  `direction_alias` in `simchat/schema/spec.py`. */
const DIRECTION_FIELD = {
  east: ['x', 1], west: ['x', -1],
  north: ['z', -1], south: ['z', 1],
  up: ['y', 1], down: ['y', -1],
} as const

export function directionAlias(path: string): [string, number] | null {
  const m = /^(.+\.legs\.\d+)\.(east|west|north|south|up|down)$/.exec(path)
  if (!m) return null
  const [field, sign] = DIRECTION_FIELD[m[2] as keyof typeof DIRECTION_FIELD]
  return [`${m[1]}.${field}`, sign]
}

/** Write `value` through `path` into a scene being built. */
function writeThrough(scene: Scene, path: string, value: unknown): void {
  const direction = directionAlias(path)
  if (direction !== null) {
    const [container, key] = walk(scene as unknown as Record<string, unknown>, direction[0])
    ;(container as Record<string | number, unknown>)[key] = direction[1] * Number(value)
    return
  }
  const launch = velocityAlias(path)
  if (launch !== null) {
    const [container, key] = walk(scene as unknown as Record<string, unknown>, launch[0])
    const velocity = (container as Record<string | number, unknown>)[key] as Record<string, number>
    const [vx, vy] = launchOf(velocity, path)
    let speed = Math.hypot(vx, vy)
    let angle = Math.atan2(vy, vx)
    if (launch[1] === 'speed') speed = Number(value)
    else angle = (Number(value) * Math.PI) / 180
    velocity.x = speed * Math.cos(angle)
    velocity.y = speed * Math.sin(angle)
    return
  }
  const stored = sizeAlias(path)
  const [container, key] = walk(scene as unknown as Record<string, unknown>, stored ?? path)
  ;(container as Record<string | number, unknown>)[key] =
    stored !== null && typeof value === 'number' ? value / 2 : value
}

export function resolvePath(scene: Scene, path: string): unknown {
  const direction = directionAlias(path)
  if (direction !== null) {
    const [container, key] = walk(scene as unknown as Record<string, unknown>, direction[0])
    const value = (container as Record<string | number, unknown>)[key]
    if (typeof value !== 'number') throw new PathError(`${path}: ${direction[0]} is not a number`)
    return direction[1] * value
  }
  const launch = velocityAlias(path)
  if (launch !== null) {
    const [container, key] = walk(scene as unknown as Record<string, unknown>, launch[0])
    const [vx, vy] = launchOf((container as Record<string | number, unknown>)[key], path)
    return launch[1] === 'speed' ? Math.hypot(vx, vy) : (Math.atan2(vy, vx) * 180) / Math.PI
  }
  const stored = sizeAlias(path)
  const [container, key] = walk(scene as unknown as Record<string, unknown>, stored ?? path)
  const value = (container as Record<string | number, unknown>)[key]
  if (stored === null) return value
  if (typeof value !== 'number') throw new PathError(`${path}: ${stored} is not a number`)
  return 2 * value
}

export function tryResolvePath(scene: Scene, path: string): unknown {
  try {
    return resolvePath(scene, path)
  } catch {
    return undefined
  }
}

export function resolveNumber(scene: Scene, path: string, fallback = 0): number {
  const value = tryResolvePath(scene, path)
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

/**
 * Return a copy of `spec` with the field at `path` replaced.
 *
 * Structurally immutable: the caller gets a new spec and React re-renders from
 * it, rather than the scene being mutated under the physics world.
 */
export function setPath(spec: SimulationSpec, path: string, value: unknown): SimulationSpec {
  const next = structuredClone(spec) as SimulationSpec
  writeThrough(next.scene, path, value)
  return next
}

/** Apply many path writes at once — one clone rather than one per control. */
export function setPaths(spec: SimulationSpec, values: Record<string, unknown>): SimulationSpec {
  const next = structuredClone(spec) as SimulationSpec
  for (const [path, value] of Object.entries(values)) {
    try {
      writeThrough(next.scene, path, value)
    } catch {
      // The backend already rejected unresolvable binds; if one reaches here
      // anyway, skipping it beats blanking the whole simulation.
    }
  }
  return next
}

/**
 * The same path grammar over any object with its own id-addressed lists. A
 * 2D diagram uses it (`vectors.east.dx`); mirrors `resolve_diagram_path` and
 * `set_diagram_path` in `backend/simchat/schema/diagram.py`.
 */
export function resolveIn(root: object, path: string, idLists: Set<string>): unknown {
  const [container, key] = walk(root as Record<string, unknown>, path, idLists)
  return (container as Record<string | number, unknown>)[key]
}

export function setIn<T extends object>(root: T, path: string, value: unknown, idLists: Set<string>): T {
  const next = structuredClone(root)
  const [container, key] = walk(next as Record<string, unknown>, path, idLists)
  ;(container as Record<string | number, unknown>)[key] = value
  return next
}
