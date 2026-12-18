/**
 * Friction coefficients, ported from
 * `web-physics-benchmarks/src/experiments/InclinedPlane.tsx`.
 *
 * These are the values the hand-coded benchmarks were verified against, so
 * reusing them verbatim is what makes the generic renderer's results
 * comparable with the benchmark results in the thesis.
 *
 * The backend carries the same table as `Material` presets. A spec always
 * ships its own `mu_s`/`mu_k`, so these are the fallback for a material named
 * without coefficients, and the source for material-picker controls.
 */

import type { Material, MaterialName } from '@/types/spec'

export const MATERIAL_NAMES: MaterialName[] = ['wood', 'steel', 'rubber', 'ice']

/** Static friction coefficients (sliding threshold). */
export const STATIC_FRICTION: Record<string, number> = {
  'ice-ice': 0.1,
  'ice-rubber': 0.3,
  'ice-steel': 0.1,
  'ice-wood': 0.15,
  'rubber-rubber': 1.15,
  'rubber-steel': 0.7,
  'rubber-wood': 0.9,
  'steel-steel': 0.25,
  'steel-wood': 0.3,
  'wood-wood': 0.5,
}

/** Kinetic friction coefficients (motion resistance, always < static). */
export const KINETIC_FRICTION: Record<string, number> = {
  'ice-ice': 0.05,
  'ice-rubber': 0.2,
  'ice-steel': 0.05,
  'ice-wood': 0.1,
  'rubber-rubber': 1.0,
  'rubber-steel': 0.6,
  'rubber-wood': 0.8,
  'steel-steel': 0.15,
  'steel-wood': 0.2,
  'wood-wood': 0.4,
}

function lookup(table: Record<string, number>, a: string, b: string, fallback: number): number {
  return table[[a, b].sort().join('-')] ?? fallback
}

export const staticFriction = (a: string, b: string): number =>
  lookup(STATIC_FRICTION, a, b, 0.5)

export const kineticFriction = (a: string, b: string): number =>
  lookup(KINETIC_FRICTION, a, b, 0.4)

/** Preset for a named material against itself. */
export function presetMaterial(name: MaterialName): Material {
  return {
    name,
    mu_s: staticFriction(name, name),
    mu_k: kineticFriction(name, name),
    restitution: 0,
  }
}

/**
 * Speed below which a body counts as at rest and static friction applies.
 * The benchmark's threshold; changing it changes where the stick-slip
 * transition happens, so it stays a single named constant.
 */
export const STATIC_SPEED_THRESHOLD = 0.05
