/**
 * `DiagramSpec`: a 2D diagram, mirroring `backend/simchat/schema/diagram.py`.
 * See there for what each field means; the two must stay in step.
 */

import type { Control } from '@/types/spec'

export type VectorKind = 'components' | 'polar' | 'between' | 'sum'
export type CurveKind = 'line' | 'polynomial' | 'kinematics' | 'data'
export type KinematicQuantity = 'position' | 'velocity' | 'acceleration'
export type DiagramQuantity =
  | 'magnitude'
  | 'angle_deg'
  | 'x_component'
  | 'y_component'
  | 'path_length'
  | 'distance'
  | 'value_at'
export type DiagramLaw = 'vector_sum' | 'path_vs_displacement' | 'components' | 'uniform_acceleration'

export interface Axis {
  label: string
  unit: string | null
  min: number | null
  max: number | null
}

export interface Axes {
  x: Axis
  y: Axis
  equal_scale: boolean
  grid: boolean
}

export interface Point {
  id: string
  x: number
  y: number
  label: string | null
}

export interface Vector {
  id: string
  kind: VectorKind
  tail: string | null
  dx: number | null
  dy: number | null
  magnitude: number | null
  angle_deg: number | null
  start: string | null
  end: string | null
  of: string[]
  label: string | null
  color: string
  dashed: boolean
  show_components: boolean
  show_magnitude: boolean
}

export interface AngleMark {
  id: string
  between: string[]
  label: string | null
}

export interface DataPoint {
  x: number
  y: number
}

export interface Curve {
  id: string
  kind: CurveKind
  slope: number | null
  intercept: number | null
  coefficients: number[]
  x0: number | null
  v0: number | null
  a: number | null
  quantity: KinematicQuantity | null
  stops_at_rest: boolean
  points: DataPoint[]
  x_min: number | null
  x_max: number | null
  label: string | null
  color: string
}

export interface DiagramReadout {
  label: string
  quantity: DiagramQuantity
  of: string[]
  at: number | null
  unit: string | null
}

export interface ClaimedValue {
  name: string
  value: number
}

export interface DiagramMath {
  law: DiagramLaw
  of: string[]
  claimed: ClaimedValue[]
  tolerance: number
}

export interface DiagramSpec {
  version: 1
  title: string
  explanation: string
  axes: Axes
  points: Point[]
  vectors: Vector[]
  angles: AngleMark[]
  curves: Curve[]
  controls: Control[]
  readouts: DiagramReadout[]
  expected_math: DiagramMath[]
}
