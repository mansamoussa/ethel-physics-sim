/**
 * TypeScript mirror of `backend/simchat/schema/spec.py`.
 *
 * The backend serves the authoritative JSON Schema at `GET /api/schema`; this
 * file is the hand-maintained TS view of it. If the two drift, the renderer
 * silently ignores fields the generator is emitting — so any change to the
 * Pydantic models belongs here in the same commit.
 */

export interface Vec3 {
  x: number
  y: number
  z: number
}

export type ShapeKind = 'box' | 'sphere' | 'cylinder' | 'plane'

export interface Shape {
  kind: ShapeKind
  half_extents: Vec3 | null
  radius: number | null
  height: number | null
}

export type MaterialName = 'wood' | 'steel' | 'rubber' | 'ice' | 'custom'

export interface Material {
  name: MaterialName
  /** Static friction coefficient — the sliding threshold. */
  mu_s: number
  /** Kinetic friction coefficient — resistance while moving. Always <= mu_s. */
  mu_k: number
  restitution: number
}

export type BodyType = 'dynamic' | 'fixed' | 'kinematic'

/**
 * Seat a body on another body's top face.
 *
 * Position and rotation become derived rather than authored — the only form
 * that survives a control rotating the support. See `sim/geometry.ts`.
 */
export interface Support {
  /** Id of the body to rest on. */
  body: string
  /** Metres from the support's centre along its own length (local +x). */
  along: number
  /** Metres from the support's centre across its width (local +z). */
  lateral: number
  /** Clearance above the surface, metres. Usually 0. */
  gap: number
}

/** Rotate a body about a fixed world point instead of its own centre. */
export interface Pivot {
  /** The point that stays put, in half-extent units: `{x: 1, y: -1, z: 0}` is
   *  the middle of the +x end, on the underside. */
  corner: Vec3
  /** World position that point is pinned to. */
  at: Vec3
}

/** A part welded to a body, carried rigidly with it. See `Attachment` in
 *  `backend/simchat/schema/spec.py` for why a bob is not a second body. */
export interface Attachment {
  id: string
  shape: Shape
  offset: Vec3
  mass_kg: number
  color: string
}

export interface Body {
  id: string
  type: BodyType
  shape: Shape
  /** Centre of the body. Derived, and overwritten, when `rests_on` or `pivot`
   *  is set — do not write to it directly. */
  position: Vec3
  rotation_deg: Vec3
  linear_velocity: Vec3
  mass_kg: number | null
  material: Material
  color: string
  rests_on: Support | null
  pivot: Pivot | null
  /** Parts welded to this body, swinging with it as one rigid unit. */
  attachments?: Attachment[]
  /** `kinematic` bodies only: a motion given in advance, with no force. */
  motion?: Motion | null
  /** `dynamic` bodies only: a constant force at the centre, newtons, world axes. */
  applied_force?: Vec3 | null
}

/**
 * A motion given in advance (mirrors `Motion` in `simchat/schema/spec.py`):
 * a route of `legs` walked at `speed`, or a velocity changing at a constant
 * `acceleration`, stopped at rest with `stop_at_rest`. See `sim/motion.ts`.
 */
export interface Motion {
  kind: 'path' | 'uniform'
  legs: Vec3[]
  speed: number | null
  acceleration: Vec3 | null
  stop_at_rest: boolean
}

/** Moves: a dynamic body under forces, or a kinematic one following a motion. */
export const isMoving = (body: Body): boolean =>
  body.type === 'dynamic' || (body.type === 'kinematic' && !!body.motion)

export type JointKind = 'spring' | 'fixed' | 'revolute'

/**
 * The direction a spring acts along. Declaring it lets the anchors be aligned
 * on the other two axes, so the spring can only stretch and compress — an
 * off-axis spring puts part of its restoring force into another direction and
 * stops being the 1-D oscillator the scenario is about. `'free'` is a
 * deliberate opt-out for an inclined spring somebody asked for.
 */
export type JointAxis = 'x' | 'y' | 'z' | 'free'

export interface Joint {
  id: string
  kind: JointKind
  body_a: string
  body_b: string
  axis: JointAxis | null
  stiffness: number | null
  rest_length: number | null
  damping: number | null
  anchor_a: Vec3 | null
  anchor_b: Vec3 | null
}

/**
 * An inverse-square attraction toward one body: `F = -mu*m*r_hat/r^2`.
 *
 * `Scene.gravity` is one vector everywhere, which is right for a scene near a
 * surface and wrong for anything that orbits — an orbit needs a force whose
 * direction follows a moving body and whose magnitude falls off with distance.
 * Without this the only circular motion the schema can express is a body on a
 * hinge, which is a pendulum however it is labelled.
 *
 * `mu` is `G*M`, the standard gravitational parameter, because that is what
 * the closed-form results are written in terms of.
 */
export interface ForceField {
  id: string
  kind: 'point_gravity'
  /** Id of the body at the centre of the attraction. */
  source: string
  /** `G*M` in m³/s². Circular speed at radius r is `sqrt(mu/r)`. */
  mu: number
  /** Ids pulled by this field. Empty means every dynamic body but the source. */
  affects: string[]
}

/**
 * A body of still fluid filling an axis-aligned box. Its **top face** is the
 * free surface.
 *
 * Buoyancy belongs to the surroundings, not to a body: the same block floats
 * in water and does nothing in air. Whether something floats is therefore not
 * authored — it follows from `mass_kg` and the shape's volume, which the
 * schema already carries. See `FluidRegion` in the backend.
 */
export interface FluidRegion {
  id: string
  /** kg/m³. Water 1000, seawater 1025, oil ~900, glycerine 1260. */
  density: number
  center: Vec3
  half_extents: Vec3
  /** Damping per second while submerged; without it a float bobs for ever. */
  linear_drag: number
}

export interface Camera {
  position: Vec3
  target: Vec3
  fov: number
  /** `top` (the ground from above) and `side` are orthographic and framed to
   *  the scene; `position` and `target` then do not apply. */
  view?: 'perspective' | 'top' | 'side'
}

export interface Scene {
  /** Uniform acceleration on every dynamic body not covered by a force field.
   *  Zero in a scene driven by `force_fields`. */
  gravity: Vec3
  bodies: Body[]
  joints: Joint[]
  /** Inverse-square attractions. Absent or empty for surface-gravity scenes —
   *  older specs predate the field, so treat `undefined` as none. */
  force_fields?: ForceField[]
  /** Bodies of still fluid. Absent or empty unless something is meant to float. */
  fluid_regions?: FluidRegion[]
  ground: boolean
  ground_material: Material
  camera: Camera
}

/**
 * Every field acting on a body. Their forces superpose.
 *
 * A list, not one field: a moon is pulled by its planet *and* by the star the
 * planet orbits. Returning only the first match dropped the second force
 * entirely, which is the difference between a moon that orbits and one that
 * wanders off.
 *
 * An empty `affects` means every dynamic body except the source. That default
 * is expanded here and nowhere else: the renderer, the readouts and the
 * prediction all have to agree on who is being pulled, and three copies of the
 * rule is three chances for them to disagree.
 */
/**
 * The fluid a body is in or above, judged on its horizontal footprint only.
 *
 * Horizontal only: a block held above the water still belongs to the pool it
 * is about to fall into. Mirrors `Scene.fluid_at`.
 */
export function fluidAt(scene: Scene, bodyId: string): FluidRegion | null {
  const body = scene.bodies.find((b) => b.id === bodyId)
  if (!body) return null
  for (const region of scene.fluid_regions ?? []) {
    if (
      Math.abs(body.position.x - region.center.x) <= region.half_extents.x &&
      Math.abs(body.position.z - region.center.z) <= region.half_extents.z
    ) {
      return region
    }
  }
  return null
}

/**
 * The fluid a body ends up in: the one it starts over, or else the one its
 * free flight comes down into.
 *
 * `fluidAt` only looks where a body starts, which is right for a block put in
 * a pool and wrong for a stone thrown into one from a roof: it starts over the
 * building, so nothing linked it to the water, and it fell through as if
 * through air. The flight is the launch from the start position under uniform
 * gravity, ignoring anything in the way, and it reaches a region if it comes
 * down through the region's surface inside its footprint. A body sliding into
 * the water down a ramp is not covered. Mirrors `Scene.fluid_reached` in
 * `simchat/schema/spec.py`.
 */
export function fluidReached(scene: Scene, bodyId: string): FluidRegion | null {
  const start = fluidAt(scene, bodyId)
  if (start) return start
  const body = scene.bodies.find((b) => b.id === bodyId)
  const g = -scene.gravity.y
  if (!body || body.type !== 'dynamic' || g <= 0) return null

  const { x, y, z } = body.position
  const { x: vx, y: vy, z: vz } = body.linear_velocity
  let best: FluidRegion | null = null
  let soonest = Infinity
  for (const region of scene.fluid_regions ?? []) {
    const surface = region.center.y + region.half_extents.y
    // Coming down through the surface: y + vy t - g t²/2 = surface, later root.
    const disc = vy * vy + 2 * g * (y - surface)
    if (disc < 0) continue
    const t = (vy + Math.sqrt(disc)) / g
    if (t <= 0 || t >= soonest) continue
    if (
      Math.abs(x + vx * t - region.center.x) <= region.half_extents.x &&
      Math.abs(z + vz * t - region.center.z) <= region.half_extents.z
    ) {
      best = region
      soonest = t
    }
  }
  return best
}

export function fieldsFor(scene: Scene, bodyId: string): ForceField[] {
  const out: ForceField[] = []
  for (const field of scene.force_fields ?? []) {
    if (bodyId === field.source) continue
    if (field.affects?.length) {
      if (field.affects.includes(bodyId)) out.push(field)
    } else {
      const body = scene.bodies.find((b) => b.id === bodyId)
      if (body?.type === 'dynamic') out.push(field)
    }
  }
  return out
}

/**
 * The field whose orbit this body is *in* — the strongest at t = 0.
 *
 * Superposition decides how the body moves; this decides which orbit the
 * readouts report and the prediction describes. `mu/r²` at the starting
 * position is what separates them, and it is why "the moon orbits the planet"
 * is the true description even though the star pulls it too.
 *
 * Mirrors `Scene.field_for` in the backend.
 */
export function fieldFor(scene: Scene, bodyId: string): ForceField | null {
  const body = scene.bodies.find((b) => b.id === bodyId)
  if (!body) return null

  let best: ForceField | null = null
  let bestPull = 0
  for (const field of fieldsFor(scene, bodyId)) {
    const source = scene.bodies.find((b) => b.id === field.source)
    if (!source || field.mu <= 0) continue
    const r2 =
      (body.position.x - source.position.x) ** 2 +
      (body.position.y - source.position.y) ** 2 +
      (body.position.z - source.position.z) ** 2
    const pull = r2 > 0 ? field.mu / r2 : Infinity
    if (best === null || pull > bestPull) {
      best = field
      bestPull = pull
    }
  }
  return best
}

export interface Control {
  /** Dotted path into the scene, e.g. `bodies.ramp.rotation_deg.z`. */
  bind: string
  label: string
  unit: string | null
  min: number | null
  max: number | null
  step: number | null
  options: string[] | null
}

export type Quantity =
  | 'speed'
  | 'velocity_x'
  | 'velocity_y'
  | 'position_x'
  | 'position_y'
  | 'momentum'
  | 'kinetic_energy'
  | 'height'
  /** Distance from the body's force-field source, not from the world origin. */
  | 'radius'
  /** Speed relative to that source — the same as `speed` for a fixed primary. */
  | 'orbital_speed'
  /** Share of the body's volume below a fluid surface, 0..1. */
  | 'submerged_fraction'
  /** How far the body's centre sits below a fluid surface, metres. */
  | 'depth'
  /** Physics time since the scene started, seconds. */
  | 'time'
  /** Measured from the body's starting position, metres. */
  | 'displacement_x'
  | 'displacement_y'
  /** Straight-line distance from the body's starting position, metres. */
  | 'distance'
  /** Kinetic + gravitational + spring + field potential energy, joules. */
  | 'mechanical_energy'
  /** Momentum along x, kg·m/s; summed over the dynamic bodies without a body. */
  | 'momentum_x'
  /** Distance travelled along the way, metres. */
  | 'path_length'
  /** Direction of the displacement from the start, degrees, in the readout's plane. */
  | 'heading_deg'
  /** Distance to the readout's `other` body, metres. */
  | 'separation'
  /** Speed relative to the readout's `other` body. */
  | 'relative_speed'
  /** Size of the body's acceleration, from the change in its velocity. */
  | 'acceleration'
  /** Its x component. */
  | 'acceleration_x'

/**
 * When a readout is taken. `live` is the current value; every other moment
 * holds its value once reached, until the scene restarts. Mirrors
 * `ReadoutMoment` in `simchat/schema/spec.py`.
 */
export type ReadoutMoment = 'live' | 'start' | 'peak' | 'impact' | 'rest' | 'max' | 'min' | 'end'

export interface Readout {
  label: string
  quantity: Quantity
  body: string | null
  unit: string | null
  /** Absent in specifications written before moments existed: read as `live`. */
  at?: ReadoutMoment
  /** `separation` and `relative_speed`: the second body. */
  other?: string | null
  /** `heading_deg`: `xy` for a vertical plane, `xz` for the ground (north = -z). */
  plane?: 'xy' | 'xz'
}

export type Law =
  | 'coulomb_friction'
  | 'projectile_range'
  | 'shm_period'
  | 'momentum_conservation'
  | 'pendulum_period'
  | 'orbital_period'
  | 'archimedes'
  /** A system's total mechanical energy stays at its starting value. */
  | 'energy_conservation'
  /** A system's total momentum along x stays at its starting value. */
  | 'momentum_total'
  /** A route of legs walked at a speed: distance travelled against displacement. */
  | 'path_motion'
  /** Motion at a constant acceleration, stopping at rest when braking. */
  | 'uniform_acceleration'
  /** Newton's second law: a constant applied force against friction on a level floor. */
  | 'applied_force'

/** One law parameter, bound to a scene field by dotted path. */
export interface LawParam {
  name: string
  path: string
}

export interface ExpectedPhysics {
  law: Law
  /**
   * A list rather than a map: structured-output strict mode requires every
   * object to declare explicit properties, so an open-ended `Record` cannot
   * be expressed in the schema the model is constrained by.
   */
  params: LawParam[]
  tolerance: number
  prediction: string | null
  /** The bodies a law covers; required by the conservation laws. */
  bodies?: string[]
}

export const paramMap = (ep: ExpectedPhysics): Record<string, string> =>
  Object.fromEntries(ep.params.map((p) => [p.name, p.path]))

export interface SimulationSpec {
  version: 1
  title: string
  explanation: string
  scene: Scene
  controls: Control[]
  readouts: Readout[]
  expected_physics: ExpectedPhysics | null
  /** Further laws the scene demonstrates, each checked like the main one. */
  more_physics?: ExpectedPhysics[]
  duration_s: number
  /** When the run ends, physics seconds, if the request named a run time.
   *  It also ends earlier at rest. Absent or null: no time limit. */
  stop_after_s?: number | null
}

/** Every declared law: the main one first. Mirrors `SimulationSpec.laws()`. */
export function lawsOf(spec: SimulationSpec): ExpectedPhysics[] {
  return [...(spec.expected_physics ? [spec.expected_physics] : []), ...(spec.more_physics ?? [])]
}

export const vec3 = (v: Vec3): [number, number, number] => [v.x, v.y, v.z]

export const DEG = Math.PI / 180

export const vec3Rad = (v: Vec3): [number, number, number] => [
  v.x * DEG,
  v.y * DEG,
  v.z * DEG,
]
