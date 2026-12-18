/**
 * Spec -> R3F/Rapier scene. One generic traversal; no per-scenario code.
 *
 * Two things here are ported rather than reinvented, because they are what
 * made the hand-coded benchmarks physically correct:
 *
 *  - `FrictionController`, from `InclinedPlane.tsx`. Rapier combines the two
 *    colliders' friction coefficients by averaging, and a single fixed
 *    coefficient cannot express a stick-slip transition. Swapping every
 *    collider between mu_s and mu_k on a speed threshold reproduces it. This
 *    is the non-obvious detail; without it a box that should slide sticks, or
 *    one that should stick creeps.
 *
 *  - The predicted-vs-measured readout pattern, from `Collision.tsx`.
 */

import { memo, useCallback, useEffect, useMemo, useRef, type RefObject } from 'react'
import { useFrame, type ThreeEvent } from '@react-three/fiber'
import * as THREE from 'three'
import {
  BallCollider,
  CoefficientCombineRule,
  CuboidCollider,
  CylinderCollider,
  RigidBody,
  useBeforePhysicsStep,
  useRevoluteJoint,
  useSpringJoint,
  type RapierRigidBody,
} from '@react-three/rapier'
import type { Attachment, Body, BodyType, Joint, Scene } from '@/types/spec'
import { fieldFor, fieldsFor, fluidReached, vec3, vec3Rad } from '@/types/spec'
import { halfExtents, shapeVolume, submergedVolume } from '@/sim/geometry'
import { STATIC_SPEED_THRESHOLD } from '@/sim/materials'

/**
 * One stable ref per body id, created before anything mounts.
 *
 * Bodies could register themselves on mount instead, but joints are built with
 * `useSpringJoint` during the same commit and would then see an empty
 * registry. Handing out refs up front means a joint always has something to
 * hold, populated by the time the world first steps.
 */
export type BodyRegistry = Map<string, RefObject<RapierRigidBody | null>>

export function useBodyRegistry(scene: Scene): BodyRegistry {
  const ids = scene.bodies.map((b) => b.id).join('|')
  return useMemo(() => {
    const registry: BodyRegistry = new Map()
    for (const body of scene.bodies) {
      registry.set(body.id, { current: null } as RefObject<RapierRigidBody | null>)
    }
    return registry
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ids])
}

// @react-three/rapier 2 types joint refs as never-null; its hooks only read
// them once the bodies have mounted, so the narrowing is safe here.
const rigidBodyBodyRef = (registry: BodyRegistry, id: string): RefObject<RapierRigidBody> =>
  (registry.get(id) ?? { current: null }) as RefObject<RapierRigidBody>


/** Rapier splits kinematic bodies into position- and velocity-driven kinds. */
function rapierType(type: BodyType) {
  return type === 'kinematic' ? ('kinematicPosition' as const) : type
}

/**
 * How two restitutions combine in a contact. Rapier averages them by default,
 * so a collision whose restitution slider moved one ball to 0.5 bounced at
 * 0.75 while the theory said 0.5, and a slider at 0 left the balls parting at
 * 0.5. Between two moving bodies the lower restitution now counts (`Min`), so
 * the slider decides when the other body is elastic; against a fixed surface
 * the bouncier one counts (`Max`), so a rubber ball still bounces on a wooden
 * floor whose own restitution is 0. Rapier uses the rule of higher priority
 * when two colliders differ, and `Max` outranks `Min`. Mirrors
 * `effective_restitution` in `backend/simchat/schema/validators.py`.
 */
export const restitutionRule = (type: BodyType) =>
  type === 'dynamic' ? CoefficientCombineRule.Min : CoefficientCombineRule.Max

// `halfExtents` lives in `sim/geometry.ts`: seating a body on a surface needs
// the same half-height the collider is built from, and two definitions of it
// would put the body through the surface by exactly their difference.

function ShapeCollider({ body, sensor = false }: { body: Body; sensor?: boolean }) {
  const { shape, material, mass_kg } = body
  // Fixed bodies have no mass; passing one to Rapier for a static collider is
  // ignored at best and confusing at worst.
  const massProps = body.type === 'dynamic' && mass_kg ? { mass: mass_kg } : {}
  const common = {
    friction: material.mu_s,
    restitution: material.restitution,
    restitutionCombineRule: restitutionRule(body.type),
    // The centre of an attraction is drawn but not solid. An eccentric orbit
    // passes close to its primary by definition, and a solid one turns the
    // periapsis — the fastest and most interesting part of the orbit — into a
    // bounce. The generated-JS baseline left the star solid and did exactly
    // that.
    sensor,
    ...massProps,
  }

  switch (shape.kind) {
    case 'sphere':
      return <BallCollider args={[Math.abs(shape.radius ?? 0.5)]} {...common} />
    case 'cylinder': {
      const r = Math.abs(shape.radius ?? 0.5)
      return <CylinderCollider args={[Math.abs(shape.height ?? r * 2) / 2, r]} {...common} />
    }
    case 'plane': {
      const [hx, , hz] = halfExtents(shape)
      return <CuboidCollider args={[hx || 25, 0.1, hz || 25]} {...common} />
    }
    case 'box':
    default:
      return <CuboidCollider args={halfExtents(shape)} {...common} />
  }
}

function ShapeMesh({ body }: { body: Body }) {
  const { shape, color } = body
  const [hx, hy, hz] = halfExtents(shape)
  // Read back by the hover handler on the group wrapping every body. Carried
  // on the mesh rather than passed as a callback per body so that `SpecBody`
  // keeps the prop identities Rapier depends on — a new handler each render
  // would remount bodies mid-flight.
  const userData = useMemo(() => ({ simBodyId: body.id }), [body.id])

  return (
    <mesh castShadow receiveShadow userData={userData}>
      {shape.kind === 'sphere' ? (
        <sphereGeometry args={[Math.abs(shape.radius ?? 0.5), 32, 24]} />
      ) : shape.kind === 'cylinder' ? (
        <cylinderGeometry args={[hx, hx, hy * 2, 32]} />
      ) : (
        <boxGeometry args={[hx * 2, hy * 2, hz * 2]} />
      )}
      <meshStandardMaterial color={color || '#0077ff'} />
    </mesh>
  )
}

/**
 * `React.memo` and the memoised prop arrays are load-bearing, not tidiness.
 *
 * Rapier re-applies `position`, `rotation` and `linearVelocity` when those
 * props change identity. Rebuilding the arrays on every render therefore
 * resets each body's velocity mid-flight — which presents as gravity having no
 * effect at all. Keep the identities stable for as long as the body data is
 * unchanged; a genuine parameter change remounts the world via `physicsKey`.
 */
/** Stable identity, as Rapier re-applies a prop whose identity changes. */
const LOCKED_ROTATION = { enabledRotations: [false, false, false] as [boolean, boolean, boolean] }

const SpecBody = memo(function SpecBody({
  body,
  registry,
  pulled = false,
  isAttractor = false,
  translationOnly = false,
}: {
  body: Body
  registry: BodyRegistry
  /** Under a force field, so uniform gravity must not also apply to it. */
  pulled?: boolean
  /** The centre of a force field: visible, but not something to collide with. */
  isAttractor?: boolean
  /** Held by a spring along one axis: it slides along it but never turns. */
  translationOnly?: boolean
}) {
  const position = useMemo(() => vec3(body.position), [body.position])
  const rotation = useMemo(() => vec3Rad(body.rotation_deg), [body.rotation_deg])
  const linearVelocity = useMemo(() => vec3(body.linear_velocity), [body.linear_velocity])
  const userData = useMemo(() => ({ id: body.id }), [body.id])

  return (
    <RigidBody
      ref={rigidBodyBodyRef(registry, body.id)}
      type={rapierType(body.type)}
      colliders={false}
      position={position}
      rotation={rotation}
      linearVelocity={linearVelocity}
      userData={userData}
      // A body held by an inverse-square field must not also be falling. The
      // scene's `gravity` is a world property, so this is the only place the
      // exemption can be made, and the validator rejects a spec that leaves
      // both switched on — but a spec is not the only way a scene reaches the
      // renderer, and superposing the two silently produces neither physics.
      gravityScale={pulled ? 0 : 1}
      // Passed only when set: the bindings apply every prop they are given, and
      // `enabledRotations={undefined}` throws inside them and blanks the scene.
      {...(translationOnly ? LOCKED_ROTATION : {})}
    >
      <ShapeCollider body={body} sensor={isAttractor} />
      <ShapeMesh body={body} />
      {body.attachments?.map((part) => (
        <AttachedPart key={part.id} part={part} body={body} />
      ))}
    </RigidBody>
  )
})

/**
 * A part welded to its parent: one more collider and mesh inside the *same*
 * rigid body, offset in the parent's frame.
 *
 * A pendulum's bob belongs here rather than in a second body hinged to the rod.
 * A revolute joint is a hinge, not a weld, so a bob joined that way can pivot
 * at the rod's tip — the assembly becomes a double pendulum and the declared
 * period stops describing it. Carried as an attachment it simply swings with
 * the arm, and it follows automatically when the arm's length is a control.
 */
function AttachedPart({ part, body }: { part: Attachment; body: Body }) {
  const offset = useMemo(() => vec3(part.offset), [part.offset])
  // An attachment is welded to its parent and has no state of its own, so
  // hovering the bob of a pendulum reports the arm it is part of.
  const partUserData = useMemo(() => ({ simBodyId: body.id }), [body.id])
  const [hx, hy, hz] = halfExtents(part.shape)
  const common = {
    friction: body.material.mu_s,
    restitution: body.material.restitution,
    restitutionCombineRule: restitutionRule(body.type),
    mass: Math.max(part.mass_kg, 1e-6),
    position: offset,
  }

  return (
    <>
      {part.shape.kind === 'sphere' ? (
        <BallCollider args={[Math.abs(part.shape.radius ?? 0.3)]} {...common} />
      ) : part.shape.kind === 'cylinder' ? (
        <CylinderCollider args={[hy, hx]} {...common} />
      ) : (
        <CuboidCollider args={[hx, hy, hz]} {...common} />
      )}
      <mesh castShadow receiveShadow position={offset} userData={partUserData}>
        {part.shape.kind === 'sphere' ? (
          <sphereGeometry args={[Math.abs(part.shape.radius ?? 0.3), 32, 24]} />
        ) : part.shape.kind === 'cylinder' ? (
          <cylinderGeometry args={[hx, hx, hy * 2, 32]} />
        ) : (
          <boxGeometry args={[hx * 2, hy * 2, hz * 2]} />
        )}
        <meshStandardMaterial color={part.color || '#e5533d'} />
      </mesh>
    </>
  )
}

/** Half-extent of the ground slab in `Ground` below. */
export const GROUND_HALF_EXTENT = 60

/** Camera distances a body may stray from the framed centre. Worst legitimate
 *  case across the benchmark is 1.5, so this leaves a wide margin. */
const SCENE_BOUND_IN_CAMERA_DISTANCES = 4

/** Speed no classroom scenario reaches; past it the solver has blown up. */
const RUNAWAY_SPEED = 300

/** How far a hinge's two anchors may drift apart before the joint has failed. */
const HINGE_SLACK = 0.5

/**
 * Watches for the scene leaving the situation it was built to demonstrate.
 *
 * A wall-clock limit is the wrong instrument: `duration_s` says how long a
 * scene is worth *watching*, which is a presentation choice, and enforcing it
 * as a stop truncates a demonstration whenever the model guesses low. What
 * actually needs detecting is physical — the scene has left its own domain and
 * nothing after that point illustrates anything.
 *
 * Four ways that happens, none of them scenario-specific:
 *
 *  - a body drops below the floor, so it has fallen through or off the world;
 *  - a body leaves the ground slab's footprint, which is what a projectile
 *    rolling frictionlessly off the edge does about eight seconds in;
 *  - a body exceeds a speed no classroom scenario reaches, meaning the solver
 *    has blown up rather than the physics having gone anywhere;
 *  - a joint's two anchors come apart, so the constraint the scene is built
 *    around is no longer holding.
 *
 * Reported upward rather than acted on here: the component that owns Reset
 * decides what to do about it.
 */
export function EscapeWatch({
  scene,
  registry,
  onEscape,
}: {
  scene: Scene
  registry: BodyRegistry
  onEscape: (reason: string) => void
}) {
  const fired = useRef(false)

  // How far from the framed centre a body may get before it has left the
  // demonstration, measured in camera distances.
  //
  // The reference has to be scene-relative — a fixed bound is meaningless
  // across scenes built at different scales — but it cannot be body size. A
  // ramp is 10 m because it is a ramp and its box travels 2 m; a football is
  // 0.22 m and legitimately flies 55 m, two hundred and fifty times its own
  // width. Across the benchmark that ratio spans three orders of magnitude,
  // so no multiple of it separates a correct scene from a runaway.
  //
  // The camera does not have that problem. Where it stands and what it looks
  // at is the author's own statement of where the action is, and legitimate
  // travel stays inside 1.5 camera distances for every scenario measured. The
  // ground slab remains a hard ceiling: past its edge a body has nothing under
  // it whatever the camera says.
  const { target, bound } = useMemo(() => {
    const c = scene.camera
    const distance = Math.hypot(
      c.position.x - c.target.x,
      c.position.y - c.target.y,
      c.position.z - c.target.z,
    )
    return {
      target: c.target,
      bound: Math.min(SCENE_BOUND_IN_CAMERA_DISTANCES * (distance || 15), GROUND_HALF_EXTENT),
    }
  }, [scene.camera])

  useFrame(() => {
    if (fired.current) return

    const escape = (reason: string) => {
      fired.current = true
      onEscape(reason)
    }

    for (const body of scene.bodies) {
      if (body.type !== 'dynamic') continue
      const rb = registry.get(body.id)?.current
      if (!rb) continue

      const p = rb.translation()
      const [, hy] = halfExtents(body.shape)

      if (scene.ground && p.y + hy < -0.5) return escape(`${body.id} fell below the floor`)
      if (Math.hypot(p.x - target.x, p.y - target.y, p.z - target.z) > bound) {
        return escape(`${body.id} left the scene`)
      }

      const v = rb.linvel()
      if (Math.hypot(v.x, v.y, v.z) > RUNAWAY_SPEED) {
        return escape(`${body.id} reached an impossible speed`)
      }
    }

    for (const joint of scene.joints) {
      if (joint.kind !== 'revolute') continue
      const a = registry.get(joint.body_a)?.current
      const b = registry.get(joint.body_b)?.current
      if (!a || !b) continue

      const pa = a.translation()
      const pb = b.translation()
      const ra = new THREE.Vector3(...(joint.anchor_a ? vec3(joint.anchor_a) : [0, 0, 0]))
      const rb2 = new THREE.Vector3(...(joint.anchor_b ? vec3(joint.anchor_b) : [0, 0, 0]))
      ra.applyQuaternion(new THREE.Quaternion(...Object.values(a.rotation())))
      rb2.applyQuaternion(new THREE.Quaternion(...Object.values(b.rotation())))

      const gap = new THREE.Vector3(pa.x + ra.x, pa.y + ra.y, pa.z + ra.z).distanceTo(
        new THREE.Vector3(pb.x + rb2.x, pb.y + rb2.y, pb.z + rb2.z),
      )
      if (gap > HINGE_SLACK) return escape(`${joint.id} came apart`)
    }
  })

  return null
}

function Ground({ scene, body }: { scene: Scene; body: RefObject<RapierRigidBody | null> }) {
  const m = scene.ground_material
  // Seen from above the grid is the reference, and the slab, 120 m across,
  // only covered the start of a route hundreds of metres long. The collider stays.
  const shown = scene.camera.view !== 'top'
  return (
    <RigidBody ref={body} type="fixed" colliders={false} position={[0, -0.1, 0]}>
      <CuboidCollider
        args={[60, 0.1, 60]}
        friction={m.mu_s}
        restitution={m.restitution}
        restitutionCombineRule={restitutionRule('fixed')}
      />
      <mesh receiveShadow position={[0, 0, 0]} visible={shown}>
        <boxGeometry args={[120, 0.2, 120]} />
        <meshStandardMaterial color="#7d8a7d" />
      </mesh>
    </RigidBody>
  )
}

/**
 * A helix of unit height along +Y, built once and reused.
 *
 * Drawn as geometry rather than a line so it reads as a spring from any camera
 * angle, and so stretching it is a scale along one axis rather than a rebuild.
 */
function makeCoilGeometry(
  turns = 9,
  coilRadius = 0.2,
  tubeRadius = 0.035,
  segments = 260,
): THREE.TubeGeometry {
  const points: THREE.Vector3[] = []
  for (let i = 0; i <= segments; i++) {
    const t = i / segments
    const angle = t * turns * Math.PI * 2
    points.push(new THREE.Vector3(Math.cos(angle) * coilRadius, t, Math.sin(angle) * coilRadius))
  }
  return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points), segments, tubeRadius, 8, false)
}

/**
 * A spring joint: the Rapier constraint plus the coil that makes it visible.
 *
 * The constraint alone leaves the scene showing a ball hanging under a plate
 * with nothing between them, which reads as a bug and hides the very thing the
 * scenario is about — a spring visibly stretching and compressing is most of
 * the pedagogical content of a Hooke's-law demonstration.
 *
 * Rapier has no declarative spring joint, so each one needs its own hook call,
 * and hooks cannot be called in a loop — hence one component per joint.
 */
function SpringJoint({ joint, registry }: { joint: Joint; registry: BodyRegistry }) {
  const anchorA = useMemo(
    () => new THREE.Vector3(...(joint.anchor_a ? vec3(joint.anchor_a) : [0, 0, 0])),
    [joint.anchor_a],
  )
  const anchorB = useMemo(
    () => new THREE.Vector3(...(joint.anchor_b ? vec3(joint.anchor_b) : [0, 0, 0])),
    [joint.anchor_b],
  )

  useSpringJoint(
    rigidBodyBodyRef(registry, joint.body_a),
    rigidBodyBodyRef(registry, joint.body_b),
    [anchorA, anchorB, joint.rest_length ?? 1, joint.stiffness ?? 50, joint.damping ?? 0],
  )

  const coil = useRef<THREE.Mesh>(null)
  const geometry = useMemo(() => makeCoilGeometry(), [])
  useEffect(() => () => geometry.dispose(), [geometry])

  // Scratch vectors, reused so the per-frame update allocates nothing.
  const from = useRef(new THREE.Vector3()).current
  const to = useRef(new THREE.Vector3()).current
  const axis = useRef(new THREE.Vector3()).current
  const up = useRef(new THREE.Vector3(0, 1, 0)).current

  useFrame(() => {
    const mesh = coil.current
    const a = registry.get(joint.body_a)?.current
    const b = registry.get(joint.body_b)?.current
    if (!mesh || !a || !b) return

    const pa = a.translation()
    const pb = b.translation()
    from.set(pa.x, pa.y, pa.z).add(anchorA)
    to.set(pb.x, pb.y, pb.z).add(anchorB)

    axis.subVectors(to, from)
    const length = axis.length()
    if (length < 1e-4) {
      mesh.visible = false
      return
    }
    mesh.visible = true

    // The geometry runs from y=0 to y=1, so anchoring it at `from` and scaling
    // y by the separation makes it span the gap exactly.
    mesh.position.copy(from)
    mesh.quaternion.setFromUnitVectors(up, axis.divideScalar(length))
    mesh.scale.set(1, length, 1)
  })

  return (
    <mesh ref={coil} geometry={geometry} castShadow>
      <meshStandardMaterial color="#9aa4ad" metalness={0.65} roughness={0.35} />
    </mesh>
  )
}

/**
 * A revolute joint: a hinge. The bodies keep their relative position and may
 * only rotate about one shared axis.
 *
 * Unlike a spring there is nothing to draw. The constraint holds two anchor
 * points together, and the visible pivot is whatever body the author put
 * there — a bracket, a bearing, the ramp's own corner. Inventing a coupling
 * mesh here would draw hardware the scene never declared.
 *
 * The axis defaults to z. A scene is authored in the xy plane facing the
 * camera, so z is the only axis about which a hinge swings in view; a
 * pendulum given the y axis would spin flat and look motionless.
 */
function RevoluteJoint({ joint, registry }: { joint: Joint; registry: BodyRegistry }) {
  const anchorA = useMemo(
    () => new THREE.Vector3(...(joint.anchor_a ? vec3(joint.anchor_a) : [0, 0, 0])),
    [joint.anchor_a],
  )
  const anchorB = useMemo(
    () => new THREE.Vector3(...(joint.anchor_b ? vec3(joint.anchor_b) : [0, 0, 0])),
    [joint.anchor_b],
  )
  const axis = useMemo(() => {
    if (joint.axis === 'x') return new THREE.Vector3(1, 0, 0)
    if (joint.axis === 'y') return new THREE.Vector3(0, 1, 0)
    return new THREE.Vector3(0, 0, 1)
  }, [joint.axis])

  const hinge = useRevoluteJoint(
    rigidBodyBodyRef(registry, joint.body_a),
    rigidBodyBodyRef(registry, joint.body_b),
    [anchorA, anchorB, axis],
  )

  // Hinged parts touch by construction — an arm's end sits inside the bracket
  // it pivots on — so their colliders overlap permanently. Left enabled, the
  // contact solver spends every step pushing them apart while the joint pulls
  // them together: the arm's distance from its pivot visibly breathes, energy
  // is injected rather than conserved, and the measured period comes out
  // several times too fast. Attachment and collision are alternatives, and a
  // joint is the statement that this pair is attached.
  useEffect(() => {
    hinge.current?.setContactsEnabled(false)
  }, [hinge])

  return null
}

function Joints({ scene, registry }: { scene: Scene; registry: BodyRegistry }) {
  return (
    <>
      {scene.joints
        .filter((j) => j.kind === 'spring')
        .map((j) => (
          <SpringJoint key={j.id} joint={j} registry={registry} />
        ))}
      {scene.joints
        .filter((j) => j.kind === 'revolute')
        .map((j) => (
          <RevoluteJoint key={j.id} joint={j} registry={registry} />
        ))}
    </>
  )
}

/**
 * Softening radius, as a fraction of the starting distance.
 *
 * `1/r^2` diverges at the centre, and a body that passes very close to the
 * primary gets an impulse large enough to fling it out of the scene in one
 * step — which looks exactly like the solver blowing up, and gets reported as
 * such by `EscapeWatch`. Clamping the radius keeps the force finite in the one
 * regime where no orbit is being demonstrated anyway.
 */
const FIELD_SOFTENING = 0.05

/** One body's own copy of the orbital state, in double precision. */
type OrbitalState = {
  x: number
  y: number
  z: number
  vx: number
  vy: number
  vz: number
}

/**
 * Applies every `point_gravity` field, every fluid region and every body's
 * `applied_force`, once per physics step.
 *
 * They live in one component because they share Rapier's force accumulators:
 * forces and torques persist until reset, so a `resetForces` inside one loop
 * would wipe whatever another had just added.
 *
 * **Orbits are integrated here, not by Rapier.** This is the part that took
 * three attempts to get right, so it is worth stating why.
 *
 * Rapier is a float32 engine. Handed the same circular orbit and the same
 * symplectic scheme, a hand-written float64 integrator holds its radius to
 * 0.02% over 115 orbits while Rapier's grows it by 14.7% — and the growth is
 * secular, so it does not matter how long you are willing to wait: the orbit
 * swells until the body leaves. In a nested scene it swells past the Hill
 * radius and the moon is taken by the star, which is precisely what a reviewer
 * watched happen. Refining the timestep converges (Rapier is first-order and
 * correct, just imprecise) but the constant is so large that 1/20000 still
 * drifts 6%.
 *
 * So field-driven bodies keep their authoritative position and velocity here,
 * in doubles, integrated with symplectic Euler — velocity from the force,
 * then position from the new velocity — and Rapier is told the answer each
 * step. That makes it a renderer for these bodies rather than a solver, which
 * costs their collision response; orbital scenes do not use it, primaries are
 * sensors, and a body that is also in a fluid is left to Rapier entirely.
 *
 * Accelerations for every body are computed *before* any of them moves, so a
 * moon and the planet it orbits advance from the same instant rather than the
 * moon seeing a planet that has already taken its step.
 */
function AppliedForces({ scene, registry }: { scene: Scene; registry: BodyRegistry }) {
  // Rebuilt whenever the scene changes, which is also when `<Physics>`
  // remounts — so the double-precision state is always seeded from the spec
  // the learner is currently looking at.
  const plan = useMemo(() => {
    const g = Math.hypot(scene.gravity.x, scene.gravity.y, scene.gravity.z)

    const orbital: {
      bodyId: string
      softening: number
      sources: { mu: number; sourceId: string }[]
      push: { x: number; y: number; z: number } | null
      state: OrbitalState
    }[] = []
    const floating: {
      bodyId: string
      shape: Body['shape']
      density: number
      drag: number
      surfaceY: number
      centerX: number
      centerZ: number
      halfX: number
      halfZ: number
      volume: number
      g: number
    }[] = []
    // A push or a pull: a constant force, applied afresh every step.
    const pushed: { bodyId: string; force: { x: number; y: number; z: number } }[] = []

    for (const body of scene.bodies) {
      if (body.type !== 'dynamic') continue
      const f = body.applied_force
      const force = f && (f.x !== 0 || f.y !== 0 || f.z !== 0) ? { x: f.x, y: f.y, z: f.z } : null

      // Where it ends up, not only where it starts: a stone thrown into a pool
      // from a roof feels the water once it gets there.
      const region = g > 0 ? fluidReached(scene, body.id) : null
      const inFluid = Boolean(region && region.density > 0)
      const fields = fieldsFor(scene, body.id).filter((f) => f.mu > 0)

      // A body subject to both is left to Rapier: buoyancy is a contact-scale
      // effect the shadow integrator does not model, and silently dropping it
      // would be worse than the drift.
      if (fields.length > 0 && !inFluid) {
        const primary = fieldFor(scene, body.id)
        const primarySource = scene.bodies.find((b) => b.id === primary?.source)
        const r0 = primarySource
          ? Math.hypot(
              body.position.x - primarySource.position.x,
              body.position.y - primarySource.position.y,
              body.position.z - primarySource.position.z,
            )
          : 1
        orbital.push({
          bodyId: body.id,
          // Sized to the *dominant* field's separation: softening exists to
          // tame the singularity at the centre a body is actually orbiting,
          // and sizing it off a distant star would blunt the force everywhere.
          softening: Math.max(1e-3, FIELD_SOFTENING * (r0 || 1)),
          sources: fields.map((f) => ({ mu: f.mu, sourceId: f.source })),
          // A thrust on an orbiting body joins the attraction here, since
          // Rapier is told the answer rather than asked for it.
          push: force && body.mass_kg ? { x: force.x / body.mass_kg, y: force.y / body.mass_kg, z: force.z / body.mass_kg } : null,
          state: {
            x: body.position.x,
            y: body.position.y,
            z: body.position.z,
            vx: body.linear_velocity.x,
            vy: body.linear_velocity.y,
            vz: body.linear_velocity.z,
          },
        })
      }

      if (force && !(fields.length > 0 && !inFluid)) pushed.push({ bodyId: body.id, force })

      // Buoyancy is the weight of the displaced fluid, so a scene with no
      // gravity has no buoyancy either — correctly, since nothing would sink
      // to be pushed back up.
      if (inFluid && region) {
        floating.push({
          bodyId: body.id,
          shape: body.shape,
          density: region.density,
          drag: region.linear_drag ?? 0,
          surfaceY: region.center.y + region.half_extents.y,
          centerX: region.center.x,
          centerZ: region.center.z,
          halfX: region.half_extents.x,
          halfZ: region.half_extents.z,
          volume: Math.max(1e-9, shapeVolume(body.shape)),
          g,
        })
      }
    }

    // Where each field's source is. A source that is itself orbiting is looked
    // up in `orbital` so the moon follows the planet's double-precision
    // position rather than the float32 one Rapier is displaying.
    const byId = new Map(orbital.map((o) => [o.bodyId, o]))
    const fixedSource = new Map<string, { x: number; y: number; z: number }>()
    for (const body of scene.bodies) {
      if (!byId.has(body.id)) {
        fixedSource.set(body.id, { x: body.position.x, y: body.position.y, z: body.position.z })
      }
    }

    const floatingIds = new Set(floating.map((f) => f.bodyId))
    return { orbital, floating, floatingIds, pushed, byId, fixedSource }
  }, [scene])

  useBeforePhysicsStep((world) => {
    const dt = world.timestep

    // ── orbits: integrated here, in double precision ──
    if (plan.orbital.length > 0) {
      const accel = plan.orbital.map((link) => {
        const { x, y, z } = link.state
        let ax = 0
        let ay = 0
        let az = 0
        for (const { mu, sourceId } of link.sources) {
          const moving = plan.byId.get(sourceId)
          const c = moving ? moving.state : plan.fixedSource.get(sourceId)
          if (!c) continue
          const dx = x - c.x
          const dy = y - c.y
          const dz = z - c.z
          const r = Math.max(link.softening, Math.hypot(dx, dy, dz))
          // a = -mu * r_hat / r^2, written as -mu / r^3 * r_vec.
          const s = -mu / (r * r * r)
          ax += dx * s
          ay += dy * s
          az += dz * s
        }
        if (link.push) {
          ax += link.push.x
          ay += link.push.y
          az += link.push.z
        }
        return { ax, ay, az }
      })

      for (let i = 0; i < plan.orbital.length; i++) {
        const link = plan.orbital[i]
        const a = accel[i]
        const st = link.state
        // Symplectic Euler: velocity from the force, then position from the
        // *new* velocity. That ordering is what keeps the orbit's energy
        // bounded instead of growing.
        st.vx += a.ax * dt
        st.vy += a.ay * dt
        st.vz += a.az * dt
        st.x += st.vx * dt
        st.y += st.vy * dt
        st.z += st.vz * dt

        const rb = registry.get(link.bodyId)?.current
        if (!rb) continue
        rb.setTranslation({ x: st.x, y: st.y, z: st.z }, true)
        rb.setLinvel({ x: st.vx, y: st.vy, z: st.vz }, true)
      }
    }

    // ── buoyancy: left to Rapier, which is the right tool for it ──
    for (const link of plan.floating) {
      const rb = registry.get(link.bodyId)?.current
      if (!rb) continue

      rb.resetForces(true)
      rb.resetTorques(true)

      const p = rb.translation()
      if (
        Math.abs(p.x - link.centerX) > link.halfX ||
        Math.abs(p.z - link.centerZ) > link.halfZ
      ) {
        continue // drifted out of the pool's footprint
      }

      const { volume, centroidY } = submergedVolume(link.shape, link.surfaceY - p.y)
      if (volume <= 0) continue

      // F = rho * V_displaced * g, applied at the centre of the displaced
      // volume rather than at the centre of mass. At the centre of mass it
      // would only lift; here it also rights a heeled body, which is most of
      // what floating actually looks like.
      rb.addForceAtPoint(
        { x: 0, y: link.density * volume * link.g, z: 0 },
        { x: p.x, y: p.y + centroidY, z: p.z },
        true,
      )

      // Without drag a float bobs for ever, which no real block does. Scaled
      // by how much of the body is in the fluid, so one barely touching the
      // surface is barely damped.
      const v = rb.linvel()
      const damping = -link.drag * (volume / link.volume) * rb.mass()
      rb.addForce({ x: v.x * damping, y: v.y * damping, z: v.z * damping }, true)
    }

    // ── applied forces: a push or a pull, the same at every step ──
    // Rapier keeps added forces until they are reset. A floating body's were
    // reset above, with its buoyancy already added; any other is reset here.
    for (const link of plan.pushed) {
      const rb = registry.get(link.bodyId)?.current
      if (!rb) continue
      if (!plan.floatingIds.has(link.bodyId)) rb.resetForces(true)
      rb.addForce(link.force, true)
    }
  })

  return null
}

/**
 * The water, drawn.
 *
 * A fluid region that is invisible is a scene where a block hangs in mid-air
 * for no stated reason, so the box is rendered translucent with its top face
 * — the free surface — where the physics puts it.
 */
function FluidRegions({ scene }: { scene: Scene }) {
  return (
    <>
      {(scene.fluid_regions ?? []).map((region) => (
        <mesh
          key={region.id}
          position={[region.center.x, region.center.y, region.center.z]}
        >
          <boxGeometry
            args={[
              region.half_extents.x * 2,
              region.half_extents.y * 2,
              region.half_extents.z * 2,
            ]}
          />
          <meshStandardMaterial
            color="#2a7fbf"
            transparent
            opacity={0.42}
            roughness={0.15}
            metalness={0.05}
          />
        </mesh>
      ))}
    </>
  )
}

/**
 * Stick-slip friction, generalised from `InclinedPlane.tsx` to every dynamic
 * body in the scene.
 *
 * Rapier exposes one friction coefficient per collider and averages the pair
 * in contact, so static and kinetic friction cannot both be expressed at once.
 * Each frame, a body slower than the threshold gets mu_s and a moving one gets
 * mu_k. Coefficients are only written when a body crosses the threshold, not
 * every frame.
 *
 * The floor switches as a fixed ramp does. Left at its static coefficient, a
 * crate sliding on it obeyed the mean of its own mu_k and the floor's mu_s,
 * and slowed faster than the friction the scene declares.
 *
 * Switched before every physics step, not every rendered frame. Colliders are
 * built with their static coefficient, and the world takes several steps
 * before the first frame is drawn (a quarter of a second on a slow mount): a
 * crate launched at 2 m/s slid that long on static friction, and stopped at
 * 1.32 s instead of 1.37 s whenever the page was slow to start.
 */
function FrictionController({
  scene,
  registry,
  ground,
}: {
  scene: Scene
  registry: BodyRegistry
  ground: RefObject<RapierRigidBody | null>
}) {
  const moving = useRef<Map<string, boolean>>(new Map())
  const groundMoving = useRef<boolean | null>(null)

  useBeforePhysicsStep(() => {
    // A fixed ramp has no speed of its own; it takes its coefficient from
    // whatever is sliding on it, so the fastest dynamic body sets the regime
    // for the static geometry too.
    let fastest = 0
    for (const body of scene.bodies) {
      if (body.type !== 'dynamic') continue
      const rb = registry.get(body.id)?.current
      if (!rb) continue
      const v = rb.linvel()
      fastest = Math.max(fastest, Math.hypot(v.x, v.y, v.z))
    }

    const floor = ground.current
    if (floor) {
      const nowMoving = fastest > STATIC_SPEED_THRESHOLD
      if (groundMoving.current !== nowMoving) {
        groundMoving.current = nowMoving
        const mu = nowMoving ? scene.ground_material.mu_k : scene.ground_material.mu_s
        for (let i = 0; i < floor.numColliders(); i++) floor.collider(i).setFriction(mu)
      }
    }

    for (const body of scene.bodies) {
      const rb = registry.get(body.id)?.current
      if (!rb) continue

      let speed = fastest
      if (body.type === 'dynamic') {
        const v = rb.linvel()
        speed = Math.hypot(v.x, v.y, v.z)
      }

      const nowMoving = speed > STATIC_SPEED_THRESHOLD
      if (moving.current.get(body.id) === nowMoving) continue
      moving.current.set(body.id, nowMoving)

      const mu = nowMoving ? body.material.mu_k : body.material.mu_s
      for (let i = 0; i < rb.numColliders(); i++) {
        rb.collider(i).setFriction(mu)
      }
    }
  })

  return null
}

/** Walk up from the hit object until something claims a body id. */
function bodyIdOf(object: THREE.Object3D | null): string | null {
  let node: THREE.Object3D | null = object
  while (node) {
    const id = (node.userData as { simBodyId?: string })?.simBodyId
    if (id) return id
    node = node.parent
  }
  return null
}

export const SceneGraph = memo(function SceneGraph({
  scene,
  registry,
  onHover,
  onHoverMove,
  onSelect,
}: {
  scene: Scene
  registry: BodyRegistry
  /** Called with a body id on enter and `null` on leave. */
  onHover?: (bodyId: string | null) => void
  /** Called with canvas-relative pointer coordinates while over a body. */
  onHoverMove?: (x: number, y: number) => void
  /** Called with a body id when one is clicked or tapped. */
  onSelect?: (bodyId: string) => void
}) {
  const attractors = useMemo(
    () => new Set((scene.force_fields ?? []).map((f) => f.source)),
    [scene.force_fields],
  )

  // A mass on a spring that acts along one axis is the textbook oscillator:
  // it translates and nothing else. Left free to turn, a block on a
  // frictionless floor picked up a little yaw from its four contact points
  // within a few oscillations; the spring's anchor, fixed to the block, then
  // left the axis, the spring twisted the block further, and the motion became
  // erratic. A body that also turns about a hinge, or hangs on a spring set to
  // `free`, keeps its rotations.
  const translationOnly = useMemo(() => {
    const hinged = new Set(
      scene.joints.filter((j) => j.kind === 'revolute').flatMap((j) => [j.body_a, j.body_b]),
    )
    return new Set(
      scene.joints
        .filter((j) => j.kind === 'spring' && j.axis && j.axis !== 'free')
        .flatMap((j) => [j.body_a, j.body_b])
        .filter((id) => !hinged.has(id)),
    )
  }, [scene.joints])

  // One handler for every body rather than one per body: pointer events bubble
  // up the R3F tree, and the hit mesh names itself through `userData`.
  const hovered = useRef<string | null>(null)
  // The floor's rigid body, whose friction follows whatever slides on it.
  const ground = useRef<RapierRigidBody | null>(null)

  const handleMove = useCallback(
    (event: ThreeEvent<PointerEvent>) => {
      const id = bodyIdOf(event.object)
      if (id !== hovered.current) {
        hovered.current = id
        onHover?.(id)
      }
      if (id) {
        // `offsetX/Y` is relative to the canvas, which is what the overlay is
        // positioned within.
        onHoverMove?.(event.nativeEvent.offsetX, event.nativeEvent.offsetY)
      }
    },
    [onHover, onHoverMove],
  )

  const handleOut = useCallback(() => {
    if (hovered.current !== null) {
      hovered.current = null
      onHover?.(null)
    }
  }, [onHover])

  // Click pins the tooltip open. Hover is the quick glance; pinning is what
  // makes the information usable — it survives the pointer moving away, it
  // can be read while a slider is dragged, and it is the only form of this
  // that works on a touch screen, where there is no hover at all.
  const handleClick = useCallback(
    (event: ThreeEvent<MouseEvent>) => {
      const id = bodyIdOf(event.object)
      if (!id) return
      // Only the nearest hit should pin; without this a click passes through
      // to whatever is behind and the far body wins.
      event.stopPropagation()
      onSelect?.(id)
    },
    [onSelect],
  )

  return (
    <>
      {scene.ground && <Ground scene={scene} body={ground} />}
      <group onPointerMove={handleMove} onPointerOut={handleOut} onClick={handleClick}>
        {scene.bodies.map((body) => (
          <SpecBody
            key={body.id}
            body={body}
            registry={registry}
            pulled={fieldsFor(scene, body.id).length > 0}
            isAttractor={attractors.has(body.id)}
            translationOnly={translationOnly.has(body.id)}
          />
        ))}
      </group>
      <Joints scene={scene} registry={registry} />
      <FluidRegions scene={scene} />
      <AppliedForces scene={scene} registry={registry} />
      <FrictionController scene={scene} registry={registry} ground={ground} />
    </>
  )
})
