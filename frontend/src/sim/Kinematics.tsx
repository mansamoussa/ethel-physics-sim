/**
 * Moves the kinematic bodies that follow a motion given in advance.
 *
 * No force acts on them: each physics step sets where the body will be at the
 * end of the step, from `motionAt` and the physics clock, and Rapier works out
 * the velocity that gets it there. So their speed reads correctly, they push
 * dynamic bodies out of their way, and pause and slow motion apply to them as
 * to everything else. A relaunch remounts the world and this with it, so the
 * clock starts again at zero.
 */

import { useMemo, useRef } from 'react'
import { useBeforePhysicsStep } from '@react-three/rapier'

import type { Scene } from '@/types/spec'
import type { BodyRegistry } from '@/sim/SceneGraph'
import { motionAt } from '@/sim/motion'

export function Kinematics({ scene, registry }: { scene: Scene; registry: BodyRegistry }) {
  const movers = useMemo(() => scene.bodies.filter((b) => b.type === 'kinematic' && b.motion), [scene.bodies])
  const t = useRef(0)

  useBeforePhysicsStep((world) => {
    if (movers.length === 0) return
    t.current += world.timestep
    for (const body of movers) {
      const rb = registry.get(body.id)?.current
      if (!rb || !body.motion) continue
      const { p } = motionAt(body.motion, body.position, body.linear_velocity, t.current)
      rb.setNextKinematicTranslation({ x: p[0], y: p[1], z: p[2] })
    }
  })

  return null
}
