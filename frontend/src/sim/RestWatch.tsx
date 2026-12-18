/**
 * Stops the run once nothing moves any more.
 *
 * A box that has finished sliding, a damped spring at equilibrium, a ball at
 * rest after landing: from then on the clock, the time readout and the plots
 * only grow a flat line. So once every moving body has been still for a
 * second, the world is stopped and the scene says so; Relaunch, Reset or a
 * control change start it again.
 *
 * Two guards keep it from stopping too early. A box that never moves is at
 * rest from the first step, but the live checks need time to conclude (1.5 s
 * to say a box stays put, 2 s for a conservation drift), so nothing stops
 * before 2 s of physics or while a check is still measuring. And a body at the
 * top of a swing is still only for an instant, which the one-second hold rules
 * out. Orbits and undamped oscillations never come to rest and run on.
 */

import { useRef } from 'react'
import { useAfterPhysicsStep } from '@react-three/rapier'

import { isMoving, type Scene } from '@/types/spec'
import type { BodyRegistry } from '@/sim/SceneGraph'
import type { ReadoutStore } from '@/sim/readoutStore'
import { REST_SPEED } from '@/sim/heldReadouts'

/** Still for this long, in physics seconds, counts as at rest. */
const HOLD_S = 1
/** Never stopped before this much physics time: the checks need it. */
const MIN_RUN_S = 2
/** Angular speed below which a body counts as not turning, rad/s. */
const REST_SPIN = 0.02

export function RestWatch({
  scene,
  registry,
  store,
  onRest,
}: {
  scene: Scene
  registry: BodyRegistry
  /** The panel's frames, for whether any live check is still measuring. */
  store: ReadoutStore
  /** Called once, with the physics time the scene came to rest. */
  onRest: (t: number) => void
}) {
  const t = useRef(0)
  const stillSince = useRef<number | null>(null)
  const done = useRef(false)

  useAfterPhysicsStep((world) => {
    if (done.current) return
    t.current += world.timestep
    let still = true
    for (const body of scene.bodies) {
      if (!isMoving(body)) continue
      const rb = registry.get(body.id)?.current
      if (!rb || rb.isSleeping()) continue
      const v = rb.linvel()
      const w = rb.angvel()
      if (Math.hypot(v.x, v.y, v.z) > REST_SPEED || Math.hypot(w.x, w.y, w.z) > REST_SPIN) {
        still = false
        break
      }
    }
    if (!still) {
      stillSince.current = null
      return
    }
    stillSince.current ??= t.current
    if (t.current - stillSince.current < HOLD_S || t.current < MIN_RUN_S) return
    if (store.getSnapshot().checks.some((c) => c?.status === 'measuring')) return
    done.current = true
    onRest(stillSince.current)
  })

  return null
}

/**
 * Ends the run at the time the request named (`stop_after_s`): "run for 3 s,
 * but end earlier if it stops". `RestWatch` ends it earlier at rest.
 *
 * Unlike the rest watch it does not wait for the live checks. The time was
 * fixed by the request, and a check still measuring then says so; the
 * validator warns when a law's outcome comes after the end.
 */
export function TimeLimit({ stopAfter, onEnd }: { stopAfter: number; onEnd: (t: number) => void }) {
  const t = useRef(0)
  const done = useRef(false)

  useAfterPhysicsStep((world) => {
    if (done.current) return
    t.current += world.timestep
    // Half a step early counts: 180 steps of 1/60 s add up to a hair under 3.
    if (t.current < stopAfter - world.timestep / 2) return
    done.current = true
    onEnd(t.current)
  })

  return null
}
