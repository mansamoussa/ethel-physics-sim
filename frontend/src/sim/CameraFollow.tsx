/**
 * The camera follows a body the viewer asked to focus on.
 *
 * A planet is hard to click and harder to keep in view: it moves while the
 * viewer turns the camera after it. Focus (in `BodyBar`) names a body, and
 * this glides the orbit target to it, then carries the target and the camera
 * along with it every frame. Only the two are moved, by the same amount, so
 * the viewing direction and distance stay as the viewer left them, and orbit
 * and zoom keep working around the body.
 *
 * Mounted outside `<Physics>`: a relaunch remounts the world, not this, and
 * the body's ref in the registry is the same across the remount.
 */

import { useEffect, useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'

import type { BodyRegistry } from '@/sim/SceneGraph'

/** How quickly the target reaches the body, per second (exponential). */
const GLIDE_RATE = 9
/** Closer than this and the glide is over: the target locks on to the body. */
const LOCKED_M = 1e-3

export function CameraFollow({ registry, followId }: { registry: BodyRegistry; followId: string | null }) {
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  const locked = useRef(false)
  const body = useMemo(() => new THREE.Vector3(), [])
  const shift = useMemo(() => new THREE.Vector3(), [])

  useEffect(() => {
    locked.current = false
  }, [followId])

  useFrame(({ camera }, delta) => {
    if (!followId || !controls) return
    const rb = registry.get(followId)?.current
    if (!rb) return
    const p = rb.translation()
    body.set(p.x, p.y, p.z)
    shift.copy(body).sub(controls.target)
    if (!locked.current) {
      if (shift.length() < LOCKED_M) locked.current = true
      else shift.multiplyScalar(1 - Math.exp(-GLIDE_RATE * Math.min(delta, 0.1)))
    }
    controls.target.add(shift)
    camera.position.add(shift)
    controls.update()
  })

  return null
}
