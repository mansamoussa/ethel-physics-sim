/**
 * Fixed bodies that hide a moving one are drawn see-through.
 *
 * A reviewer asked for balls bouncing in an enclosed box, and got one: six
 * opaque walls, the front one between the camera and every ball, so the scene
 * showed a grey slab and nothing moving. The model cannot be expected to place
 * the camera around its own walls, and an open box would let the balls out.
 * So the renderer looks: every few frames it casts a ray from the camera to
 * each moving body, and a fixed body the ray passes through before reaching it
 * is faded until it no longer hides anything. Walls, a building in front of a
 * thrown stone, a support post in front of a pendulum: all the same case.
 *
 * Meshes are found by the `simBodyId` each body's mesh carries (see
 * `ShapeMesh`), and materials are changed by reference, never through React
 * state at frame rate.
 */

import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'

import type { Scene } from '@/types/spec'

/** How opaque a fixed body is while it hides a moving one. */
const FADED = 0.22
/** Checked every this many frames: occlusion changes slowly. */
const EVERY = 6

type Faded = THREE.Mesh & { material: THREE.MeshStandardMaterial }

export function SeeThrough({ scene }: { scene: Scene }) {
  const kinds = useMemo(() => new Map(scene.bodies.map((b) => [b.id, b.type])), [scene.bodies])
  const frame = useRef(0)
  const raycaster = useMemo(() => new THREE.Raycaster(), [])
  const target = useMemo(() => new THREE.Vector3(), [])
  const direction = useMemo(() => new THREE.Vector3(), [])
  const hits = useMemo<THREE.Intersection[]>(() => [], [])

  useFrame(({ scene: root, camera }) => {
    if (frame.current++ % EVERY !== 0) return
    // Found afresh each time: a control change remounts the world and its
    // meshes, and the walk over a few dozen objects costs nothing.
    const fixed: Faded[] = []
    const moving: THREE.Mesh[] = []
    root.traverse((object) => {
      const id = object.userData?.simBodyId as string | undefined
      if (!id || !(object instanceof THREE.Mesh)) return
      if (kinds.get(id) === 'dynamic') moving.push(object)
      else if (object.material instanceof THREE.MeshStandardMaterial) fixed.push(object as Faded)
    })
    if (fixed.length === 0 || moving.length === 0) return

    const hiding = new Set<THREE.Object3D>()
    for (const body of moving) {
      body.getWorldPosition(target)
      direction.copy(target).sub(camera.position)
      const reach = direction.length()
      raycaster.set(camera.position, direction.normalize())
      raycaster.far = reach
      for (const wall of fixed) {
        hits.length = 0
        wall.raycast(raycaster, hits)
        if (hits.some((h) => h.distance < reach - 1e-3)) hiding.add(wall)
      }
    }

    for (const wall of fixed) {
      const fade = hiding.has(wall)
      const m = wall.material
      if (m.transparent === fade) continue
      m.transparent = fade
      m.opacity = fade ? FADED : 1
      m.depthWrite = !fade
      m.needsUpdate = true
      wall.castShadow = !fade
    }
  })

  return null
}
