/**
 * True-scale views: the ground seen from above (`top`), or the x-y plane seen
 * from the side (`side`), without perspective.
 *
 * A reviewer asked for a walking route "with the same scale on both axes". A
 * perspective camera shrinks what is far away, so a top-down route drawn
 * through one is not to scale. These views use an orthographic camera framed
 * to the scene: the bodies and, for a motion given in advance, every point its
 * route will pass through, which is known before it starts. A metre grid with
 * a round spacing is drawn in the plane, and its spacing is shown in a corner.
 *
 * Where a body moving under forces will go is not known in advance, so the
 * frame also takes in the camera's target, the author's statement of where
 * the action is, and `PlanKeepInView` follows a lone moving body at the same
 * scale. Framed on the start alone, a crate pulled along a floor began zoomed
 * in on itself and slid off the screen.
 *
 * Conventions: on the ground, east is +x and north is -z, so in the top view
 * north is up the screen.
 */

import { useEffect, useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'

import { fieldsFor, isMoving, type Scene } from '@/types/spec'
import { halfExtents } from '@/sim/geometry'
import { motionExtent } from '@/sim/motion'
import type { BodyRegistry } from '@/sim/SceneGraph'
import { keepInView } from '@/sim/keepInView'

export type PlanKind = 'top' | 'side'

export interface PlanFrame {
  /** Centre and half-spans of the framed area, in the view's two axes. */
  cx: number
  cy: number
  halfW: number
  halfH: number
  /** Grid spacing, metres. */
  step: number
}

/** The area to frame: every body, and every point a given motion reaches. */
export function planFrame(scene: Scene, view: PlanKind): PlanFrame {
  const pts: [number, number][] = []
  const add = (x: number, y: number, z: number, r = 0) => {
    const a = x
    const b = view === 'top' ? z : y
    pts.push([a - r, b - r], [a + r, b + r])
  }
  for (const body of scene.bodies) {
    const [hx, hy, hz] = halfExtents(body.shape)
    const r = Math.max(hx, view === 'top' ? hz : hy)
    add(body.position.x, body.position.y, body.position.z, r)
    if (body.motion) {
      for (const p of motionExtent(body.motion, body.position, body.linear_velocity, 10)) add(p[0], p[1], p[2], r)
    }
  }
  const target = scene.camera.target
  if (target && pts.length > 0) add(target.x, target.y, target.z)
  if (pts.length === 0) pts.push([-5, -5], [5, 5])
  const xs = pts.map((p) => p[0])
  const ys = pts.map((p) => p[1])
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const halfW = Math.max(1, ((x1 - x0) / 2) * 1.15)
  const halfH = Math.max(1, ((y1 - y0) / 2) * 1.15)
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, halfW, halfH, step: niceStep(2 * Math.max(halfW, halfH) / 8) }
}

function niceStep(raw: number): number {
  const p = 10 ** Math.floor(Math.log10(raw))
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p
}

/** Points the orthographic camera at the frame and zooms it to fit the canvas.
 *  `resetKey` changes on a relaunch, which puts the camera back on the frame. */
export function PlanCamera({ view, frame, resetKey = 0 }: { view: PlanKind; frame: PlanFrame; resetKey?: number }) {
  const camera = useThree((s) => s.camera)
  const size = useThree((s) => s.size)
  const controls = useThree((s) => s.controls) as { target: THREE.Vector3; update: () => void } | null

  useEffect(() => {
    if (!(camera instanceof THREE.OrthographicCamera)) return
    const { cx, cy, halfW, halfH } = frame
    if (view === 'top') {
      camera.up.set(0, 0, -1)
      camera.position.set(cx, Math.max(halfW, halfH) * 4 + 10, cy)
      camera.lookAt(cx, 0, cy)
    } else {
      camera.up.set(0, 1, 0)
      camera.position.set(cx, cy, Math.max(halfW, halfH) * 4 + 10)
      camera.lookAt(cx, cy, 0)
    }
    camera.zoom = Math.min(size.width / (2 * halfW), size.height / (2 * halfH))
    camera.near = 0.1
    camera.far = Math.max(halfW, halfH) * 20 + 100
    camera.updateProjectionMatrix()
    if (controls) {
      if (view === 'top') controls.target.set(cx, 0, cy)
      else controls.target.set(cx, cy, 0)
      controls.update()
    }
  }, [camera, size.width, size.height, view, frame, controls, resetKey])

  return null
}

/** How quickly the view catches up, per second (exponential), as `CameraFollow`. */
const PAN_RATE = 9

/**
 * Follows the one body in a top or side view that moves, at the same scale:
 * the view stays put while the body is well inside it and pans after it when
 * it nears an edge, as the JavaScript scenes follow theirs. A pendulum or a
 * spring stays in frame and never moves the view.
 *
 * Only when exactly one body moves, and only one moved by forces. With
 * several, keeping them all in view meant drifting between them, which reads
 * as the camera wandering; Focus follows any one of them. A route given in
 * advance, or an orbit, is framed whole from the start (`planFrame`), and
 * panning after its walker took the start of the route out of view.
 *
 * Steps aside while Focus follows a body, and once the viewer pans or zooms;
 * a relaunch (`resetKey`) hands the view back to it.
 */
export function PlanKeepInView({
  view,
  scene,
  registry,
  disabled,
  resetKey = 0,
}: {
  view: PlanKind
  scene: Scene
  registry: BodyRegistry
  disabled: boolean
  resetKey?: number
}) {
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  const touched = useRef(false)
  const followed = useMemo(() => {
    const moving = scene.bodies.filter(isMoving)
    const only = moving.length === 1 ? moving[0] : null
    if (!only || only.type !== 'dynamic' || fieldsFor(scene, only.id).length > 0) return null
    const [hx, hy, hz] = halfExtents(only.shape)
    return { id: only.id, r: Math.max(hx, view === 'top' ? hz : hy) }
  }, [scene, view])
  const offset = useMemo(() => new THREE.Vector3(), [])

  useEffect(() => {
    touched.current = false
  }, [resetKey])
  useEffect(() => {
    if (!controls) return
    const onStart = () => (touched.current = true)
    controls.addEventListener('start', onStart)
    return () => controls.removeEventListener('start', onStart)
  }, [controls])

  useFrame(({ camera, size }, delta) => {
    if (disabled || touched.current || !controls || !followed) return
    if (!(camera instanceof THREE.OrthographicCamera)) return
    const rb = registry.get(followed.id)?.current
    if (!rb) return
    const p = rb.translation()
    const q: [number, number] = [p.x, view === 'top' ? p.z : p.y]
    const { r } = followed
    const min: [number, number] = [q[0] - r, q[1] - r]
    const max: [number, number] = [q[0] + r, q[1] + r]
    const t = controls.target
    const center: [number, number] = [t.x, view === 'top' ? t.z : t.y]
    const half: [number, number] = [size.width / (2 * camera.zoom), size.height / (2 * camera.zoom)]
    // The top view's screen-up is -z (north up), so its vertical span is in z.
    const [da, db] = keepInView(center, half, { min, max })
    if (da === 0 && db === 0) return
    const glide = 1 - Math.exp(-PAN_RATE * Math.min(delta, 0.1))
    offset.set(da * glide, view === 'top' ? 0 : db * glide, view === 'top' ? db * glide : 0)
    t.add(offset)
    camera.position.add(offset)
    controls.update()
  })

  return null
}

/** A grid in the view's plane, at the frame's round spacing. */
export function PlanGrid({ view, frame }: { view: PlanKind; frame: PlanFrame }) {
  const grid = useMemo(() => {
    const extent = 2 * Math.max(frame.halfW, frame.halfH) * 1.5
    const divisions = Math.max(2, Math.ceil(extent / frame.step))
    const g = new THREE.GridHelper(divisions * frame.step, divisions, 0x94a3b8, 0xcbd5e1)
    const centre = (n: number) => Math.round(n / frame.step) * frame.step
    if (view === 'top') {
      g.position.set(centre(frame.cx), 0.02, centre(frame.cy))
    } else {
      g.rotation.x = Math.PI / 2
      g.position.set(centre(frame.cx), centre(frame.cy), -0.05)
    }
    const material = g.material as THREE.Material
    material.transparent = true
    material.opacity = 0.7
    material.depthWrite = false
    return g
  }, [view, frame])
  useEffect(() => () => grid.dispose(), [grid])
  // Carried along when the view pans, so the metres stay readable wherever
  // the bodies have gone; snapped to the grid step, so its lines never slide.
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  useFrame(() => {
    if (!controls) return
    const snap = (n: number) => Math.round(n / frame.step) * frame.step
    const t = controls.target
    if (view === 'top') grid.position.set(snap(t.x), 0.02, snap(t.z))
    else grid.position.set(snap(t.x), snap(t.y), -0.05)
  })
  return <primitive object={grid} />
}
