/**
 * The renderer: a `SimulationSpec` in, an interactive 3D scene out.
 *
 * Nothing here knows about inclined planes or projectiles. Every scenario —
 * the four benchmark ones and anything the model invents — goes through the
 * same traversal, which is what makes generated specs renderable at all.
 */

import { useCallback, useEffect, useMemo, useState, useRef } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { Physics } from '@react-three/rapier'
import * as THREE from 'three'

import type { SimulationSpec } from '@/types/spec'
import { fieldFor, fluidReached, isMoving, vec3 } from '@/types/spec'
import { halfExtents } from '@/sim/geometry'
import { EscapeWatch, SceneGraph, useBodyRegistry } from '@/sim/SceneGraph'
import { ControlsPanel } from '@/sim/ControlsPanel'
import { Trails } from '@/sim/Trails'
import { SeeThrough } from '@/sim/SeeThrough'
import { BodyBar } from '@/sim/BodyBar'
import { CameraFollow } from '@/sim/CameraFollow'
import { PhysicsClock } from '@/sim/PhysicsClock'
import { RestWatch, TimeLimit } from '@/sim/RestWatch'
import { Kinematics } from '@/sim/Kinematics'
import { PlanCamera, PlanGrid, PlanKeepInView, planFrame } from '@/sim/PlanView'
import { Plots } from '@/sim/Plots'
import { ARROW_COLORS, Vectors, frictionBodies } from '@/sim/Vectors'
import { BodyTooltip, TooltipSampler } from '@/sim/BodyTooltip'
import { ReadoutPanelConnected, ReadoutSampler } from '@/sim/Readouts'
import { createReadoutStore } from '@/sim/readoutStore'
import { frictionPaths, predictAll } from '@/sim/analytic'
import { seatBodies } from '@/sim/geometry'
import { setPath, setPaths } from '@/sim/paths'

export function SimulationRenderer({
  spec: initialSpec,
  height = 420,
  showControls = true,
  showReadouts = true,
}: {
  spec: SimulationSpec
  height?: number | string
  showControls?: boolean
  showReadouts?: boolean
}) {
  // Seated up front as well as after every change. The backend already seats
  // what it serves, so this is normally a no-op — but it also covers a spec
  // arriving from a fixture or a hand-edited file, and it costs one pass.
  const [spec, setSpec] = useState(() => seatBodies(initialSpec))
  const [generation, setGeneration] = useState(0)
  const [finished, setFinished] = useState(false)
  // When the run ended (physics time), after which the world is stopped:
  // everything came to rest, and the clock, the time readout and the plots
  // would only run on flat; or the run reached the time the request named.
  const [ended, setEnded] = useState<{ t: number; reason: 'rest' | 'time' } | null>(null)
  const endAtRest = useCallback((t: number) => setEnded((e) => e ?? { t, reason: 'rest' }), [])
  const endAtTime = useCallback((t: number) => setEnded((e) => e ?? { t, reason: 'time' }), [])

  // Samples bypass React state on their way to the panel. Routing them
  // through it re-rendered the scene 20 times a second, and each re-render
  // re-applied every body's `linearVelocity` — which reads as gravity being
  // switched off. See `readoutStore.ts`.
  const [readouts] = useState(createReadoutStore)

  // A view preference, not part of the spec — see the note at the top of
  // `Trails.tsx`. Toggling re-renders this component, which is safe because
  // every prop Rapier reads is memoised on the spec: the identities do not
  // change, so no body is handed a fresh `linearVelocity` mid-flight.
  const [showTrails, setShowTrails] = useState(true)
  // Velocity and force arrows, each with its own switch: a view aid, like
  // trails, on from the start because judging the physics is what they help.
  const [showVelocity, setShowVelocity] = useState(true)
  const [showForce, setShowForce] = useState(true)
  // Whose arrows are drawn. Every moving body in a scene with a few; none at
  // first in a crowded one (a gas of balls drew a thicket of arrows), where
  // the viewer picks bodies from the body bar or shows them all.
  const [arrowBodies, setArrowBodies] = useState(() => defaultArrowBodies(initialSpec))
  const toggleArrows = useCallback((id: string) => {
    setArrowBodies((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])
  const movingIds = useMemo(
    () => spec.scene.bodies.filter(isMoving).map((b) => b.id),
    [spec.scene.bodies],
  )
  const setAllArrows = useCallback(
    (on: boolean) => setArrowBodies(new Set(on ? movingIds : [])),
    [movingIds],
  )
  // Pause and slow motion, a view of the run rather than part of the spec.
  // Below 1× the world is stepped by `PhysicsClock` instead of Rapier's loop.
  const [paused, setPaused] = useState(false)
  const [speed, setSpeed] = useState<Speed>(1)
  // Whether anything in this scene actually travels on a curve. Not knowable
  // from the specification — a ball rolling along the ground has gravity
  // acting on it and moves in a straight line — so it is reported by `Trails`
  // once it has watched the scene run. Latched there, so this is set at most
  // once per body and never at frame rate.
  const [hasCurvedPath, setHasCurvedPath] = useState(false)

  // Physics stays paused until one frame has been rendered. That first frame
  // carries the whole mount cost — building colliders, compiling shaders,
  // allocating trail buffers — and Rapier integrates it: in the projectile
  // scene it arrived as a 275 ms delta, so the world jumped sixteen steps
  // before anything was drawn and the ball began its flight already 2.4 m
  // downrange. Discarding that delta costs one frame of stillness and makes
  // the recorded time axis mean what it says.
  const [warmedUp, setWarmedUp] = useState(false)
  const noteCurvedPath = useCallback(() => setHasCurvedPath(true), [])

  // Only the *identity* of the hovered body is React state — it changes on
  // enter and leave. The tooltip's position and its live numbers are written
  // straight into the DOM, because both change at frame rate and a re-render
  // at frame rate re-applies every body's `linearVelocity`, which reads as
  // gravity switching off. See `readoutStore.ts`.
  const [hoveredId, setHoveredId] = useState<string | null>(null)
  // Clicking a body pins its panel open. Hover is the glance; pinning is what
  // survives the pointer moving away — and it is the only form of this that
  // works on a touch screen, where hover does not exist.
  const [pinnedId, setPinnedId] = useState<string | null>(null)
  const tooltipRef = useRef<HTMLDivElement>(null)
  // The values written at the arrows' tips (`Vectors`), over the canvas.
  const arrowLabelsRef = useRef<HTMLDivElement>(null)
  // Which arrows the scene can draw, for the legend beside them.
  const arrowKinds = useMemo(
    () => ({
      net: spec.scene.bodies.some((b) => b.type === 'dynamic'),
      applied: spec.scene.bodies.some((b) => b.applied_force),
      friction: frictionBodies(spec.scene).size > 0,
    }),
    [spec.scene],
  )
  // The body the camera follows, set by Focus in the body bar. It follows
  // only a pinned body: releasing the pin, or pinning another, stops it.
  const [followId, setFollowId] = useState<string | null>(null)
  useEffect(() => {
    if (followId !== null && followId !== pinnedId) setFollowId(null)
  }, [followId, pinnedId])

  const handleHoverMove = useCallback((x: number, y: number) => {
    const el = tooltipRef.current
    // A pinned panel stays where it was put, or it would slide away under the
    // pointer that is trying to read it.
    if (!el || pinnedId) return
    // Offset from the cursor so the pointer never sits on the tooltip itself,
    // which would bounce the hover on and off.
    el.style.left = `${x + 14}px`
    el.style.top = `${y + 14}px`
  }, [pinnedId])

  // Dragging the camera ends in a click as far as the browser is concerned,
  // and R3F reports it as one. Left alone, orbiting the view around a scene
  // pins whichever body the drag happened to end on, or dismisses the panel
  // you were reading. So a gesture only counts as a click if the pointer
  // barely moved between press and release.
  const pressedAt = useRef<{ x: number; y: number } | null>(null)
  const wasDrag = useRef(false)

  const handlePointerDown = useCallback((e: React.PointerEvent) => {
    pressedAt.current = { x: e.clientX, y: e.clientY }
    wasDrag.current = false
  }, [])

  const handlePointerUp = useCallback((e: React.PointerEvent) => {
    const from = pressedAt.current
    wasDrag.current = from
      ? Math.hypot(e.clientX - from.x, e.clientY - from.y) > CLICK_SLOP_PX
      : false
  }, [])

  const handleSelect = useCallback((bodyId: string) => {
    if (wasDrag.current) return
    // Clicking the pinned body again releases it, so the same gesture opens
    // and closes.
    setPinnedId((current) => (current === bodyId ? null : bodyId))
  }, [])

  // A chip in the body bar does what clicking the body does. There is no
  // pointer position to put the panel at, so it opens under the bar.
  const handleBarSelect = useCallback((bodyId: string) => {
    const el = tooltipRef.current
    if (el) {
      el.style.left = `${TOOLTIP_UNDER_BAR.left}px`
      el.style.top = `${TOOLTIP_UNDER_BAR.top}px`
    }
    setPinnedId((current) => (current === bodyId ? null : bodyId))
  }, [])

  const handleMissed = useCallback(() => {
    if (wasDrag.current) return
    setPinnedId(null)
  }, [])

  // The body whose facts are on screen: a pin outranks a hover.
  const shownId = pinnedId ?? hoveredId

  // One stable ref per body id, so the friction controller, the readout
  // sampler and the joints can all reach a body by its spec id.
  const registry = useBodyRegistry(spec.scene)

  const handleChange = useCallback((bind: string, value: number | string) => {
    setSpec((current) => {
      try {
        // Writing through the path changes one number; seating rebuilds
        // everything that number determines. Without the second step, turning
        // the ramp leaves the box hanging at the angle it was authored for —
        // floating above the surface, or inside it and ejected underneath.
        let next = setPath(current, bind, value)
        // A friction coefficient belongs to the pair of surfaces in contact,
        // and the engine averages the two. Writing it to both makes the slider
        // set the coefficient it is labelled with (see `frictionPartner`).
        const [, partnerPath] = frictionPaths(current, bind)
        if (partnerPath) next = setPaths(next, { [partnerPath]: value })
        return seatBodies(next)
      } catch {
        return current
      }
    })
    setPaused(false)
    // Changing a parameter restarts the world. Rapier cannot re-shape a live
    // scene, and a student changing the ramp angle expects the box back at the
    // top, not wherever it had slid to.
    setFinished(false)
    setHasCurvedPath(false)
    setGeneration((n) => n + 1)
  }, [])

  // Runs the scene again from t = 0 with the controls as they are, for a
  // viewer who missed what happened: a projectile is in the air for about a
  // second. Reset, below, also restores the generated values.
  const handleRelaunch = useCallback(() => {
    setPaused(false)
    setFinished(false)
    escapes.current = 0
    startedAt.current = performance.now()
    setHasCurvedPath(false)
    setGeneration((n) => n + 1)
  }, [])

  const handleReset = useCallback(() => {
    setPaused(false)
    setSpec(seatBodies(initialSpec))
    setFinished(false)
    escapes.current = 0
    startedAt.current = performance.now()
    setHasCurvedPath(false)
    setGeneration((n) => n + 1)
  }, [initialSpec])

  // A scene runs until it leaves the situation it demonstrates, then replays.
  //
  // The obvious alternative — stop at `duration_s` — measures the wrong thing.
  // That field says how long a scene is worth *watching*, which is a
  // presentation choice the model guesses at from four examples; enforcing it
  // as a stop freezes a pendulum mid-swing whenever the guess is low. Leaving
  // it unenforced is what a reviewer found: a projectile landed correctly,
  // rolled frictionlessly off the 120 m ground slab after eight seconds, and
  // fell for three minutes, the panel reporting -143 km beside an explanation
  // promising it would land after 1.22 s.
  //
  // Escaping is a physical condition, so it is detected physically and the
  // scene restarts — a projectile loops, a pendulum that never escapes swings
  // for as long as anyone watches, and neither needs a number guessed for it.
  const escapes = useRef(0)
  const startedAt = useRef(performance.now())

  const handleEscape = useCallback((reason: string) => {
    // A scene that escapes immediately is broken rather than looping, and
    // restarting it forever would spin. Give up after a few quick failures and
    // leave the last frame on screen for the student to look at.
    const ranFor = (performance.now() - startedAt.current) / 1000
    escapes.current = ranFor < MIN_STABLE_RUN_S ? escapes.current + 1 : 0
    if (escapes.current >= MAX_QUICK_ESCAPES) {
      setFinished(true)
      return
    }
    if (import.meta.env.DEV) console.debug('[sim] restarting:', reason)
    startedAt.current = performance.now()
    setGeneration((n) => n + 1)
  }, [])

  // Remounting <Physics> under a new key is what actually rebuilds the world.
  useEffect(() => {
    setWarmedUp(false)
    setEnded(null)
    const frame = requestAnimationFrame(() => setWarmedUp(true))
    return () => cancelAnimationFrame(frame)
  }, [generation])

  const physicsKey = `${generation}`
  // The live readouts, which the plots offer. A held value is a single
  // number, and elapsed time plotted against time is the same diagonal line
  // in every scene, so neither is offered.
  const plotLabels = useMemo(
    () =>
      spec.readouts
        .filter((r) => (r.at ?? 'live') === 'live' && r.quantity !== 'time')
        .map((r) => r.label),
    [spec.readouts],
  )
  const plotUnits = useMemo(
    () => Object.fromEntries(spec.readouts.map((r) => [r.label, r.unit])),
    [spec.readouts],
  )
  const predictions = useMemo(() => predictAll(spec), [spec])
  // The longest period a declared law predicts sets the plots' moving window.
  const plotPeriod = useMemo(() => {
    const periods = predictions.map((p) => p?.values?.period).filter((v): v is number => typeof v === 'number' && v > 0)
    return periods.length ? Math.max(...periods) : undefined
  }, [predictions])
  const { camera } = spec.scene

  // Stable across renders, so a re-render of this component cannot hand Rapier
  // fresh prop arrays and disturb a running simulation.
  const gravity = useMemo(() => vec3(spec.scene.gravity), [spec.scene.gravity])

  // An orbit needs a finer timestep than a ramp does, and how much finer
  // depends on the *fastest* orbit in the scene rather than on there being one
  // at all. Rapier integrates the central force with semi-implicit Euler,
  // whose error per orbit is set by how many steps resolve it; a fixed step
  // sized for one orbit silently under-resolves any faster one.
  //
  // A nested system is where that bites. A moon circling its planet every 2.7 s
  // inside a planet-year of 28 s gets a tenth of the steps per orbit at the
  // same timestep, and the energy those errors inject is not a slow precession
  // but an unbinding: at 1/240 the moon spirals outward and is gone within
  // three planet orbits, which reads on screen as the moon simply flying away.
  //
  // So size the step by the shortest circular period present. Contact
  // scenarios keep the default — they are dominated by the collision solver,
  // where a smaller step buys accuracy nobody can see and costs frame rate
  // everybody can.
  const timeStep = useMemo(() => {
    const hasFields = (spec.scene.force_fields?.length ?? 0) > 0
    const hasFluid = (spec.scene.fluid_regions?.length ?? 0) > 0
    if (!hasFields && !hasFluid) return 1 / 60

    let shortest = Infinity

    // A floating body is a mass on a spring whose stiffness is the fluid it
    // displaces: push it down by dy and it displaces rho*A*dy more, so
    // k = rho*A*g and it bobs at 2*pi*sqrt(m/k). That period is short for a
    // light body — a 30 kg block in a 0.49 m^2 footprint bobs every half
    // second — and at 1/60 the surface crossing is resolved so coarsely that
    // each bounce comes back higher than the last. On screen the block climbs
    // out of the pool and keeps climbing, which is the same class of fault as
    // the orbit that spiralled: a timestep sized for the renderer's default
    // rather than for the scene's own dynamics.
    for (const region of spec.scene.fluid_regions ?? []) {
      for (const body of spec.scene.bodies) {
        if (body.type !== 'dynamic' || !body.mass_kg) continue
        if (fluidReached(spec.scene, body.id) !== region) continue
        const [hx, , hz] = halfExtents(body.shape)
        const area =
          body.shape.kind === 'sphere' || body.shape.kind === 'cylinder'
            ? Math.PI * hx * hx
            : 4 * hx * hz
        const g = Math.hypot(spec.scene.gravity.x, spec.scene.gravity.y, spec.scene.gravity.z)
        const k = region.density * area * g
        if (k <= 0) continue
        shortest = Math.min(shortest, 2 * Math.PI * Math.sqrt(body.mass_kg / k))
      }
    }

    for (const body of spec.scene.bodies) {
      if (body.type !== 'dynamic') continue
      const field = fieldFor(spec.scene, body.id)
      if (!field || field.mu <= 0) continue
      const source = spec.scene.bodies.find((b) => b.id === field.source)
      if (!source) continue
      const r = Math.hypot(
        body.position.x - source.position.x,
        body.position.y - source.position.y,
        body.position.z - source.position.z,
      )
      if (r <= 0) continue
      // Circular period at the starting radius: within a factor of about two
      // of the true period for any orbit worth showing, and it needs no
      // velocity, so it is defined even for a spec whose launch speed is
      // nonsense.
      shortest = Math.min(shortest, 2 * Math.PI * Math.sqrt((r * r * r) / field.mu))
    }
    if (!Number.isFinite(shortest)) return 1 / 240

    // Orbits are integrated here in double precision and hold their shape at
    // 2 000 steps; a floating body is left to Rapier, whose float32 arithmetic
    // and contact solver need less resolution than an orbit but more than the
    // default. 200 steps per bob is where the measured peak height stops
    // changing.
    const perCycle = hasFields ? STEPS_PER_ORBIT : STEPS_PER_BOB
    return Math.min(MAX_FIELD_TIMESTEP, Math.max(MIN_FIELD_TIMESTEP, shortest / perCycle))
  }, [spec.scene])
  const cameraPosition = useMemo(() => vec3(camera.position), [camera.position])
  // three.js clips at 1000 m by default; a route of a few kilometres seen in
  // perspective needs the far plane well past the camera's distance.
  const cameraFar = useMemo(() => Math.max(1000, 4 * Math.hypot(
    camera.position.x - camera.target.x,
    camera.position.y - camera.target.y,
    camera.position.z - camera.target.z,
  )), [camera.position, camera.target])
  // A true-scale view from above or the side; see `PlanView.tsx`.
  const plan = camera.view === 'top' || camera.view === 'side' ? camera.view : null
  const frame = useMemo(() => (plan ? planFrame(spec.scene, plan) : null), [plan, spec.scene])
  const cameraTarget = useMemo(
    () => new THREE.Vector3(camera.target.x, camera.target.y, camera.target.z),
    [camera.target],
  )

  return (
    <div className="sim" style={{ '--sim-h': typeof height === 'number' ? `${height}px` : height } as React.CSSProperties}>
      <div className="sim-layout">
        {showControls && (
          <aside className="sim-side sim-controls">
            <ControlsPanel
              spec={spec}
              onChange={handleChange}
              onRelaunch={handleRelaunch}
              onReset={handleReset}
              showTrails={showTrails}
              onToggleTrails={setShowTrails}
              showVelocity={showVelocity}
              onToggleVelocity={setShowVelocity}
              showForce={showForce}
              onToggleForce={setShowForce}
              arrowsShown={arrowBodies.size}
              movingCount={movingIds.length}
              onAllArrows={setAllArrows}
              paused={paused}
              onTogglePause={() => setPaused((p) => !p)}
              speed={speed}
              onSpeed={setSpeed}
              hasCurvedPath={hasCurvedPath}
            />
          </aside>
        )}
        <div
          className="sim-canvas sim-canvas-hoverable"
          onPointerDown={handlePointerDown}
          onPointerUp={handlePointerUp}
        >
          <Canvas
            shadows
            orthographic={plan !== null}
            camera={plan ? { position: [0, 50, 0], zoom: 10 } : { position: cameraPosition, fov: camera.fov, far: cameraFar }}
            style={CANVAS_STYLE}
            // Fires when a click hits nothing in the scene — the natural way to
            // dismiss a pinned panel.
            onPointerMissed={handleMissed}
          >
            <Physics key={physicsKey} gravity={gravity} timeStep={timeStep} paused={finished || !warmedUp || paused || ended !== null || speed !== 1}>
              <PhysicsClock speed={speed} running={!finished && warmedUp && !paused && ended === null} />
              <RestWatch scene={spec.scene} registry={registry} store={readouts} onRest={endAtRest} />
              {spec.stop_after_s ? <TimeLimit stopAfter={spec.stop_after_s} onEnd={endAtTime} /> : null}
              <Kinematics scene={spec.scene} registry={registry} />
              <SceneGraph
                scene={spec.scene}
                registry={registry}
                onHover={setHoveredId}
                onHoverMove={handleHoverMove}
                onSelect={handleSelect}
              />
              <TooltipSampler
                spec={spec}
                registry={registry}
                hoveredId={shownId}
                container={tooltipRef}
              />
              <Trails
                scene={spec.scene}
                registry={registry}
                visible={showTrails}
                onCurvedPath={noteCurvedPath}
              />
              <Vectors
                scene={spec.scene}
                registry={registry}
                bodies={arrowBodies}
                showVelocity={showVelocity}
                showForce={showForce}
                labels={arrowLabelsRef}
                stopAfter={spec.stop_after_s ?? null}
              />
              <SeeThrough scene={spec.scene} />
              <ReadoutSampler spec={spec} registry={registry} onSample={readouts.emit} ended={ended?.t ?? null} />
              <EscapeWatch scene={spec.scene} registry={registry} onEscape={handleEscape} />
            </Physics>

            <ambientLight intensity={0.45} />
            <directionalLight position={LIGHT_POSITION} intensity={1.1} castShadow />
            {/* Zoom goes where the pointer is, except while following a body:
                there the follower resets the target every frame, and zoom goes
                toward the body instead. */}
            <OrbitControls
              makeDefault
              target={cameraTarget}
              zoomToCursor={followId === null}
              // A plan view stays a plan: pan and zoom, but no turning out of it.
              enableRotate={plan === null}
            />
            {plan && frame && <PlanCamera view={plan} frame={frame} resetKey={generation} />}
            {plan && (
              <PlanKeepInView
                view={plan}
                scene={spec.scene}
                registry={registry}
                disabled={followId !== null}
                resetKey={generation}
              />
            )}
            {plan && frame && <PlanGrid view={plan} frame={frame} />}
            <CameraFollow registry={registry} followId={followId} />
          </Canvas>
          <div ref={arrowLabelsRef} className="sim-arrow-labels" aria-hidden="true" />
          {(showVelocity || showForce) && movingIds.length > 0 && (
            <ArrowLegend
              velocity={showVelocity}
              net={showForce && arrowKinds.net}
              applied={showForce && arrowKinds.applied}
              friction={showForce && arrowKinds.friction}
            />
          )}
          {plan && frame && (
            <div className="sim-plan-scale">
              {plan === 'top' ? 'Seen from above, north up' : 'Seen from the side'} · grid {frame.step} m
            </div>
          )}
          {ended !== null && (
            <div className="sim-rest" role="status">
              {ended.reason === 'rest' ? 'At rest from' : 'Run ended at'} t = {ended.t.toFixed(2)} s · Relaunch to run again
            </div>
          )}
          <BodyBar
            scene={spec.scene}
            selectedId={pinnedId}
            followId={followId}
            onSelect={handleBarSelect}
            onFollow={setFollowId}
            arrowBodies={arrowBodies}
            onToggleArrows={toggleArrows}
          />
          <BodyTooltip
            scene={spec.scene}
            hoveredId={shownId}
            pinned={pinnedId !== null}
            onUnpin={() => setPinnedId(null)}
            innerRef={tooltipRef}
          />
        </div>

        {showReadouts && (
          <aside className="sim-side sim-values">
            <ReadoutPanelConnected store={readouts} predictions={predictions} />
          </aside>
        )}
      </div>
      {showControls && <Plots store={readouts} labels={plotLabels} units={plotUnits} period={plotPeriod} />}
    </div>
  )
}

export type Speed = 1 | 0.5 | 0.25

/** Above this many moving bodies, arrows start hidden. */
const FEW_BODIES = 3

function defaultArrowBodies(spec: SimulationSpec): Set<string> {
  const moving = spec.scene.bodies.filter(isMoving).map((b) => b.id)
  return new Set(moving.length <= FEW_BODIES ? moving : [])
}

/**
 * Steps per orbit for a scene driven by force fields.
 *
 * Measured, not guessed — and far cheaper than it used to be. While orbits
 * were integrated by Rapier in float32 this had to be 20 000 just to keep the
 * drift under 6% over a hundred orbits, because the error was precision rather
 * than truncation and refining the step barely helped. `AppliedForces` now
 * integrates them in double precision instead, where 2 000 steps per orbit
 * holds the radius to 0.1% over the same span. Ten times the accuracy at a
 * tenth of the cost.
 */
const STEPS_PER_ORBIT = 2000
/**
 * Steps per bob for a scene with a fluid.
 *
 * Measured on the buoyancy reference with its lightest reachable block: at 60
 * steps per bob the peak height grows run after run, at 200 it has converged
 * to within 1% of what 960 gives.
 */
const STEPS_PER_BOB = 200

/** Floor on the step: past this the frame budget goes before the accuracy does. */
const MIN_FIELD_TIMESTEP = 1 / 2000
/** Ceiling: a field scene never runs coarser than this, however slow its orbit. */
const MAX_FIELD_TIMESTEP = 1 / 120

/** How far the pointer may travel between press and release and still count as
 *  a click rather than a camera drag. */
const CLICK_SLOP_PX = 5

/** A run shorter than this counts as failing rather than looping. */
const MIN_STABLE_RUN_S = 1.5
/** Consecutive quick failures before the scene is left alone. */
const MAX_QUICK_ESCAPES = 3

const CANVAS_STYLE = { background: '#dfeaf4' }
const LIGHT_POSITION: [number, number, number] = [8, 14, 6]

/** Where a panel pinned from the body bar opens, inside the canvas. */
const TOOLTIP_UNDER_BAR = { left: 12, top: 46 }

/**
 * What the arrows are, beside the canvas, as the bodies are named along its
 * top: each kind with its colour and shape, listed only where the scene draws
 * it, and how their lengths read.
 */
function ArrowLegend({
  velocity,
  net,
  applied,
  friction,
}: {
  velocity: boolean
  net: boolean
  applied: boolean
  friction: boolean
}) {
  const rows: { key: string; label: string; color: string; thin?: boolean }[] = []
  if (velocity) rows.push({ key: 'velocity', label: 'Velocity', color: ARROW_COLORS.velocity, thin: true })
  if (net) rows.push({ key: 'net', label: 'Net force', color: ARROW_COLORS.net })
  if (applied) rows.push({ key: 'applied', label: 'Applied force', color: ARROW_COLORS.applied })
  if (friction) rows.push({ key: 'friction', label: 'Friction', color: ARROW_COLORS.friction })
  if (rows.length === 0) return null
  return (
    <div className="sim-arrow-legend" aria-label="What the arrows show">
      {rows.map((r) => (
        <div key={r.key} className="sim-arrow-legend-row">
          <svg width="26" height="10" viewBox="0 0 26 10" aria-hidden="true">
            {r.thin ? (
              <line x1="1" y1="5" x2="19" y2="5" stroke={r.color} strokeWidth="1.5" />
            ) : (
              <rect x="1" y="3" width="18" height="4" fill={r.color} />
            )}
            <path d="M18 0 L26 5 L18 10 Z" fill={r.color} />
          </svg>
          {r.label}
        </div>
      ))}
      <p>Length shows the size. Values at the tips.</p>
    </div>
  )
}
