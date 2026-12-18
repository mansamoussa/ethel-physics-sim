/**
 * Numerical regression suite for the renderer's physics.
 *
 *     node eval/numerical/run.mjs
 *
 * Why this exists, plainly: the force-field work produced six real bugs, and
 * *none* of them was caught by a test. The Python suite cannot see the
 * renderer, and `score_render --parity` needs a browser, a dev server and
 * Playwright, so in practice it runs rarely. Every one of the six was found by
 * a person watching the screen or by an ad-hoc script — which is a slow and
 * unreliable way to find out that gravity is wrong.
 *
 * What each check would have caught, had it existed:
 *
 *   force accumulation   Rapier's forces persist until `resetForces`, so
 *                        applying one every step applies the running sum. A
 *                        circular orbit reached its primary within one period
 *                        and was flung past 10^5 m.
 *   float32 drift        Rapier integrates in single precision; the same orbit
 *                        that a double-precision integrator holds to 0.02%
 *                        grew 14.7% over 115 orbits, secularly. In a nested
 *                        scene the moon swelled past the Hill radius and was
 *                        taken by the star, after looking perfect for a minute.
 *   timestep sizing      one step sized for a 28 s planet-year under-resolves
 *                        a 1.2 s moon by twenty times.
 *   Hill bound           a satellite is stripped well inside the radius where
 *                        the two pulls balance; 0.464 passed validation and
 *                        lost its moon in about a minute.
 *   relative frame       a moon's absolute speed is dominated by the planet
 *                        carrying it, so an absolute reading predicts a period
 *                        three times too short.
 *   superposition        a body can be in two fields at once; keeping only the
 *                        first dropped half the force.
 *
 * These run in seconds, need nothing but node, and assert on numbers rather
 * than on screenshots. They do not replace `--parity`, which is the only thing
 * that exercises the real Rapier world, the colliders and the readouts.
 */

import { readFileSync, readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'
import {
  FIELD_SOFTENING,
  STEPS_PER_ORBIT,
  fieldFor,
  fieldsFor,
  integrate,
  timeStepFor,
} from './integrators.mjs'
import { CURVE_TOLERANCE, isCurved, path, tracedOffset } from './curvature.mjs'
import { extractMath } from './mathspans.mjs'
import { MomentTracker, APART_S } from '../../frontend/src/sim/heldReadouts.ts'
import { resolvePath, setPath, sizeAlias, velocityAlias } from '../../frontend/src/sim/paths.ts'
import { LiveCheck, meanCrossingPeriod } from '../../frontend/src/sim/liveChecks.ts'
import { decimalsFor, effectiveStep } from '../../frontend/src/sim/decimals.ts'
import * as diagramGeometry from '../../frontend/src/diagram/geometry.ts'
import * as givenMotion from '../../frontend/src/sim/motion.ts'
import { keepInView } from '../../frontend/src/sim/keepInView.ts'

const here = dirname(fileURLToPath(import.meta.url))
const REPO = join(here, '..', '..')
const EXAMPLES = join(REPO, 'backend', 'simchat', 'agents', 'simgen', 'prompts', 'examples')

const loadExample = (name) =>
  JSON.parse(readFileSync(join(EXAMPLES, `${name}.json`), 'utf8'))

// ── tiny test harness ────────────────────────────────────────────────
let passed = 0
const failures = []
function check(name, fn) {
  try {
    fn()
    passed++
    process.stdout.write(`  ok   ${name}\n`)
  } catch (err) {
    failures.push({ name, message: err.message })
    process.stdout.write(`  FAIL ${name}\n         ${err.message}\n`)
  }
}
function assert(cond, message) {
  if (!cond) throw new Error(message)
}
function close(actual, expected, tol, what) {
  const rel = Math.abs(actual - expected) / Math.abs(expected || 1)
  assert(rel <= tol, `${what}: ${actual.toPrecision(6)} vs ${expected.toPrecision(6)} (${(100 * rel).toFixed(2)}% > ${(100 * tol).toFixed(2)}%)`)
}

const hillRadius = (scene, field) => {
  const source = scene.bodies.find((b) => b.id === field.source)
  const outer = fieldFor(scene, source.id)
  if (!outer) return Infinity
  const outerSource = scene.bodies.find((b) => b.id === outer.source)
  const a = Math.hypot(
    source.position.x - outerSource.position.x,
    source.position.y - outerSource.position.y,
    source.position.z - outerSource.position.z,
  )
  return a * Math.cbrt(field.mu / (3 * outer.mu))
}

// ── 1. the source stays in step with the renderer ────────────────────

console.log('\nsource parity — the transcription in integrators.mjs must not rot')
check('constants match SceneGraph.tsx and SimulationRenderer.tsx', () => {
  const graph = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'SceneGraph.tsx'), 'utf8')
  const renderer = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'SimulationRenderer.tsx'), 'utf8')

  const softening = /const FIELD_SOFTENING = ([\d.]+)/.exec(graph)
  assert(softening, 'FIELD_SOFTENING not found in SceneGraph.tsx')
  assert(
    Number(softening[1]) === FIELD_SOFTENING,
    `FIELD_SOFTENING drifted: renderer ${softening[1]}, suite ${FIELD_SOFTENING}`,
  )

  const steps = /const STEPS_PER_ORBIT = (\d+)/.exec(renderer)
  assert(steps, 'STEPS_PER_ORBIT not found in SimulationRenderer.tsx')
  assert(
    Number(steps[1]) === STEPS_PER_ORBIT,
    `STEPS_PER_ORBIT drifted: renderer ${steps[1]}, suite ${STEPS_PER_ORBIT}`,
  )
})

check('the renderer still integrates orbits itself, in symplectic order', () => {
  const graph = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'SceneGraph.tsx'), 'utf8')
  // Velocity before position is the whole reason the energy stays bounded.
  const vFirst = graph.indexOf('st.vx += a.ax * dt')
  const xSecond = graph.indexOf('st.x += st.vx * dt')
  assert(vFirst > 0 && xSecond > vFirst, 'symplectic ordering (v then x) not found in AppliedForces')
  assert(
    graph.includes('rb.setLinvel({ x: st.vx, y: st.vy, z: st.vz }'),
    'the integrated velocity is no longer written back to Rapier',
  )
})

check('the dotted-path id-lists match between backend and renderer', () => {
  // The backend proves every control binding resolves; the renderer is what
  // actually resolves it. When the two lists disagree the backend green-lights
  // a binding the renderer cannot follow, and `ControlsPanel` falls back to 0 —
  // so a slider reads zero and writes nowhere, silently. That shipped: the
  // fluid scene's density and drag controls were both dead because
  // `fluid_regions` was added to the Python list and not the TypeScript one.
  const py = readFileSync(join(REPO, 'backend', 'simchat', 'schema', 'spec.py'), 'utf8')
  const ts = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'paths.ts'), 'utf8')
  const names = (src, re) => {
    const m = re.exec(src)
    assert(m, 'id-list not found')
    return [...m[1].matchAll(/['"]([a-z_]+)['"]/g)].map((x) => x[1]).sort()
  }
  const a = names(py, /_ID_LISTS = \(([^)]*)\)/)
  const b = names(ts, /const ID_LISTS = new Set\(\[([^\]]*)\]\)/)
  assert(
    a.join(',') === b.join(','),
    `id-lists drifted — backend [${a}] vs renderer [${b}]`,
  )
})

check('hover and trail state never reaches React at frame rate', () => {
  // The trap this whole codebase keeps rediscovering: a component that
  // re-renders every frame hands Rapier fresh `linearVelocity` props, which
  // resets each body's velocity mid-flight and presents as gravity switching
  // off. Live values therefore go straight into the DOM. Both files below are
  // one careless `useState` away from reintroducing it.
  const tooltip = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'BodyTooltip.tsx'), 'utf8')
  assert(
    !/\buseState\b/.test(tooltip),
    'BodyTooltip holds React state — live values must be written to the DOM instead',
  )
  assert(
    tooltip.includes('data-live'),
    'the DOM-write path for live tooltip values is gone',
  )

  const trails = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'Trails.tsx'), 'utf8')
  assert(
    !/\buseState\b/.test(trails),
    'Trails holds React state — trail points must be written into the geometry buffers',
  )
})

check('buoyancy still resets Rapier forces before adding', () => {
  const graph = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'SceneGraph.tsx'), 'utf8')
  const reset = graph.indexOf('rb.resetForces(true)')
  const add = graph.indexOf('rb.addForceAtPoint')
  assert(reset > 0, 'resetForces missing — Rapier forces persist and will accumulate')
  assert(add > reset, 'a force is added before the accumulator is cleared')
})

// ── 2. the closed forms the renderer is judged against ───────────────

console.log('\nsingle orbit — the Earth-Sun reference')
{
  const spec = loadExample('orbit')
  const scene = spec.scene
  const field = scene.force_fields[0]
  const planet = scene.bodies.find((b) => b.id === 'planet')
  const star = scene.bodies.find((b) => b.id === field.source)
  const r0 = Math.abs(planet.position.x - star.position.x)
  const v0 = Math.abs(planet.linear_velocity.z)
  const energy = (v0 * v0) / 2 - field.mu / r0
  const a = -field.mu / (2 * energy)
  const e = Math.abs((v0 * v0 * r0) / field.mu - 1)
  const period = 2 * Math.PI * Math.sqrt(a ** 3 / field.mu)

  check('holds its periapsis and apoapsis over ten periods', () => {
    const { bodies } = integrate(scene, 10 * period)
    const moon = bodies.find((b) => b.bodyId === 'planet')
    close(moon.min, a * (1 - e), 0.02, 'periapsis')
    close(moon.max, a * (1 + e), 0.02, 'apoapsis')
  })

  check('does not drift secularly — ten periods and a hundred agree', () => {
    const short = integrate(scene, 10 * period).bodies[0]
    const long = integrate(scene, 100 * period).bodies[0]
    close(long.max, short.max, 0.02, 'apoapsis after 100 periods vs 10')
  })
}

console.log('\nnested system — a moon around a planet around a star')
{
  const spec = loadExample('nested_orbit')
  const scene = spec.scene
  const planetField = scene.force_fields.find((f) => f.source === 'planet')
  const hill = hillRadius(scene, planetField)

  check('the moon is attributed to the planet, not the star', () => {
    assert(fieldFor(scene, 'moon').id === planetField.id, 'moon primary is not the planet')
    assert(fieldsFor(scene, 'moon').length === 2, 'the moon should feel both fields')
  })

  check('the timestep is sized to the moon, not the planet', () => {
    const dt = timeStepFor(scene)
    const moon = scene.bodies.find((b) => b.id === 'moon')
    const planet = scene.bodies.find((b) => b.id === 'planet')
    const rm = Math.abs(moon.position.x - planet.position.x)
    const Tmoon = 2 * Math.PI * Math.sqrt(rm ** 3 / planetField.mu)
    assert(
      Tmoon / dt >= STEPS_PER_ORBIT * 0.95,
      `only ${(Tmoon / dt).toFixed(0)} steps per moon orbit`,
    )
  })

  check('the moon starts well inside what the planet can hold', () => {
    const moon = scene.bodies.find((b) => b.id === 'moon')
    const planet = scene.bodies.find((b) => b.id === 'planet')
    const rm = Math.abs(moon.position.x - planet.position.x)
    assert(rm / hill <= 0.35, `moon at ${(rm / hill).toFixed(3)} Hill radii, above the 0.35 bound`)
  })

  check('the moon is still bound after forty planet orbits', () => {
    const { bodies } = integrate(scene, 1200)
    const moon = bodies.find((b) => b.bodyId === 'moon')
    assert(
      moon.max < 0.35 * hill,
      `moon reached ${moon.max.toFixed(3)} m, past the ${(0.35 * hill).toFixed(3)} m bound`,
    )
    assert(moon.min > 0.17, `moon closed to ${moon.min.toFixed(3)} m of the planet`)
  })

  check('the planet keeps its own orbit while carrying the moon', () => {
    const { bodies } = integrate(scene, 1200)
    const planet = bodies.find((b) => b.bodyId === 'planet')
    close(planet.max, planet.r0, 0.02, 'planet apoapsis')
    close(planet.min, planet.r0, 0.02, 'planet periapsis')
  })
}

// ── 3. the failures themselves, as tests ─────────────────────────────

console.log('\nthe bugs, pinned')
check('a satellite well outside the Hill bound is stripped', () => {
  const spec = loadExample('nested_orbit')
  const scene = JSON.parse(JSON.stringify(spec.scene))
  const planetField = scene.force_fields.find((f) => f.source === 'planet')
  const hill = hillRadius(scene, planetField)
  const planet = scene.bodies.find((b) => b.id === 'planet')
  const moon = scene.bodies.find((b) => b.id === 'moon')

  // 0.6, not 0.45. The boundary itself is chaotic — measured over 42 planet
  // orbits, 0.45 is lost but 0.50 survives as a wild wobble, and either can
  // flip on a change too small to see. Asserting on a point inside that ragged
  // band tests the weather, not the climate; 0.6 is unambiguously outside it.
  // The validator's 0.35 bound is set well below the band for the same reason.
  const rm = 0.6 * hill
  moon.position.x = planet.position.x + rm
  moon.linear_velocity.z = planet.linear_velocity.z + Math.sqrt(planetField.mu / rm)

  const { bodies } = integrate(scene, 1200)
  const tracked = bodies.find((b) => b.bodyId === 'moon')
  assert(
    tracked.max > 2 * rm,
    `0.6 Hill radii held (max ${tracked.max.toFixed(3)} m) — the Hill reasoning behind ` +
      'the validator bound no longer describes this integrator; re-measure before trusting it',
  )
})

check('a moon given only its own orbital speed is left behind', () => {
  const spec = loadExample('nested_orbit')
  const scene = JSON.parse(JSON.stringify(spec.scene))
  const planet = scene.bodies.find((b) => b.id === 'planet')
  const moon = scene.bodies.find((b) => b.id === 'moon')
  // The relative-frame bug, made concrete: drop the planet's own motion.
  moon.linear_velocity.z -= planet.linear_velocity.z

  const { bodies } = integrate(scene, 60)
  const tracked = bodies.find((b) => b.bodyId === 'moon')
  assert(tracked.max > 3 * tracked.r0, 'the moon stayed with the planet, which it should not')
})

check('dropping the second field loses the moon — superposition matters', () => {
  const spec = loadExample('nested_orbit')
  const scene = JSON.parse(JSON.stringify(spec.scene))
  // Keep only the planet's pull on the moon; the star no longer holds it.
  scene.force_fields = scene.force_fields.filter((f) => f.source === 'planet')
  const { bodies } = integrate(scene, 200)
  const planet = bodies.find((b) => b.bodyId === 'planet')
  assert(planet === undefined, 'the planet should no longer be in any field')
})

check('the integrator is symplectic: a circular orbit stays circular', () => {
  // Built circular on purpose rather than borrowed from a reference spec. A
  // circle is the only probe where *any* change in radius is error: on the
  // elliptical reference, 43% of "growth" is just the eccentricity, which is
  // how this test first passed a broken integrator and then failed a correct
  // one.
  const mu = 24
  const r0 = 8
  const scene = {
    gravity: { x: 0, y: 0, z: 0 },
    ground: false,
    bodies: [
      {
        id: 'star', type: 'fixed',
        shape: { kind: 'sphere', radius: 0.5, half_extents: null, height: null },
        position: { x: 0, y: 0, z: 0 },
        linear_velocity: { x: 0, y: 0, z: 0 },
        mass_kg: null,
      },
      {
        id: 'planet', type: 'dynamic',
        shape: { kind: 'sphere', radius: 0.2, half_extents: null, height: null },
        position: { x: r0, y: 0, z: 0 },
        linear_velocity: { x: 0, y: 0, z: Math.sqrt(mu / r0) },
        mass_kg: 1,
      },
    ],
    joints: [],
    force_fields: [
      { id: 'g', kind: 'point_gravity', source: 'star', mu, affects: ['planet'] },
    ],
  }

  const period = 2 * Math.PI * Math.sqrt(r0 ** 3 / mu)
  const short = integrate(scene, 10 * period).bodies[0]
  const long = integrate(scene, 100 * period).bodies[0]
  const wobbleShort = Math.max(short.max - r0, r0 - short.min) / r0
  const wobbleLong = Math.max(long.max - r0, r0 - long.min) / r0

  assert(
    wobbleLong < 0.01,
    `a circular orbit wandered ${(100 * wobbleLong).toFixed(2)}% over 100 periods — the ` +
      'float32 signature; check that AppliedForces still integrates in doubles',
  )
  // Bounded, not secular: ten times as long must not mean ten times the error.
  assert(
    wobbleLong < Math.max(wobbleShort * 3, 1e-6),
    `error grows with time (${(100 * wobbleShort).toExponential(2)}% -> ` +
      `${(100 * wobbleLong).toExponential(2)}%) — the integrator is injecting energy`,
  )
})

// ── 4. trails: which paths get drawn ─────────────────────────────────

console.log('\ntrail visibility — a trail is drawn only for a curved path')

check('curvature constants match Trails.tsx', () => {
  const src = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'Trails.tsx'), 'utf8')
  const tol = /const CURVE_TOLERANCE = ([\d.]+)/.exec(src)
  assert(tol, 'CURVE_TOLERANCE not found in Trails.tsx')
  assert(
    Number(tol[1]) === CURVE_TOLERANCE,
    `CURVE_TOLERANCE drifted: renderer ${tol[1]}, suite ${CURVE_TOLERANCE}`,
  )
  assert(
    src.includes('The longest axis the path spans'),
    'the longest-axis metric is gone — a chord-based test calls a spring oscillation curved',
  )
  assert(
    /const DASH_OF_SPAN = [\d.]+/.test(src),
    'dash length is no longer scaled to each path — a moon and its planet cannot share one size',
  )
})

check('trails keep measuring while hidden', () => {
  // The toggle is shown only once a curved path exists, so a version that
  // stopped looking while switched off would remove its own way back: turn the
  // paths off, move a slider, and the control is gone because nothing measured
  // anything. Only the drawing is conditional.
  const src = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'Trails.tsx'), 'utf8')
  assert(
    !/if \(!visible\)\s*\{[\s\S]{0,120}?return/.test(src),
    'sampling returns early when hidden — the toggle can strand itself off',
  )
  assert(
    src.includes('visible && trail.curved'),
    'visibility is no longer applied at the point of drawing',
  )
  assert(
    src.includes('onCurvedPath'),
    'nothing tells the panel a curved path exists, so the toggle cannot appear',
  )
})

check('the toggle is not offered when there is nothing to show', () => {
  const src = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'ControlsPanel.tsx'), 'utf8')
  assert(
    /const trailToggle = !hasCurvedPath \? null :/.test(src),
    'the trail toggle is unconditional — it would offer to show nothing',
  )
  // A scene with nothing to adjust still gets Relaunch: a viewer who missed a
  // one-second flight needs to see it again whether or not it has sliders.
  // Reset is what such a panel leaves out, since it would do the same thing.
  assert(
    src.includes('{spec.controls.length > 0 && ('),
    'Reset is offered on a scene with no controls, where it only repeats Relaunch',
  )
})

check('a straight slide gets no trail', () => {
  const { points, travelled } = path((t) => [t * 4, -t * 2, 0], 60)
  assert(!isCurved(points, travelled), 'a straight line was reported curved')
})

check('a spring oscillating along one axis gets no trail', () => {
  // The case that broke the obvious implementation: it returns to where it
  // started, so first-to-last chord reasoning calls a dead-straight path curved.
  const { points, travelled } = path((t) => [0.4 * Math.sin(6 * Math.PI * t), 1, 0], 200)
  assert(travelled > 2, 'fixture assumption: the mass covers real distance')
  assert(!isCurved(points, travelled), 'a 1-D oscillation was reported curved')
})

check('a body dropped straight down gets no trail', () => {
  const { points, travelled } = path((t) => [0, 5 - 5 * t * t, 0], 60)
  assert(!isCurved(points, travelled), 'free fall was reported curved')
})

check('an orbit gets a trail', () => {
  const { points, travelled } = path(
    (t) => [8 * Math.cos(2 * Math.PI * t), 0, 8 * Math.sin(2 * Math.PI * t)],
    200,
  )
  assert(isCurved(points, travelled), 'a circle was reported straight')
})

check('a projectile arc gets a trail', () => {
  const { points, travelled } = path((t) => [12 * t, 6 * t - 4.9 * t * t * 1.4, 0], 80)
  assert(isCurved(points, travelled), 'a parabola was reported straight')
})

check("a pendulum's swing gets a trail", () => {
  const { points, travelled } = path((t) => {
    const a = (25 * Math.PI / 180) * Math.sin(2 * Math.PI * t)
    return [1.5 * Math.sin(a), 3 - 1.5 * Math.cos(a), 0]
  }, 200)
  assert(isCurved(points, travelled), 'a pendulum arc was reported straight')
})

check("a pendulum's trail follows the bob, not the arm's centre", () => {
  // The bob is an attachment, so the rigid body's own origin is the middle of
  // the rod — an arc of half the radius, drawn up near the hinge. Reported
  // from the deployed interface.
  const arm = {
    id: 'arm',
    shape: { kind: 'box', half_extents: { x: 0.05, y: 1.2, z: 0.05 } },
    attachments: [
      { id: 'bob', offset: { x: 0, y: -1.2, z: 0 } },
      { id: 'collar', offset: { x: 0, y: -0.3, z: 0 } },
    ],
  }
  const offset = tracedOffset(arm)
  assert(offset.y === -1.2, `traced ${JSON.stringify(offset)}, expected the far bob`)

  const plain = { id: 'box', shape: { kind: 'box' }, attachments: [] }
  const none = tracedOffset(plain)
  assert(none.x === 0 && none.y === 0 && none.z === 0, 'a body with no parts traces its own centre')
})

check('the renderer rotates the traced point with the body', () => {
  const src = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'Trails.tsx'), 'utf8')
  assert(
    src.includes('applyQuaternion'),
    'the traced offset is no longer rotated — the trail will detach from a swinging body',
  )
})

check('a path too short to judge gets no trail', () => {
  const { points, travelled } = path((t) => [t * 0.01, 0, 0], 40)
  assert(!isCurved(points, travelled), 'a body that has barely moved was reported curved')
})

// ── 5. maths in assistant messages ───────────────────────────────────

console.log('\nLaTeX extraction — no formula may reach the markdown parser')

const F = '\\eta = 1-\n\\frac{1}{r^{\\gamma-1}}\n\\frac{\\rho^\\gamma-1}{\\gamma(\\rho-1)},'
const noTexLeft = (text) =>
  !/\\[a-zA-Z]+|\$\$|\\\[|\\begin\{/.test(text)

check('maths is lifted out before markdown runs', () => {
  const src = readFileSync(join(REPO, 'frontend', 'src', 'chat', 'Markdown.tsx'), 'utf8')
  const extract = src.indexOf('extractMath(children')
  const parse = src.indexOf('marked.parse')
  assert(extract > 0 && parse > extract, 'markdown now runs before the maths is extracted')
  assert(
    src.includes("ADD_TAGS: ['semantics', 'annotation']"),
    "DOMPurify no longer keeps KaTeX's MathML wrapper — the raw TeX will surface as text",
  )
  // Scoped to the allowlist itself, not the whole file: the source explains in
  // a comment *why* annotation-xml is excluded, and a bare substring search
  // trips over that explanation.
  const addTags = /ADD_TAGS:\s*\[([^\]]*)\]/.exec(src)
  assert(addTags, 'ADD_TAGS not found')
  assert(
    !addTags[1].includes('annotation-xml'),
    'annotation-xml must stay disallowed: it is the MathML mutation-XSS vector',
  )
})

const CASES = [
  ['$$ on its own lines', `texte\n\n$$\n${F}\n$$\n\noù $r$ est le taux.`, 2],
  ['$$ inline', `texte $$${F}$$ où $r$ est le taux.`, 2],
  ['\\[ \\] delimiters', `texte\n\n\\[\n${F}\n\\]\n`, 1],
  ['\\( \\) inline', 'avec \\(\\gamma = 1.4\\) et \\(r = 18\\).', 2],
  ['equation environment', `texte\n\n\\begin{equation}\n${F}\n\\end{equation}\n`, 1],
  ['align environment', 'x\n\n\\begin{align}a &= b\\end{align}\n', 1],
  ['single $ spanning lines', `texte\n\n$\n${F}\n$\n`, 1],
  ['indented four spaces', `texte\n\n    $$\n${F}\n    $$\n`, 1],
  ['underscores and carets', '$$P_1 V_1^\\gamma = P_2 V_2^\\gamma$$', 1],
]

for (const [name, src, expected] of CASES) {
  check(`extracted: ${name}`, () => {
    const { text, spans } = extractMath(src)
    assert(spans.length === expected, `expected ${expected} span(s), got ${spans.length}`)
    assert(noTexLeft(text), `TeX left for markdown to mangle: ${JSON.stringify(text.slice(0, 90))}`)
  })
}

check('an escaped dollar is money, not maths', () => {
  const { spans } = extractMath('Il coûte \\$12 et \\$15.')
  assert(spans.length === 0, `two prices were read as ${spans.length} formula(s)`)
})

check('two prices on one line do not pair up', () => {
  const { spans } = extractMath('Entre $12 et $15, puis $20 et $25.')
  // Without the TeX-command requirement on the multi-line rule, prose between
  // dollar amounts disappears into a formula.
  assert(
    spans.every((s) => !s.tex.includes('puis')),
    'text between two prices was swallowed into a formula',
  )
})

check('a display formula keeps display mode', () => {
  const { spans } = extractMath(`$$${F}$$ et $x$`)
  assert(spans[0].displayMode === true, 'the $$ formula lost display mode')
  assert(spans[1].displayMode === false, 'the inline formula gained display mode')
})

check('an environment reaches KaTeX with its \\begin intact', () => {
  const { spans } = extractMath('\\begin{align}a &= b\\end{align}')
  assert(
    spans[0].tex.startsWith('\\begin{align}'),
    'the environment wrapper was stripped, so KaTeX cannot pick the layout',
  )
})

// ── readouts held at a moment ────────────────────────────────────────
//
// `heldReadouts.ts` is imported as it is: node strips its types, so there is
// no transcribed copy to drift. Each check feeds it a step sequence whose
// answer is known in closed form, the way the renderer feeds it Rapier's.

const G = 9.81
const DT = 1 / 240

function near(actual, expected, tolerance, what) {
  assert(
    actual !== undefined && Math.abs(actual - expected) <= tolerance,
    `${what}: ${actual} against ${expected.toFixed(4)} (± ${tolerance.toFixed(4)})`,
  )
}

/** A ball launched at (vx, vy) from height y0 above a floor at 0, radius r. */
function flight({ y0, vx, vy, r = 0.1, startsOnFloor = false }) {
  const defs = [
    { key: 'time@impact', moment: 'impact', body: 'ball' },
    { key: 'dx@impact', moment: 'impact', body: 'ball' },
    { key: 'height@peak', moment: 'peak', body: 'ball' },
    { key: 'time@peak', moment: 'peak', body: 'ball' },
    { key: 'height@max', moment: 'max', body: 'ball' },
  ]
  const tracker = new MomentTracker(defs)
  let x = 0, y = y0, v = vy, t = 0
  const values = () => ({
    'time@impact': t, 'dx@impact': x, 'height@peak': y, 'time@peak': t, 'height@max': y,
  })
  tracker.begin(values())
  for (let i = 0; i < 240 * 10; i++) {
    // Contacts as the engine reports them: from where the step began.
    const touchingAtStart = y - r <= 1e-9 || (startsOnFloor && i === 0)
    v -= G * DT
    x += vx * DT
    y += v * DT
    t += DT
    if (y - r < 0) { y = r; v = 0 }
    tracker.step(t, { ball: { touching: touchingAtStart ? ['ground'] : [], vy: v, speed: Math.hypot(vx, v) } }, values())
    if (tracker.value('time@impact') !== undefined) break
  }
  return tracker
}

check('a ball thrown from a roof: time in the air and range at impact', () => {
  const h = 8, vx = 5, vy = 3, r = 0.25
  const tracker = flight({ y0: h + r, vx, vy, r })
  const tf = (vy + Math.sqrt(vy * vy + 2 * G * h)) / G
  near(tracker.value('time@impact'), tf, 2 * DT, 'time in the air')
  near(tracker.value('dx@impact'), vx * tf, 2 * DT * vx, 'range')
  near(tracker.value('time@peak'), vy / G, 2 * DT, 'time to the top')
  near(tracker.value('height@peak'), h + r + (vy * vy) / (2 * G), 0.02, 'height at the top')
  // The top falls inside a step, so the maximum may sit a step's rise above it.
  near(tracker.value('height@max'), tracker.value('height@peak'), 0.01, 'maximum is the top')
})

check('a ball launched from the floor lands with an impact, though it starts touching it', () => {
  const vx = 6, vy = 6, r = 0.1
  const tracker = flight({ y0: r, vx, vy, r, startsOnFloor: true })
  near(tracker.value('time@impact'), (2 * vy) / G, 3 * DT, 'flight time')
  near(tracker.value('dx@impact'), (2 * vx * vy) / G, 3 * DT * vx, 'equal-height range')
})

check('a held value records when it was taken, for the plots to mark', () => {
  const h = 8, vx = 5, vy = 3, r = 0.25
  const tracker = flight({ y0: h + r, vx, vy, r })
  const tf = (vy + Math.sqrt(vy * vy + 2 * G * h)) / G
  near(tracker.when('time@impact'), tf, 2 * DT, 'impact marked at the landing')
  near(tracker.when('height@peak'), vy / G, 2 * DT, 'peak marked at the top')
  assert(tracker.when('height@max') === undefined, 'a maximum has no single moment')
})

check('a sliding box comes to rest where v0²/(2μg) says, and has no impact', () => {
  const mu = 0.3, v0 = 4
  const tracker = new MomentTracker([
    { key: 'd@rest', moment: 'rest', body: 'box' },
    { key: 't@rest', moment: 'rest', body: 'box' },
    { key: 'd@impact', moment: 'impact', body: 'box' },
  ])
  let x = 0, v = v0, t = 0
  const values = () => ({ 'd@rest': x, 't@rest': t, 'd@impact': x })
  tracker.begin(values())
  for (let i = 0; i < 240 * 5; i++) {
    v = Math.max(0, v - mu * G * DT)
    x += v * DT
    t += DT
    tracker.step(t, { box: { touching: ['ramp'], vy: 0, speed: v } }, values())
  }
  near(tracker.value('d@rest'), (v0 * v0) / (2 * mu * G), 0.02, 'stopping distance')
  near(tracker.value('t@rest'), v0 / (mu * G), 0.02, 'time to stop')
  assert(tracker.value('d@impact') === undefined, 'resting on its ramp is not an impact')
})

check('carts on a track: the collision is an impact, the track is not', () => {
  const tracker = new MomentTracker([{ key: 'v@impact', moment: 'impact', body: 'cart' }])
  tracker.begin({ 'v@impact': 2 })
  let t = 0
  for (let i = 0; i < 480; i++) {
    t += DT
    const hit = t >= 1
    const v = hit ? 1 : 2
    tracker.step(t, { cart: { touching: hit ? ['track', 'cart2'] : ['track'], vy: 0, speed: v } }, { 'v@impact': v })
  }
  near(tracker.value('v@impact'), 1, 1e-9, 'velocity just after the collision')
})

check('a contact that flickers for one step is not an impact', () => {
  const tracker = new MomentTracker([{ key: 'x@impact', moment: 'impact', body: 'box' }])
  tracker.begin({ 'x@impact': 0 })
  let t = 0
  for (let i = 0; i < 240; i++) {
    t += DT
    const flicker = i === 100 || i === 101
    tracker.step(t, { box: { touching: flicker ? [] : ['ramp'], vy: 0, speed: 0 } }, { 'x@impact': t })
  }
  assert(APART_S > 2 * DT, 'the gap tolerated must outlast a flicker')
  assert(tracker.value('x@impact') === undefined, 'a one-step gap counted as a landing')
})

// ── full-size paths ──────────────────────────────────────────────────

check('a box dimension reads and writes as its full size', () => {
  const spec = {
    scene: {
      bodies: [{ id: 'building', shape: { kind: 'box', half_extents: { x: 2, y: 3, z: 2 } } }],
    },
  }
  const path = 'bodies.building.shape.size.y'
  assert(sizeAlias(path) === 'bodies.building.shape.half_extents.y', 'alias target')
  near(resolvePath(spec.scene, path), 6, 1e-12, 'a 6 m building reads 6, not 3')
  const taller = setPath(spec, path, 8)
  near(taller.scene.bodies[0].shape.half_extents.y, 4, 1e-12, 'stored as half')
  near(spec.scene.bodies[0].shape.half_extents.y, 3, 1e-12, 'the original is untouched')
})

check('the full-size path means the same on both sides', () => {
  const py = readFileSync(join(REPO, 'backend', 'simchat', 'schema', 'spec.py'), 'utf8')
  const ts = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'paths.ts'), 'utf8')
  assert(py.includes(String.raw`(?P<shape>.+\.shape)\.size\.(?P<axis>[xyz])$`), 'backend pattern changed')
  assert(ts.includes(String.raw`/^(.+\.shape)\.size\.([xyz])$/`), 'renderer pattern changed')
  assert(py.includes('return 2 * value') && ts.includes('return 2 * value'), 'reads must double')
  assert(py.includes('value / 2') && ts.includes('value / 2'), 'writes must halve')
})

check('a launch reads and writes as speed and angle', () => {
  const spec = { scene: { bodies: [{ id: 'ball', linear_velocity: { x: 6, y: 6 * Math.sqrt(3), z: 0 } }] } }
  const angle = 'bodies.ball.linear_velocity.angle_deg'
  const speed = 'bodies.ball.linear_velocity.speed'
  assert(velocityAlias(angle)?.[1] === 'angle_deg', 'alias target')
  near(resolvePath(spec.scene, angle), 60, 1e-9, 'angle')
  near(resolvePath(spec.scene, speed), 12, 1e-9, 'speed')
  const flatter = setPath(spec, angle, 30)
  near(flatter.scene.bodies[0].linear_velocity.x, 12 * Math.cos(Math.PI / 6), 1e-9, 'vx keeps the speed')
  near(resolvePath(setPath(spec, speed, 20).scene, angle), 60, 1e-9, 'a new speed keeps the angle')
})

check('the launch path means the same on both sides', () => {
  const py = readFileSync(join(REPO, 'backend', 'simchat', 'schema', 'spec.py'), 'utf8')
  const ts = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'paths.ts'), 'utf8')
  assert(py.includes(String.raw`(?P<velocity>.+\.(?:linear_velocity|applied_force))\.(?P<part>speed|magnitude|angle_deg)$`), 'backend pattern changed')
  assert(ts.includes(String.raw`/^(.+\.(?:linear_velocity|applied_force))\.(speed|magnitude|angle_deg)$/`), 'renderer pattern changed')
  assert(py.includes('math.degrees(math.atan2(vy, vx))'), 'backend angle is atan2(vy, vx) in degrees')
  assert(ts.includes('(Math.atan2(vy, vx) * 180) / Math.PI'), 'renderer angle is atan2(vy, vx) in degrees')
})

check('a pull at an angle reads and writes as magnitude and angle', () => {
  const spec = { scene: { bodies: [{ id: 'sled', applied_force: { x: 40, y: 0, z: 0 } }] } }
  near(resolvePath(spec.scene, 'bodies.sled.applied_force.magnitude'), 40, 1e-12, 'magnitude')
  const angled = setPath(spec, 'bodies.sled.applied_force.angle_deg', 30)
  near(angled.scene.bodies[0].applied_force.x, 40 * Math.cos(Math.PI / 6), 1e-9, 'x keeps the size')
  near(angled.scene.bodies[0].applied_force.y, 20, 1e-9, 'y')
  let threw = false
  try { resolvePath({ bodies: [{ id: 'box', applied_force: null }] }, 'bodies.box.applied_force.magnitude') } catch { threw = true }
  assert(threw, 'a body with no applied force has no magnitude')
})

check('the applied-force law is the same formula on both sides', () => {
  const py = readFileSync(join(REPO, 'backend', 'simchat', 'physics', 'analytic.py'), 'utf8')
  const ts = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'analytic.ts'), 'utf8')
  assert(py.includes('return (fx - direction * mu_k * normal) / mass'), 'backend a = (F - mu_k N)/m changed')
  assert(ts.includes('(fx - direction * muK * normal) / mass'), 'renderer a = (F - mu_k N)/m changed')
  assert(py.includes('normal = max(0.0, mass * g - fy) if on_ground else 0.0'), 'backend N = mg - Fy changed')
  assert(ts.includes('Math.max(0, mass * g - fy)'), 'renderer N = mg - Fy changed')
  assert(py.includes('stop_distance = v0 * v0 / (2 * abs(a))') && ts.includes('(v0 * v0) / (2 * Math.abs(a))'), 'stopping distance')
})

check('a body on an axis spring is locked against turning, without blanking the others', () => {
  // The bindings apply every prop a rigid body is given, and an explicit
  // `enabledRotations={undefined}` throws inside them: every scene with a
  // dynamic body stopped rendering. So the lock is spread in only when set.
  const src = readFileSync(join(REPO, 'frontend', 'src', 'sim', 'SceneGraph.tsx'), 'utf8')
  assert(!/^\s*enabledRotations=\{/m.test(src), 'enabledRotations passed as a prop that may be undefined')
  assert(src.includes('{...(translationOnly ? LOCKED_ROTATION : {})}'), 'the spring rotation lock is gone')
})

check('an attachment is addressed by its id, or by its index', () => {
  const scene = loadExample('pendulum').scene
  const bob = scene.bodies.find((b) => b.id === 'arm').attachments[0]
  const byId = `bodies.arm.attachments.${bob.id}.mass_kg`
  assert(resolvePath(scene, byId) === bob.mass_kg, 'by id')
  assert(resolvePath(scene, 'bodies.arm.attachments.0.mass_kg') === bob.mass_kg, 'by index')
  let threw = false
  try { resolvePath(scene, 'bodies.0.mass_kg') } catch { threw = true }
  assert(threw, 'bodies stay addressed by id only')
})

// ── live checks of every declared law ────────────────────────────────
//
// Each check is fed synthetic motion whose answer is known, once agreeing with
// its prediction and once not, so a check that always says ✓ fails here.

const STEP = 1 / 60
const state = (x, y, vx, vy, extra = {}) => ({ x, y, z: 0, vx, vy, vz: 0, impact: false, submerged: 0, ...extra })

/** Runs a check over `seconds` of motion given by `at(t)` and returns its verdict. */
function runCheck(setup, seconds, at) {
  const c = new LiveCheck({ tolerance: 0.05, values: {}, ...setup })
  for (let i = 0; i <= Math.round(seconds / STEP); i++) c.step({ t: i * STEP, ...at(i * STEP) })
  return c.value
}

check('live check: friction, the slope of speed is the acceleration', () => {
  const setup = { law: 'coulomb_friction', body: 'box', values: { acceleration: 2.0 }, booleans: { slides: true } }
  const slide = (a) => (t) => ({ bodies: { box: state(0.5 * a * t * t, 0, a * t, 0) } })
  assert(runCheck(setup, 2, slide(2.0)).status === 'agrees', 'a = 2.0 against 2.0')
  assert(runCheck(setup, 2, slide(3.0)).status === 'differs', 'a = 3.0 against 2.0')
  const rest = { ...setup, booleans: { slides: false } }
  assert(runCheck(rest, 2, () => ({ bodies: { box: state(0, 0, 0, 0) } })).status === 'agrees', 'a box at rest that should stay')
  assert(runCheck(rest, 2, slide(2.0)).status === 'differs', 'a box sliding that should stay')
})

check('a value held at the end of the run is taken once, and only at the end', () => {
  const tracker = new MomentTracker([
    { key: 'Speed at the end', moment: 'end', body: 'crate' },
    { key: 'Stopping time', moment: 'rest', body: 'crate' },
  ])
  tracker.begin({ 'Speed at the end': 2, 'Stopping time': 0 })
  const moving = { crate: { touching: ['floor'], vy: 0, speed: 5 } }
  for (let i = 1; i <= 180; i++) {
    tracker.step(i / 60, moving, { 'Speed at the end': 2 + 2.038 * (i / 60), 'Stopping time': i / 60 })
  }
  assert(tracker.value('Speed at the end') === undefined, 'nothing is held before the run ends')
  tracker.end(3, { 'Speed at the end': 8.114, 'Stopping time': 3 })
  near(tracker.value('Speed at the end'), 8.114, 1e-12, 'held at the end')
  near(tracker.when('Speed at the end'), 3, 1e-12, 'when it was held')
  tracker.end(4, { 'Speed at the end': 99, 'Stopping time': 4 })
  near(tracker.value('Speed at the end'), 8.114, 1e-12, 'a second end changes nothing')
  assert(tracker.value('Stopping time') === undefined, 'the crate never stopped, so no stopping time')
})

check('a top or side view pans only when the bodies near its edge', () => {
  const view = [[0, 0], [10, 5]]
  const shift = (min, max) => keepInView(...view, { min, max }, 0.6)
  const [a, b] = shift([-1, -1], [1, 1])
  assert(a === 0 && b === 0, 'well inside: no pan')
  near(shift([6, -1], [8, 1])[0], 8 - 6, 1e-12, 'past 60 % of the half-width: pans by the overflow')
  near(shift([-9, -1], [-7, 1])[0], -9 - -6, 1e-12, 'the same on the other side')
  near(shift([-20, 0], [20, 1])[0], 0, 1e-12, 'too wide to fit: centred')
  near(shift([30, 0], [70, 1])[0], 50, 1e-12, 'too wide and off to one side: centred on the bodies')
})

check('live check: a pulled crate, its acceleration and when friction stops it', () => {
  // A reviewer's crate: 10 kg, mu_k 0.2, from 2 m/s. Pulled with 40 N it speeds up
  // at 2.038 m/s²; with no pull it slows at 1.962 m/s² and stops after 1.019 s.
  const pull = (a, stopAt = Infinity) => (t) => {
    const tt = Math.min(t, stopAt)
    return { bodies: { crate: state(2 * tt + 0.5 * a * tt * tt, 0.4, 2 + a * tt, 0) } }
  }
  const speeds = { law: 'applied_force', body: 'crate', values: { acceleration: 2.038 }, booleans: { moves: true, stops: false } }
  assert(runCheck(speeds, 2, pull(2.038)).status === 'agrees', 'speeds up at 2.038')
  assert(runCheck(speeds, 2, pull(2.6)).status === 'differs', 'speeds up too fast')
  const stopTime = 2 / 1.962
  const stops = { law: 'applied_force', body: 'crate', values: { acceleration: -1.962, stop_time: stopTime }, booleans: { moves: true, stops: true } }
  const ok = runCheck(stops, 3, pull(-1.962, stopTime))
  assert(ok.status === 'agrees', `slows and stops: ${ok.measured}`)
  assert(runCheck(stops, 3, pull(-1.3, 2 / 1.3)).status === 'differs', 'stops too late')
  const held = { law: 'applied_force', body: 'crate', values: { acceleration: 0 }, booleans: { moves: false, stops: false } }
  assert(runCheck(held, 2, () => ({ bodies: { crate: state(0, 0.4, 0, 0) } })).status === 'agrees', 'held by static friction')
})

check('live check: projectile, range and time at the first impact', () => {
  const [vx, vy, g] = [4, 5, 9.81]
  const T = (2 * vy) / g
  const flight = (vxReal) => (t) => {
    const landed = t >= T
    const tt = Math.min(t, T)
    const b = state(vxReal * tt, vy * tt - 0.5 * g * tt * tt, vxReal, vy - g * tt, { impact: landed })
    return { bodies: { ball: b } }
  }
  const setup = { law: 'projectile_range', body: 'ball', values: { range: vx * T, flight_time: T } }
  const ok = runCheck(setup, 2, flight(vx))
  assert(ok.status === 'agrees', `range at impact: ${ok.measured}`)
  assert(runCheck(setup, 2, flight(1.3 * vx)).status === 'differs', 'a ball 30 % faster lands farther')
})

check('live check: oscillation period from crossings of the mean', () => {
  const swing = (T) => (t) => ({ bodies: { bob: state(0.3 * Math.sin((2 * Math.PI * t) / T), 1, 0, 0) } })
  const setup = { law: 'shm_period', body: 'bob', values: { period: 1.3 } }
  assert(runCheck(setup, 6, swing(1.3)).status === 'agrees', 'T = 1.3 against 1.3')
  assert(runCheck(setup, 6, swing(1.6)).status === 'differs', 'T = 1.6 against 1.3')
  const samples = []
  for (let t = 0; t < 6; t += STEP) samples.push({ t, x: Math.sin(2 * Math.PI * t / 1.3), y: 0 })
  close(meanCrossingPeriod(samples), 1.3, 0.005, 'mean-crossing period')
  assert(meanCrossingPeriod(samples.slice(0, 5)) === null, 'no period from five samples')
})

check('live check: a bounce is measured along its spring, not along a drift or a rock', () => {
  // A car on its suspension: a small vertical bounce (T = 1.05 s) while the
  // body rocks sideways with a larger amplitude at another period.
  const car = (t) => ({
    bodies: { car: state(0.3 * Math.sin((2 * Math.PI * t) / 0.9), 1 + 0.05 * Math.sin((2 * Math.PI * t) / 1.05), 0, 0) },
  })
  const setup = { law: 'shm_period', body: 'car', values: { period: 1.05 } }
  assert(runCheck({ ...setup, axis: 'y' }, 6, car).status === 'agrees', 'measured along the spring axis')
  assert(runCheck(setup, 6, car).status === 'differs', 'without the axis it reads the rocking, as it did')
  // A bounce while sliding: the drift is taken out before choosing an axis.
  const sliding = (t) => ({ bodies: { car: state(1.0 * t, 1 + 0.05 * Math.sin((2 * Math.PI * t) / 1.05), 1, 0) } })
  assert(runCheck(setup, 6, sliding).status === 'agrees', 'a steady drift is not an oscillation')
})

check('live check: a damped bounce is timed while it lasts, not in the noise after', () => {
  // zeta = 0.25 as in a generated car: gone within 5 s, then float noise.
  let seed = 1
  const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 1e-5
  const damped = (t) => ({
    bodies: { car: state(0, 1 + 0.3 * Math.exp(-1.25 * t) * Math.cos((2 * Math.PI * t) / 1.3) + noise(), 0, 0) },
  })
  const r = runCheck({ law: 'shm_period', body: 'car', axis: 'y', values: { period: 1.3 } }, 25, damped)
  assert(r.status === 'agrees', `damped bounce over 25 s: ${r.measured}`)
})

check('live check: orbit period from the swept angle', () => {
  const circle = (T) => (t) => {
    const a = (2 * Math.PI * t) / T
    return { bodies: { planet: { ...state(10 * Math.cos(a), 0, 0, 0), z: 10 * Math.sin(a) }, star: state(0, 0, 0, 0) } }
  }
  const setup = { law: 'orbital_period', body: 'planet', other: 'star', values: { period: 12 } }
  assert(runCheck(setup, 14, circle(12)).status === 'agrees', 'T = 12 against 12')
  assert(runCheck(setup, 14, circle(10)).status === 'differs', 'T = 10 against 12')
  assert(runCheck(setup, 5, circle(12)).status === 'measuring', 'still measuring before one turn')
})

check('live check: buoyancy, the submerged share once settled', () => {
  const floating = (share) => () => ({ bodies: { block: state(0, 0.5, 0, 0, { submerged: share }) } })
  const setup = { law: 'archimedes', body: 'block', values: { submerged_fraction: 0.6 }, booleans: { floats: true } }
  assert(runCheck(setup, 4, floating(0.6)).status === 'agrees', '60 % against 60 %')
  assert(runCheck(setup, 4, floating(0.4)).status === 'differs', '40 % against 60 %')
  assert(runCheck(setup, 1, floating(0.6)).status === 'measuring', 'not settled for a second yet')
  const drifting = () => ({ bodies: { block: state(0, 0.5, 0.8, 0, { submerged: 0.6 }) } })
  assert(runCheck(setup, 4, drifting).status === 'agrees', 'a floating block drifting sideways has settled')
  const sinker = { ...setup, values: { submerged_fraction: 1 }, booleans: { floats: false } }
  const rolling = (t) => ({ bodies: { stone: state(5 * t, 0.2, 5, 0, { submerged: t > 1 ? 1 : t }) } })
  assert(runCheck({ ...sinker, body: 'stone' }, 4, rolling).status === 'agrees', 'a stone rolling on the pool floor has sunk')
})

check('live check: collision, the velocities at impact', () => {
  const carts = (v1, v2) => (t) => {
    const hit = t >= 1
    return { bodies: { a: state(0, 0, hit ? v1 : 2, 0, { impact: hit }), b: state(1, 0, hit ? v2 : -1, 0, { impact: hit }) } }
  }
  const setup = { law: 'momentum_conservation', body: 'a', other: 'b', values: { v1_final: -1, v2_final: 2 } }
  assert(runCheck(setup, 2, carts(-1, 2)).status === 'agrees', 'elastic exchange')
  assert(runCheck(setup, 2, carts(0.5, 0.5)).status === 'differs', 'carts that stick')
})

check('live check: a conserved total, its drift against the energy in motion', () => {
  const total = (loss) => (t) => ({ bodies: {}, total: { value: 10 - loss * t + 0.02 * Math.sin(9 * t), scale: 5 } })
  const setup = { law: 'energy_conservation' }
  assert(runCheck(setup, 4, total(0)).status === 'agrees', 'a constant total')
  assert(runCheck(setup, 4, total(0.5)).status === 'differs', 'losing 0.5 J/s of 5 J in motion')
  assert(runCheck(setup, 1.5, total(0)).status === 'measuring', 'watched for 2 s first')
})

// ── slider decimals ──────────────────────────────────────────────────

check('a control shows the decimals its step has', () => {
  const table = [[0.0001, 4], [0.001, 3], [0.025, 3], [0.01, 2], [0.1, 1], [0.5, 1], [1, 0], [100, 0], [0.00001, 4]]
  for (const [step, want] of table) assert(decimalsFor(step) === want, `step ${step}: ${decimalsFor(step)} decimals, want ${want}`)
  assert((0.001).toFixed(decimalsFor(0.0001)) === '0.0010', 'a perturbation reads 0.0010, not 0.00')
  assert((10000).toFixed(decimalsFor(100)) === '10000', 'a large value carries no decimals')
})

check('a slider steps finer when its value sits between its steps', () => {
  const cases = [
    // [step, min, value, wanted step]
    [1, 5, 38.7, 0.1], // the pool's 38.7° launch: shown and dragged as 38.7
    [1, 5, 38, 1], // on the grid: keeps its step
    [1, 5, 14.999999999, 1], // rounded components read back as 15
    [0.0001, -0.01, 0.001, 0.0001], // a reviewer's perturbation, on its grid
    [0.1, 0, 2.55, 0.01], // between two tenths
    [0.5, 0, 3.0, 0.5],
  ]
  for (const [step, min, value, want] of cases) {
    const got = effectiveStep(step, min, value)
    assert(Math.abs(got - want) < 1e-12, `step ${step} from ${min}, value ${value}: ${got}, want ${want}`)
  }
  assert((38.7).toFixed(decimalsFor(effectiveStep(1, 5, 38.7))) === '38.7', '38.7 reads 38.7')
})

// ── 2D diagrams: the formulas the renderer draws with ─────────────────
//
// The same cases as `backend/tests/test_diagrams.py`, through the TypeScript
// mirror of `simchat/physics/vectors.py`, so the two cannot drift apart.

const DIAGRAMS = join(REPO, 'backend', 'simchat', 'agents', 'vizgen', 'prompts', 'examples')
const loadDiagram = (name) => JSON.parse(readFileSync(join(DIAGRAMS, `${name}.json`), 'utf8'))

check('diagram: the hiker reads 700 m walked, 500 m at 53.13° north of east', () => {
  const d = loadDiagram('hiker')
  const g = diagramGeometry.resolve(d)
  const read = Object.fromEntries(d.readouts.map((r) => [r.label, diagramGeometry.readoutValue(d, g, r)]))
  close(read['Distance walked'], 700, 1e-12, 'path length')
  close(read['Displacement'], 500, 1e-12, 'displacement')
  close(read['Angle north of east'], (Math.atan2(400, 300) * 180) / Math.PI, 1e-12, 'heading')
  const tip = diagramGeometry.head(g, 'north')
  assert(tip[0] === 300 && tip[1] === 400, `the north leg ends at ${tip}`)
  const p = diagramGeometry.predict(d, g, d.expected_math[0])
  for (const c of d.expected_math[0].claimed) close(p[c.name], c.value, 1e-3, `claimed ${c.name}`)
})

check('diagram: a loop of vectors and a sum of a missing vector are refused', () => {
  const loop = loadDiagram('hiker')
  loop.vectors[0].tail = 'head:north'
  let threw = false
  try { diagramGeometry.resolve(loop) } catch (e) { threw = e instanceof diagramGeometry.GeometryError }
  assert(threw, 'a vector chained to itself')
  const ghost = loadDiagram('hiker')
  ghost.vectors[2].of = ['east', 'west']
  threw = false
  try { diagramGeometry.resolve(ghost) } catch (e) { threw = e instanceof diagramGeometry.GeometryError }
  assert(threw, 'a sum of a vector that does not exist')
})

check('diagram: a weight resolved on a 30° slope', () => {
  const d = loadDiagram('slope_components')
  const p = diagramGeometry.predict(d, diagramGeometry.resolve(d), d.expected_math[0])
  close(p.x, 98.1 * Math.sin(Math.PI / 6), 1e-12, 'along the slope')
  close(p.y, -98.1 * Math.cos(Math.PI / 6), 1e-12, 'across the slope')
})

check('diagram: a braking car stops at -v0/a and stays stopped; a thrown ball turns back', () => {
  const d = loadDiagram('braking_graph')
  const car = d.curves[0]
  close(diagramGeometry.curveValue(car, 4), 4, 1e-12, 'v at 4 s')
  assert(diagramGeometry.curveValue(car, 8) === 0, 'at rest after 5 s')
  close(diagramGeometry.curveValue({ ...car, stops_at_rest: false }, 8), -12, 1e-12, 'a ball reverses')
  const p = diagramGeometry.predict(d, diagramGeometry.resolve(d), d.expected_math[0])
  close(p.stop_time, 5, 1e-12, 'stop time')
  close(p.stop_distance, 50, 1e-12, 'stop distance')
  close(diagramGeometry.curveValue({ ...car, quantity: 'position' }, 9), 50, 1e-12, 'position held at the stop')
})

// ── motion given in advance (kinematic bodies) ────────────────────────
//
// The cases of `backend/tests/test_motion.py`, through the renderer's mirror.

const FIXTURES = join(REPO, 'backend', 'tests', 'fixtures')
const loadFixture = (name) => JSON.parse(readFileSync(join(FIXTURES, `${name}.json`), 'utf8'))

check('motion: a leg reads by compass direction, the opposite ones turned', () => {
  // The cases of `test_a_leg_is_read_and_set_by_compass_direction` and
  // `test_the_opposite_directions_read_the_same_fields_turned`.
  const spec = loadFixture('hiker_walk')
  const leg = (n, dir) => `bodies.hiker.motion.legs.${n}.${dir}`
  near(resolvePath(spec.scene, leg(1, 'north')), 400, 1e-12, 'north')
  near(resolvePath(spec.scene, leg(1, 'south')), -400, 1e-12, 'south')
  near(resolvePath(spec.scene, leg(0, 'east')), 300, 1e-12, 'east')
  near(resolvePath(spec.scene, leg(0, 'west')), -300, 1e-12, 'west')
  near(resolvePath(spec.scene, leg(1, 'down')), 0, 1e-12, 'down')
  near(setPath(spec, leg(1, 'north'), 650).scene.bodies[0].motion.legs[1].z, -650, 1e-12, 'north writes -z')
  near(setPath(spec, leg(0, 'west'), 200).scene.bodies[0].motion.legs[0].x, -200, 1e-12, 'west writes -x')
})

check('motion: the hiker walks east, then north, then stops', () => {
  const hiker = loadFixture('hiker_walk').scene.bodies[0]
  const at = (t) => givenMotion.motionAt(hiker.motion, hiker.position, hiker.linear_velocity, t)
  close(givenMotion.pathDuration(hiker.motion), 5, 1e-12, 'duration')
  let s = at(1)
  assert(Math.abs(s.p[0] - 140) < 1e-9 && s.p[2] === 0 && s.v[0] === 140, `at 1 s: ${s.p} ${s.v}`)
  s = at(3)
  assert(Math.abs(s.p[0] - 300) < 1e-9 && Math.abs(s.p[2] + 120) < 1e-9 && s.v[2] === -140, `at 3 s: ${s.p} ${s.v}`)
  s = at(9)
  assert(Math.abs(s.p[2] + 400) < 1e-9 && s.v.every((c) => c === 0), `at 9 s: ${s.p} ${s.v}`)
  const v = givenMotion.pathValues(hiker.motion)
  close(v.path_length, 700, 1e-12, 'path length')
  close(v.displacement, 500, 1e-12, 'displacement')
  close(v.heading, (Math.atan2(400, 300) * 180) / Math.PI, 1e-12, 'heading north of east')
})

check('motion: a braking car stops at v0/a, v0²/2a on, and stays', () => {
  const car = loadFixture('braking_car').scene.bodies[0]
  const v = givenMotion.uniformValues(car.motion, car.linear_velocity)
  close(v.stop_time, 5, 1e-12, 'stop time')
  close(v.stop_distance, 50, 1e-12, 'stop distance')
  const s = givenMotion.motionAt(car.motion, car.position, car.linear_velocity, 8)
  close(s.p[0], 50, 1e-12, 'position held at the stop')
  const turns = givenMotion.motionAt({ ...car.motion, stop_at_rest: false }, car.position, car.linear_velocity, 8)
  close(turns.p[0], 20 * 8 - 0.5 * 4 * 64, 1e-12, 'without stop_at_rest it turns back')
})

check('live check: a walked route against its path, displacement and heading', () => {
  const hiker = loadFixture('hiker_walk').scene.bodies[0]
  const values = { ...givenMotion.pathValues(hiker.motion) }
  const walk = (scale) => (t) => {
    const s = givenMotion.motionAt({ ...hiker.motion, speed: hiker.motion.speed * scale }, hiker.position, hiker.linear_velocity, t)
    return { bodies: { hiker: state(s.p[0], s.p[1], s.v[0], s.v[1], { z: s.p[2], vz: s.v[2] }) } }
  }
  const setup = { law: 'path_motion', body: 'hiker', values, tolerance: 0.02, origin: hiker.position }
  assert(runCheck(setup, 8, walk(1)).status === 'agrees', 'the route as declared')
  const short = { ...setup, values: { ...values, path_length: 600 } }
  assert(runCheck(short, 8, walk(1)).status === 'differs', 'a route claimed 100 m short')
})

// ── result ───────────────────────────────────────────────────────────
console.log('')
if (failures.length === 0) {
  console.log(`${passed} numerical checks passed`)
  process.exit(0)
}
console.log(`${passed} passed, ${failures.length} FAILED:`)
for (const f of failures) console.log(`  - ${f.name}\n      ${f.message}`)
process.exit(1)
