# Design notes

The reasoning behind the main design decisions, and the pitfalls met while
building the system. The [README](../README.md) covers setup and how to
reproduce the results; this document explains why the code looks the way it
does.

## Design in one page

**Structured JSON, not generated code.** In the structured strategy the model
never writes JavaScript. It fills in a `SimulationSpec` — bodies, colliders,
materials, joints, controls — and a fixed renderer draws it. Direct code
generation is the RQ2 comparison baseline. In the evaluation chat it also
serves as a fallback, clearly labelled as unchecked, when the structured
strategy builds nothing.

**Dotted paths are the load-bearing idea.** A control does not describe a
slider abstractly; it *binds* to a field:
`{"bind": "bodies.ramp.rotation_deg.z", "label": "Ramp angle"}`. Likewise each
law parameter binds to the field holding its value. Two things follow. The
renderer wires any control to any field with no per-scenario code, and the
validator can prove every binding resolves — so a hallucinated binding is a
caught error rather than a slider that silently does nothing.

**Relationships, not coordinates, wherever a control can move something.** A
world position for a box on a ramp is correct at exactly one ramp angle — and
the ramp angle is a slider. So a body says `"rests_on": {"body": "ramp",
"along": -3.0}` and the renderer computes the contact position at whatever
angle the scene is currently in; a ramp says `"pivot": {...}` so turning it
keeps its foot on the ground instead of driving it through the floor. The
model stops doing trigonometry it gets wrong, and the scene stops going stale
when a student moves a slider.

**Validate before rendering, repair when it fails.** Three tiers: schema,
physical plausibility (mass, friction, restitution, gravity, bounds,
bindings), and agreement between the declared law and the scene it is attached
to. A fourth check, the fidelity judge, compares the scene with the request.
Failures come back as structured, actionable messages and are fed to the model
as repair instructions. After the budget is spent the student gets an honest
text answer — never a broken canvas.

**Rapier, not Cannon-es.** Cannon-es cannot reproduce Coulomb stick-slip: its
contact solver holds a body static even when `tan θ > μs`. The renderer uses
React Three Fiber + Rapier, and swaps μs and μk on each collider every step,
which is what makes the transition come out right.

## The reference specs

`backend/simchat/agents/simgen/prompts/examples/*.json` are hand-authored
equivalents of the scenarios of the engine benchmark (RQ1). They do three jobs:
few-shot examples in the generation prompt, fixtures proving the validators
accept a correct spec, and parity targets for the renderer. If the generic
renderer cannot reproduce these, the spec model is wrong and no amount of
prompt engineering will rescue it — so check parity before blaming a prompt.

`orbit.json`, `nested_orbit.json` and `buoyancy.json` have no benchmark behind
them: there is no orbital experiment in the engine benchmark, because until
`force_fields` existed the schema could not express one. They are parity
targets — a capability whose renderer cannot hold an ellipse is not a
capability. `nested_orbit.json` exercises superposed fields and a *moving*
attractor, which is a different integration path again.

## Scope, and what happens outside it

The renderer builds rigid-body mechanics: contact, friction, collisions,
hinges, springs, inverse-square attraction (which superposes, so nested orbits
work), still fluid regions giving buoyancy, applied forces, and motion given in
advance. Requests for a static picture go to a separate generator of 2D
diagrams. Nothing else — no waves, no charges, no thermodynamics.

Requests outside that are answered in prose, naming the missing physics. This
is enforced rather than hoped for, because the failure it prevents is the
expensive one: asked for the Earth's orbit, the generator once returned a
physical pendulum with `pendulum_period` declared and a period matching its own
prediction to three figures. It passed every validator and rendered perfectly.

Two mechanisms keep it from recurring:

- **`agents/simgen/fidelity.py`** compares the finished spec against the
  request. Every other tier is closed-loop — tier C checks a spec against the
  law it declares *about itself* — so this is the only place the student's
  words and the built scene meet. `not_expressible` withholds the spec;
  `wrong_scenario` buys one rebuild. Gated by `FIDELITY_CHECK`, and it fails
  open: a judge that cannot be reached never costs a valid simulation.
- **Out-of-domain eval scenarios** (`expressible: false`), where declining is
  the pass and a generated spec is the failure. Without them the substitution
  is invisible: render success and physical correctness both score a
  self-consistent simulation of the wrong phenomenon full marks.

## What the test sets are designed around

**RQ2 scenarios are split seen / held-out.** `inclined_plane`, `projectile`,
`spring` and `collision` are also where the prompt's few-shot examples come
from, so a score over them alone partly measures copying. The held-out
scenarios (`icy_slope`, `football_kick`, `car_suspension`, `air_track_carts`,
`pendulum`, `orbit`, `nested_orbit`, `buoyancy`) carry `held_out: true`. Report
the two halves separately, never pooled.

**Two scenarios are out-of-domain** and invert every metric. `charged_particle`
and `piston_gas` carry `expressible: false`: the schema cannot represent them,
so the correct outcome is a prose refusal and a generated spec is the failure.
They are scored only by `score_fidelity`; `score_render` and `score_controls`
skip them. `charged_particle` is the deliberately hard one: a charge in a
magnetic field moves in a circle, which a hinge or a central force could
imitate, though neither is the right physics.

**RQ3 counts the two errors differently.** A missed simulation is a student who
asked to see something and got prose; a false positive is a simulation nobody
needed, which is at worst redundant. So `missed_simulations` is the number to
minimise. `intent_testset_v2.jsonl` tags each message with a `group`;
`prototypical` messages score the same at every threshold, so the sweep breaks
out the ambiguous groups, which are the ones that can distinguish one
threshold from another.

## Measuring against theory

`score_render` drives `/embed`, which publishes `window.__simReady`,
`__simReadouts`, `__simPrediction` and `__simErrors`, and records every readout
with its time. The measurement rules live in `eval/score_render.py`:

- **When to read:** `settle_time()` runs each scene for the scenario's
  `after_s`, extended to 1.8 periods for an oscillation (capped at 150 s); a
  projectile is read at its predicted touchdown.
- **Collisions:** `_impact_time()` locates the impact as the largest
  single-step change in velocity and reads 0.2 s later.
- **Periods:** `_estimate_period()` averages the intervals between rising
  crossings of the mean.
- **Tolerance:** `agrees()` in `backend/simchat/physics/analytic.py`, relative
  to max(|prediction|, a scale for the scene), so a prediction of zero is
  judged against the speeds actually involved. The tolerance is set per
  scenario in `eval/scenarios/*.yaml` (5% for every RQ2 scenario).
- **Repeats:** `--repeat` scores each spec N times and keeps the majority
  verdict, because frame timing makes a single render vary. Use an odd N.

## Numerical regression suite

```bash
node eval/numerical/run.mjs        # or: cd frontend && npm run test:numerical
```

78 checks, a few seconds, no browser and no model. Run it after touching
anything in `SceneGraph.tsx`, `SimulationRenderer.tsx`, `Trails.tsx` or the
force-field and fluid parts of the schema. The Python suite cannot see the
renderer, and `score_render --parity` needs a dev server and a browser, so this
suite covers the renderer's numerical core under plain Node.

`eval/numerical/integrators.mjs` and `curvature.mjs` are transcriptions of that
core — the softening rule, field superposition, the symplectic ordering, the
timestep rule. A transcription can rot, so the suite also greps the TSX for the
constants and the integration order and fails if they have drifted.

## Force fields need a finer timestep and double precision

Rapier integrates a central force with semi-implicit Euler, so accuracy is set
by steps per orbit rather than by seconds. `SimulationRenderer` therefore
derives `timeStep` from the shortest circular period in the scene. Three traps
live in the same code path:

- **Rapier's forces persist.** `addForce` accumulates until `resetForces`, so
  applying a force every step without resetting applies the running *sum*. A
  circular orbit reaches its primary within one period and is then flung out.
  The generated-JavaScript baseline makes exactly the same mistake.
- **Rapier is a float32 engine, and orbits do not survive it.** A
  double-precision integrator holds a circular orbit to 0.02% over 115 orbits
  where Rapier grows it 14.7%, secularly. Bodies under a force field are
  therefore integrated in doubles outside the engine, which only displays them.
- **A satellite is only held well inside its primary's Hill radius.** The
  boundary is near 0.40 and ragged either side, so the validator bounds at
  0.35.

## Trails

Bodies on a curved path draw a dashed line behind them, toggled by "Show
paths" in the controls panel. It is a view option, not a spec field, so it is
one thing fewer for the generator to get wrong. The dash length is a fraction
of each body's own path extent, and curvature is measured at runtime from how
far the path bows from its own longest axis.

## Grading questions

Two questions under each simulation — *does it correspond to the request?*
(yes / no) and *is the physics correct?* (yes / no / unclear), with an optional
comment — recorded as JSONL beside the traces and joined to the generation by
`trace_id`. Binary rather than a scale, following Geisler and Kortemeyer, who
found relevance judged reliably as a yes/no and not as a degree. The questions
are kept apart because a simulation can answer the request with the wrong
physics, or show correct physics for the wrong scenario.

## Traces

Every generation attempt — prompt, response, validation issues, latency,
tokens — appends to `traces/*.jsonl`, from ordinary use as well as from batch
runs. The path is anchored to this repository, not to the working directory,
because uvicorn is launched from `backend/` and the eval harness from the repo
root. Set `TRACE_DIR` to an absolute path to override. Traces hold
conversations and access keys, so they are kept out of the repository.

## Switching strategy

`SIMGEN_STRATEGY` is the default; a single request may override it:

```bash
curl -sS localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"show me a ball on a ramp"}],
       "strategy":"js"}'
```

Per-request, never a mutable global: flipping a process-wide setting would
change the strategy under any request already in flight, and a trace
mislabelled that way is undetectable downstream. The trace records the
strategy that actually ran, and `ChatResponse.strategy` reports it back.

## Virtualenv location

Keep the virtualenv off any cloud-synced volume. Importing the backend reads
thousands of small files from `site-packages`; on a synced volume those reads
can block for minutes. The symptom is uvicorn printing `Started reloader
process` and then nothing, at 0% CPU. `pytest` and `tsc` hang the same way.
`.vscode/settings.json` points the editor at `~/.venvs/simchat`; if you put the
venv elsewhere, change it there or use **Python: Select Interpreter**.
