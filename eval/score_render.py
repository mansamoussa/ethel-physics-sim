"""RQ2 metrics: render success rate and physical correctness.

    python -m eval.score_render --strategy json
    python -m eval.score_render --strategy json --parity   # the 8 reference specs

Both metrics come from the same browser run, because both need the simulation
actually stepping: loading it answers "does it render", and letting it run
answers "does it match theory". Splitting them across two Playwright sessions
would double the cost for nothing.

Requires the frontend dev server (`npm run dev`) and the backend to be up:

    pip install -e "backend[eval]" && playwright install chromium

The `/embed` route publishes `window.__simReady`, `__simReadouts`,
`__simPrediction` and `__simErrors`. That seam was built alongside the renderer
rather than retrofitted; scraping the DOM instead is what makes eval harnesses
brittle.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from typing import Any

from eval.common import (
    Scenario,
    all_scenarios,
    group_of,
    percent,
    read_jsonl,
    resolve_scenarios,
    add_condition_arg,
    merge_jsonl,
    results_path,
    run_tag,
    write_jsonl,
)

READY_TIMEOUT_MS = 20_000
#: How much longer, in simulated seconds, the live law checks may run after the
#: main law has been read. See `run_in_browser`.
LAW_CHECK_EXTRA_S = 20.0

#: Mirrors `IMPORT_MAP` in `frontend/src/sim/JsSandbox.tsx`, pinned to the same
#: versions. The js prompt promises the model that `three` and `rapier` resolve
#: because "an import map [is] already present in the page", so a document
#: loaded without one fails on its first import through no fault of the model.
#: Scoring the js strategy against a page the app would never serve measures
#: the harness, not the strategy.
JS_IMPORT_MAP = """<script type="importmap">
{"imports":{
  "three":"https://esm.sh/three@0.169.0",
  "three/":"https://esm.sh/three@0.169.0/",
  "rapier":"https://esm.sh/@dimforge/rapier3d-compat@0.14.0"
}}
</script>"""


def with_import_map(html: str) -> str:
    """Inject the import map ahead of the model's code, as `JsSandbox` does."""
    if "<head>" in html:
        return html.replace("<head>", f"<head>{JS_IMPORT_MAP}", 1)
    if "<html>" in html:
        return html.replace("<html>", f"<html><head>{JS_IMPORT_MAP}</head>", 1)
    return f"{JS_IMPORT_MAP}\n{html}"


def embed_url(base: str, spec: dict[str, Any] | None = None, scenario: str | None = None) -> str:
    if scenario:
        return f"{base}/embed?scenario={scenario}&controls=0"
    # URL-safe: standard base64's `+` is decoded as a space by query-string
    # parsers, corrupting every spec that contains a non-ASCII character.
    encoded = base64.urlsafe_b64encode(json.dumps(spec).encode("utf-8")).decode("ascii")
    return f"{base}/embed?spec={encoded}&controls=0"


def settle_time(prediction: dict[str, Any] | None, default_s: float) -> float:
    """How long to let the simulation run before reading it.

    For projectiles this must be the predicted flight time, not a fixed
    interval: the ball lands and then *rolls*, so a sample taken a second late
    reports a horizontal distance well past the true range and scores a
    perfectly correct simulation as wrong. Other laws describe ongoing motion
    and are read at the scenario's own interval.
    """
    if not prediction:
        return default_s
    if prediction.get("law") == "projectile_range":
        flight = prediction.get("values", {}).get("flight_time")
        if isinstance(flight, (int, float)) and flight > 0:
            # Wait *past* touchdown rather than up to it. The sample is chosen
            # from the series by timestamp, so over-waiting costs nothing —
            # `_at_time` still picks the landing frame however long the run
            # continues. Stopping exactly at flight_time is what costs: the
            # last sample recorded can fall short of the landing, and the range
            # then reads 8-11% low. It does so intermittently, because how far
            # short depends on frame timing, which made a correct projectile
            # pass or fail from one scoring run to the next.
            return min(float(flight) * 1.15 + 0.4, 30.0)

    # A motion given in advance is read when it ends, at rest: its values are
    # held there. A fixed interval read a train that stopped after exactly 8 s,
    # and a 3.5 km run, before either had finished.
    if prediction.get("law") in ("path_motion", "uniform_acceleration"):
        values = prediction.get("values") or {}
        end = values.get("duration") or values.get("stop_time")
        if isinstance(end, (int, float)) and end > 0:
            return min(max(default_s, float(end) * 1.1 + 1.5), 150.0)

    # A period is estimated from crossings of the mean, so the scene has to run
    # long enough to produce at least two of them. The scenario's own interval
    # is set for what a *generated* scene looks like at classroom scale, and the
    # reference orbit is slower than that: read at 12 s, a 39 s orbit had not
    # crossed its mean twice and the whole scenario scored as unmeasurable
    # rather than as right or wrong.
    period = (prediction.get("values") or {}).get("period")
    if isinstance(period, (int, float)) and period > 0:
        return min(max(default_s, 1.8 * float(period)), 150.0)

    return default_s


async def run_in_browser(
    page,
    url: str | None,
    default_settle_s: float,
    html: str | None = None,
) -> dict[str, Any]:
    """Load a simulation, let it run, and read the instrumentation back.

    A json-strategy run is served by the dev server at `/embed`; a js-strategy
    run is a standalone document with no URL, so it is set directly on the
    page. Both then publish `__simReady` and `__simReadouts`, which is as far
    as the js contract goes — see `score_physics` for what that costs.
    """
    console_errors: list[str] = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: console_errors.append(str(e)))

    try:
        if html is not None:
            await page.set_content(html, wait_until="domcontentloaded", timeout=READY_TIMEOUT_MS)
        else:
            await page.goto(url, wait_until="domcontentloaded", timeout=READY_TIMEOUT_MS)
    except Exception as exc:
        return {"rendered": False, "reason": f"navigation failed: {exc}", "errors": console_errors}

    load_error = await page.evaluate(
        "() => document.querySelector('[data-sim-error]')?.getAttribute('data-sim-error') ?? null"
    )
    if load_error:
        return {"rendered": False, "reason": f"spec did not load: {load_error}", "errors": console_errors}

    try:
        await page.wait_for_function("() => window.__simReady === true", timeout=READY_TIMEOUT_MS)
    except Exception:
        return {
            "rendered": False,
            "reason": "no first frame within timeout",
            "errors": console_errors,
        }

    # The prediction is published as soon as the scene mounts, and it decides
    # how long the run should be observed for.
    prediction = await page.evaluate("() => window.__simPrediction ?? null")
    settle_s = settle_time(prediction, default_settle_s)
    # A run the request ended at a set time is read after it, when its values
    # held at the end are there.
    stop_after = await page.evaluate("() => window.__simStopAfter ?? null")
    if isinstance(stop_after, (int, float)) and stop_after > 0:
        settle_s = max(settle_s, float(stop_after) + 1.0)

    # Let the physics actually play out — the readouts at t=0 say nothing.
    #
    # Wait on *simulation* time rather than wall-clock. The series is stamped
    # with the scene's own elapsed time, and under load the scene steps slower
    # than real time, so a fixed sleep can return before the physics has
    # reached the moment being measured. The projectile's landing frame is then
    # absent from the series, `_at_time` falls back to the nearest earlier
    # sample, and the range reads short — intermittently, since it depends on
    # how busy the machine was. Polling the clock the measurement is taken
    # against removes the race rather than padding around it.
    try:
        await page.wait_for_function(
            "(target) => (window.__simTime ?? 0) >= target",
            arg=settle_s,
            timeout=max(READY_TIMEOUT_MS, int(settle_s * 3000)),
        )
    except Exception:
        # Never reached it — measure what there is and let the checks report.
        pass

    state = await page.evaluate(
        """() => ({
            readouts: window.__simReadouts ?? {},
            prediction: window.__simPrediction ?? null,
            time: window.__simTime ?? 0,
            series: window.__simSeries ?? [],
            readoutDefs: window.__simReadoutDefs ?? [],
            lawChecks: window.__simLawChecks ?? [],
            errors: window.__simErrors ?? [],
        })"""
    )

    # The renderer's live checks finish on their own schedule: a period needs
    # three crossings, a float a second at rest. Read at the main law's moment,
    # 8 of 72 stored springs and floats were still measuring, and the "every
    # declared law" metric counted them as unmeasured. So the page is kept
    # running, a little longer, for the checks alone; the main law's readouts
    # above stay as they were taken, since reading those later would let a box
    # slide off its ramp.
    checks = state["lawChecks"]
    if any(c and c.get("status") == "measuring" for c in checks):
        try:
            await page.wait_for_function(
                """(limit) => (window.__simLawChecks ?? []).every((c) => !c || c.status !== 'measuring')
                    || (window.__simTime ?? 0) >= limit""",
                arg=settle_s + LAW_CHECK_EXTRA_S,
                timeout=max(READY_TIMEOUT_MS, int(LAW_CHECK_EXTRA_S * 3000)),
            )
        except Exception:
            pass
        checks = await page.evaluate("() => window.__simLawChecks ?? []")

    return {
        "rendered": True,
        "readouts": state["readouts"],
        "prediction": state["prediction"],
        "series": state["series"],
        "readout_defs": state["readoutDefs"],
        "law_checks": checks,
        "sim_time": state["time"],
        "settled_after_s": settle_s,
        "errors": console_errors + list(state["errors"]),
    }


def score_physics(result: dict[str, Any], scenario: Scenario) -> dict[str, Any]:
    """Compare what the engine did with what the declared law predicts."""
    if not result.get("rendered"):
        return {"physics_scored": False, "reason": result.get("reason", "did not render")}

    readouts: dict[str, float] = result.get("readouts") or {}
    prediction = result.get("prediction")

    if not readouts:
        return {"physics_scored": False, "reason": "no readouts published"}

    values = [v for v in readouts.values() if isinstance(v, (int, float))]
    moved = any(abs(v) > 0.05 for v in values)
    if scenario.expect_motion and not moved:
        return {
            "physics_scored": True,
            "physics_ok": False,
            "reason": "nothing moved, but the scenario requires motion",
            "readouts": readouts,
        }

    if not prediction:
        # Rendered and moved, but declared no checkable law. Not a physics
        # failure; reported separately so the distinction survives into the
        # thesis tables.
        return {
            "physics_scored": False,
            "reason": "no expected_physics to check against",
            "readouts": readouts,
        }

    checks = compare(
        prediction,
        readouts,
        scenario.tolerance,
        result.get("series"),
        result.get("readout_defs"),
    )
    passed = [c for c in checks if c["agrees"]]
    return {
        "physics_scored": bool(checks),
        "physics_ok": bool(checks) and len(passed) == len(checks),
        "checks": checks,
        "readouts": readouts,
        "statement": prediction.get("statement"),
    }


Series = list[dict[str, Any]]
ReadoutDefs = list[dict[str, Any]]


class Labels:
    """Finds the readout that measures a given physical quantity.

    Readout labels are author-chosen prose — "Box speed", "v₂", "Cart 1
    velocity" — so matching on them is guessing, and it guessed wrong often
    enough to corrupt the RQ2 numbers. The spec declares `quantity` and `body`
    for every readout, and `expected_physics.params` says which body each law
    parameter refers to, so both ends of the match are stated in the contract.
    """

    def __init__(self, defs: ReadoutDefs, readouts: dict[str, float]) -> None:
        # Only live readouts form a time series to measure from. A value held at
        # a moment (`at` = impact, rest, ...) is one number repeated, and read as
        # a series it would put a landing position at every instant of the flight.
        self._defs = [
            d for d in defs
            if d.get("label") in readouts and d.get("at", "live") in (None, "live")
        ]
        self._held = [
            d for d in defs
            if d.get("label") in readouts and d.get("at", "live") not in (None, "live")
        ]
        self._readouts = readouts

    def by_quantity(self, *quantities: str, body: str | None = None) -> str | None:
        for quantity in quantities:
            for d in self._defs:
                if d.get("quantity") != quantity:
                    continue
                if body is not None and d.get("body") != body:
                    continue
                return str(d["label"])
        return None

    def held(self, quantity: str, moment: str, body: str | None = None) -> str | None:
        """A readout holding `quantity` at `moment` (e.g. `displacement_x` at
        `impact`), once its moment has come; held readouts are not series."""
        for d in self._held:
            if d.get("quantity") == quantity and d.get("at") == moment and (
                body is None or d.get("body") == body
            ):
                return str(d["label"])
        return None

    def velocity_of(self, body: str | None) -> str | None:
        return self.by_quantity("velocity_x", "speed", body=body)

    def displacement(self, body: str | None = None) -> str | None:
        """The horizontal-position readout, for the body the law names.

        Without the filter, a scene that launches three balls at 30°, 45° and
        60° to show why 45° is optimal matches whichever readout comes first,
        and the range predicted for one ball is scored against another ball's
        displacement. `velocity_of` has always filtered by body; this did not.
        """
        return self.by_quantity("position_x", "displacement_x", body=body)

    def oscillating(self) -> str | None:
        """A readout that traces the oscillation — height for a vertical
        spring, horizontal position for one lying on a table. A displacement
        from the start traces it just as well: the period is read from mean
        crossings, which an offset does not move."""
        return self.by_quantity(
            "height", "position_y", "displacement_y", "position_x", "displacement_x"
        )

    def momentum(self) -> str | None:
        return self.by_quantity("momentum")

    def radius(self, body: str | None = None) -> str | None:
        """Distance from the attracting body — the readout that traces an
        orbit's shape."""
        return self.by_quantity("radius", body=body)

    def orbital_speed(self, body: str | None = None) -> str | None:
        return self.by_quantity("orbital_speed", "speed", body=body)


def body_of(prediction: dict[str, Any], param: str) -> str | None:
    """The body a law parameter refers to, read out of its dotted path.

    `expected_physics.params` binds e.g. `v1` to
    `bodies.ball1.linear_velocity.x`, so the body id is segment 1.
    """
    path = (prediction.get("params") or {}).get(param)
    if not isinstance(path, str):
        return None
    parts = path.split(".")
    return parts[1] if len(parts) > 2 and parts[0] == "bodies" else None


def _at_time(series: Series, t: float) -> dict[str, float]:
    """The sample nearest `t`. Wall-clock waiting overshoots by a frame or two;
    picking from the series removes that jitter."""
    if not series:
        return {}
    nearest = min(series, key=lambda s: abs(float(s.get("t", 0)) - t))
    return nearest.get("values", {})


def _impact_time(series: Series, label: str | None, settle_s: float = 0.2) -> float | None:
    """When the collision happens, plus enough time for it to resolve.

    A collision is a *discontinuity* in velocity, so the largest single-step
    change locates it. Testing `abs(v) > 0.1` instead — the first moment body 2
    is moving — silently assumes body 2 starts at rest: in a head-on setup the
    condition already holds at t=0, the snapshot is taken before impact, and a
    correct simulation is scored against its own initial velocities. Two of the
    first four generated momentum specs chose a head-on collision unprompted.

    Caveat: if a body later strikes a wall harder than it struck the other
    body, the largest jump is that bounce rather than the collision.
    """
    if not label:
        return None
    points = [
        (float(s["t"]), float(s["values"][label]))
        for s in series
        if isinstance(s.get("values", {}).get(label), (int, float))
    ]
    if len(points) < 2:
        return None

    delta, t = max(
        (abs(v1 - v0), t1) for (_, v0), (t1, v1) in zip(points, points[1:])
    )
    return t + settle_s if delta > 0.1 else None


def _estimate_period(series: Series, label: str) -> float | None:
    """Period of an oscillating readout, from mean-crossing intervals.

    Crossings of the mean are used rather than peaks because they are far less
    sensitive to sampling rate: a peak can fall between two samples, a crossing
    is bracketed by them.
    """
    points = [
        (float(s["t"]), float(s["values"][label]))
        for s in series
        if isinstance(s.get("values", {}).get(label), (int, float))
    ]
    if len(points) < 20:
        return None

    mean = sum(v for _, v in points) / len(points)
    crossings: list[float] = []
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        # Rising crossings only — consecutive rising crossings are one period.
        if v0 < mean <= v1 and v1 != v0:
            crossings.append(t0 + (t1 - t0) * (mean - v0) / (v1 - v0))

    if len(crossings) < 2:
        return None
    gaps = [b - a for a, b in zip(crossings, crossings[1:])]
    return sum(gaps) / len(gaps)


def compare(
    prediction: dict[str, Any],
    readouts: dict[str, float],
    tolerance: float,
    series: Series | None = None,
    defs: ReadoutDefs | None = None,
) -> list[dict[str, Any]]:
    """Match predicted quantities to measured readouts.

    Where the law makes it necessary, the measurement is taken from the time
    series at the moment the quantity is actually observable rather than from
    the final reading — a projectile has rolled past its range by then, and a
    period is not visible in a single value at all.

    A quantity the simulation does not expose is skipped rather than failed;
    missing instrumentation is penalised by the controls metric instead.
    """
    from simchat.physics.analytic import agrees

    series = series or []
    checks: list[dict[str, Any]] = []
    values: dict[str, float] = prediction.get("values", {})
    law = prediction.get("law")

    def add(
        quantity: str,
        label: str,
        predicted: Any,
        measured: Any,
        at: str = "final",
        scale: float = 0.0,
    ) -> None:
        ok = (
            agrees(float(predicted), float(measured), tolerance, scale=scale)
            if isinstance(predicted, (int, float)) and not isinstance(predicted, bool)
            else bool(predicted) == bool(measured)
        )
        checks.append({
            "quantity": quantity,
            "readout": label,
            "predicted": predicted,
            "measured": measured,
            "measured_at": at,
            "agrees": ok,
        })

    labels = Labels(defs or [], readouts)

    if law in ("path_motion", "uniform_acceleration"):
        # A motion given in advance ends at rest; its values are the ones held
        # there. Measured on the body the law names (`bodies`).
        body = (prediction.get("bodies") or [None])[0]
        pairs = (
            [("path_length", "path_length", values.get("path_length", 0.0)),
             ("displacement", "distance", values.get("path_length", 0.0)),
             ("heading", "heading_deg", 90.0)]
            if law == "path_motion"
            else [("stop_distance", "distance", values.get("stop_distance", 0.0)),
                  ("stop_time", "time", values.get("stop_time", 0.0))]
        )
        for key, quantity, scale in pairs:
            label = labels.held(quantity, "rest", body=body)
            if label and key in values and label in readouts:
                add(key, label, values[key], readouts[label], "rest", scale=scale)
        return checks

    if law == "projectile_range":
        # Range is a *displacement*, but the readout is an absolute x. A scene
        # that launches from x = -5 would otherwise be scored as falling 5 m
        # short of its own correct range. Measure at touchdown, relative to
        # where the body started; after landing the ball rolls and the number
        # drifts steadily away from the truth.
        label = labels.displacement(body_of(prediction, "vx") or body_of(prediction, "vy"))
        flight = values.get("flight_time")
        if label and isinstance(flight, (int, float)) and flight > 0:
            start = _at_time(series, 0.0).get(label)
            landing = _at_time(series, float(flight)).get(label)
            if isinstance(start, (int, float)) and isinstance(landing, (int, float)):
                add("range", label, values["range"], landing - start,
                    f"t={flight:.2f}s, relative to launch")
                return checks
        # No live horizontal readout, but the range held at impact: the scene
        # measured it itself, at the step it landed.
        body = body_of(prediction, "vx") or body_of(prediction, "vy")
        held = labels.held("displacement_x", "impact", body)
        landed = readouts.get(held) if held else None
        if isinstance(landed, (int, float)):
            add("range", held, values["range"], landed, "held at impact")
            return checks

    if law in ("shm_period", "pendulum_period"):
        # How many cycles the chosen readout completes per period of the law.
        cycles = 1
        if law == "pendulum_period":
            # A pendulum passes its lowest point *twice* per swing, so height,
            # speed and kinetic energy all complete two cycles per period and
            # timing any of them reports half the true value. Horizontal
            # position completes exactly one cycle, so prefer it — but a spec
            # need not publish one, and the first generated pendulum did not.
            # Doubling is exact for the alternatives, not a correction factor.
            label = labels.by_quantity("position_x", "displacement_x")
            if label is None:
                label = labels.by_quantity("height", "position_y", "speed", "kinetic_energy")
                cycles = 2
        else:
            label = labels.oscillating()

        predicted = values.get("period")
        if label and isinstance(predicted, (int, float)):
            measured = _estimate_period(series, label)
            if measured is not None:
                add("period", label, predicted, measured * cycles,
                    "mean-crossings" if cycles == 1
                    else "mean-crossings, doubled (two cycles per swing)")
        # An oscillation too slow to complete a cycle inside the observation
        # window is not measurable, and saying so beats guessing.
        return checks

    if law == "archimedes":
        # The waterline is the prediction, and it is only meaningful once the
        # block has stopped bobbing — which is why the scenario reads at 8 s and
        # declares `expect_motion: false`.
        body = body_of(prediction, "mass")
        fraction = labels.by_quantity("submerged_fraction", body=body)
        if fraction and "submerged_fraction" in values and fraction in readouts:
            add("submerged_fraction", fraction, values["submerged_fraction"],
                readouts[fraction], "settled", scale=1.0)
        return checks

    if law == "orbital_period":
        # The orbital radius is the one readout that traces the orbit itself,
        # and it completes exactly one cycle per period — periapsis to
        # periapsis — so unlike a pendulum there is no doubling to undo.
        #
        # A circular orbit has no radius oscillation to time at all, which is
        # not a measurement failure but the definition of circular. There the
        # check is that the radius holds at `a` and the speed at the circular
        # speed: an orbit that decays or precesses out fails both, and one that
        # is being integrated correctly passes.
        body = body_of(prediction, "r0") or body_of(prediction, "v0")
        r_label = labels.radius(body)
        v_label = labels.orbital_speed(body)
        circular = bool((prediction.get("booleans") or {}).get("circular"))

        predicted_period = values.get("period")
        if r_label and not circular and isinstance(predicted_period, (int, float)):
            measured = _estimate_period(series, r_label)
            if measured is not None:
                add("period", r_label, predicted_period, measured, "mean-crossings")

        if circular:
            a = values.get("semi_major_axis")
            if r_label and isinstance(a, (int, float)) and r_label in readouts:
                add("semi_major_axis", r_label, a, readouts[r_label], "final", scale=a)
            speed = values.get("circular_speed")
            if v_label and isinstance(speed, (int, float)) and v_label in readouts:
                add("circular_speed", v_label, speed, readouts[v_label], "final", scale=speed)

        return checks

    if law == "momentum_conservation":
        # Measure just after impact. Left to run, rolling friction bleeds off
        # momentum and a correct simulation scores as wrong.
        v1_label = labels.velocity_of(body_of(prediction, "v1"))
        v2_label = labels.velocity_of(body_of(prediction, "v2"))
        p_label = labels.momentum()

        impact_t = _impact_time(series, v2_label)
        snapshot = _at_time(series, impact_t) if impact_t is not None else readouts
        at = f"t={impact_t:.2f}s (post-impact)" if impact_t is not None else "final"

        # A post-collision velocity of exactly zero is a legitimate prediction,
        # so residuals are judged against the speeds the scenario actually
        # involves rather than against zero.
        speed_scale = max(
            abs(values.get("v1_final", 0.0)), abs(values.get("v2_final", 0.0))
        )
        for quantity, label, scale in (
            ("v1_final", v1_label, speed_scale),
            ("v2_final", v2_label, speed_scale),
            ("momentum_initial", p_label, abs(values.get("momentum_initial", 0.0))),
        ):
            if label and quantity in values and label in snapshot:
                add(quantity, label, values[quantity], snapshot[label], at, scale=scale)
        if checks:
            return checks

    # Qualitative predictions: "does it slide" is the whole question for the
    # friction scenario, and no numeric comparison captures it.
    for name, expected_bool in (prediction.get("booleans") or {}).items():
        speeds = [
            v for label, v in readouts.items()
            if isinstance(v, (int, float)) and labels.by_quantity("speed") == label
        ]
        if not speeds:
            speeds = [v for label, v in readouts.items()
            if isinstance(v, (int, float)) and "speed" in label.lower()]
        if speeds:
            add(name, "speed", bool(expected_bool), any(abs(v) > 0.1 for v in speeds))

    return checks


def all_laws_agree(result: dict[str, Any]) -> bool | None:
    """True when every declared law's live check agrees, False when one
    differs, None when none was measured."""
    checks = [c for c in (result.get("law_checks") or []) if c]
    measured = [c for c in checks if c.get("status") != "measuring"]
    if not measured:
        return None
    return all(c.get("status") == "agrees" for c in measured)


def majority_all_laws(trials: list[tuple[dict[str, Any], dict[str, Any]]]) -> bool | None:
    verdicts = [v for v in (all_laws_agree(t[0]) for t in trials) if v is not None]
    if not verdicts:
        return None
    return sum(verdicts) * 2 > len(verdicts)


def majority_trial(
    trials: list[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The representative run, when a spec is scored more than once.

    Measurement is not deterministic. Repeated scoring of the same projectile
    specification occasionally produces an outlier trajectory --- one or two
    runs in five land 8-22% from theory while the rest sit under 2% --- so a
    single draw can report a correct simulation as wrong. The variance is in
    the simulation rather than in how the range is read: two independent
    estimators, sampling at the predicted flight time and detecting touchdown
    from the series, disagree with theory on exactly the same trials.

    A tie resolves against correctness, so a result that cannot be reproduced
    in a majority of trials is not claimed. Use an odd `--repeat` to avoid the
    question entirely.
    """
    rendered = [t for t in trials if t[0].get("rendered")]
    pool = rendered or trials

    passed = [t for t in pool if t[1].get("physics_ok")]
    failed = [t for t in pool if t[1].get("physics_scored") and not t[1].get("physics_ok")]
    if passed or failed:
        return (passed if len(passed) > len(failed) else failed)[0]
    return pool[0]


async def main_async(args: argparse.Namespace) -> None:
    selected = resolve_scenarios(getattr(args, "scenarios", None))
    tag = run_tag(args.strategy, args.condition, args.model, group_of(selected))
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise SystemExit(
            'playwright is not installed. Run:\n'
            '  pip install -e "backend[eval]" && playwright install chromium'
        )

    by_name = {s.name: s for s in all_scenarios(None)}

    if args.parity:
        # Parity mode: render the hand-authored reference specs. If these fail,
        # the renderer is wrong and no generated spec can be trusted.
        #
        # Driven by `REFERENCE_SCENARIOS` rather than by the scenarios' own
        # `held_out` flag. Those two agreed while the reference specs were
        # exactly the four seen scenarios, and stopped agreeing when `orbit`
        # was added: it is held out from the *prompt*, which says nothing about
        # whether the renderer can draw it. Filtering on `held_out` silently
        # dropped the one reference spec exercising a brand-new integration
        # path from the check whose whole job is to exercise it.
        from simchat.schema.examples import REFERENCE_SCENARIOS  # noqa: PLC0415

        jobs = [
            {"scenario": name, "strategy": "reference", "run": 0, "ok": True,
             "_reference": name}
            for name in REFERENCE_SCENARIOS
        ]
    else:
        jobs = list(read_jsonl(results_path(f"generation-{tag}.jsonl")))
        if args.scenarios:
            jobs = [j for j in jobs if j.get("scenario") in {s.name for s in selected}]
        # A diagram is drawn and checked by `score_diagram`, not run here.
        jobs = [j for j in jobs if j.get("kind") != "diagram"]
        if not jobs:
            raise SystemExit(
                f"no generation results for {tag}; run eval.run_generation first"
            )

    scored: list[dict[str, Any]] = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        context = await browser.new_context(viewport={"width": 1000, "height": 700})
        # When the app is gated (an AUTHOR_KEY is set), log the test browser in
        # with that key, exactly as a person would: it goes into the page's
        # storage under the name the frontend reads (`api/access.ts`). The key
        # comes from the same settings the backend uses and is never printed.
        from simchat.settings import get_settings  # noqa: PLC0415

        author_key = get_settings().author_key
        if author_key:
            await context.add_init_script(
                f"window.localStorage.setItem('simchat.accessKey', {json.dumps(author_key)});"
            )

        for job in jobs:
            scenario = by_name.get(job["scenario"])
            if scenario is None:
                continue
            if not scenario.expressible and not job.get("_reference"):
                # Out-of-domain: the correct outcome was to produce no spec, so
                # there is nothing to render and "did not render" would be
                # counted as a failure of the renderer. `score_fidelity` owns
                # these runs, where declining is the pass.
                continue

            url, html = None, None
            if job.get("_reference"):
                url = embed_url(args.base_url, scenario=job["_reference"])
            elif job.get("spec"):
                url = embed_url(args.base_url, spec=job["spec"])
            elif job.get("html"):
                # js strategy: a model-written document, assembled the way the
                # app assembles it before being loaded directly.
                html = with_import_map(job["html"])
            else:
                scored.append({**job, "rendered": False, "reason": "generation failed"})
                print(f"[{job['scenario']} run {job.get('run')}] skipped — no spec", flush=True)
                continue

            trials: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for _ in range(args.repeat):
                page = await context.new_page()
                try:
                    result = await run_in_browser(page, url, scenario.after_s, html=html)
                finally:
                    await page.close()
                trials.append((result, score_physics(result, scenario)))

            result, physics = majority_trial(trials)
            row = {
                "scenario": job["scenario"],
                "strategy": job.get("strategy", args.strategy),
                "run": job.get("run", 0),
                **{k: v for k, v in result.items() if k not in ("prediction", "series", "readout_defs")},
                "series_samples": len(result.get("series") or []),
                **physics,
                "trials": len(trials),
                "trials_rendered": sum(1 for t in trials if t[0].get("rendered")),
                "trials_physics_ok": sum(1 for t in trials if t[1].get("physics_ok")),
                # The renderer's own live check of every declared law, by
                # majority over the trials. The main law's verdict above is the
                # harness's independent measurement; this covers the others.
                "all_laws_ok": majority_all_laws(trials),
            }
            scored.append(row)

            mark = "ok " if row.get("rendered") else "RENDER-FAIL"
            phys = (
                "physics ok" if row.get("physics_ok")
                else ("physics FAIL" if row.get("physics_scored") else "physics n/a")
            )
            spread = (
                f"  [{row['trials_physics_ok']}/{row['trials']} trials]"
                if args.repeat > 1 and row.get("physics_scored") else ""
            )
            print(f"[{job['scenario']} run {job.get('run')}] {mark} {phys}{spread}", flush=True)

        await browser.close()

    suffix = "parity" if args.parity else tag
    path = results_path(f"render-{suffix}.jsonl")
    if args.scenarios and not args.parity:
        # Score only the named scenarios and keep every other row as it was,
        # so extending a finished run cannot move an existing verdict.
        merge_jsonl(path, scored, {s.name for s in selected})
    else:
        write_jsonl(path, scored)

    rendered = sum(1 for s in scored if s.get("rendered"))
    checked = [s for s in scored if s.get("physics_scored")]
    correct = sum(1 for s in checked if s.get("physics_ok"))

    print(f"\nrender + physics ({suffix})")
    print(f"  render success     : {percent(rendered, len(scored))}")
    print(f"  physical correctness: {percent(correct, len(checked))}")
    print(f"\n-> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["json", "js"], default="json")
    parser.add_argument(
        "--scenarios", nargs="*", default=None,
        help="score only these scenarios and merge them into the existing file",
    )
    parser.add_argument("--base-url", default="http://localhost:5173")
    parser.add_argument(
        "--parity",
        action="store_true",
        help="render the four reference specs instead of generated ones",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="score each spec this many times and report the majority verdict; "
             "use an odd number (3 is enough to absorb the outlier trajectories "
             "that make a single draw unstable)",
    )
    add_condition_arg(parser)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
