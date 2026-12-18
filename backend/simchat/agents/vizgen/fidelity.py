"""Does the diagram show what the student asked for?

The diagram counterpart of `agents.simgen.fidelity`, sharing its model call
(`judge_text`) and its three verdicts. Only what the renderer can draw differs,
and so the capabilities the judge is told about.
"""

from __future__ import annotations

from simchat.agents.simgen.fidelity import FidelityVerdict, judge_text
from simchat.physics import vectors
from simchat.schema.diagram import DiagramSpec

CAPABILITIES = """\
The renderer draws static 2D diagrams, which the student changes with sliders:

- points, and vectors given by components, by magnitude and direction, between
  two points, or as the sum of other vectors, each starting at a point or at
  the tip of another, so the legs of a route chain and their resultant is
  drawn;
- dashed components of a vector, angle marks between vectors or against an
  axis, labels;
- axes with units and a grid, at equal scale for maps and vector diagrams;
- graphs of a line, a polynomial, given data points, and position, velocity
  or acceleration against time at constant acceleration;
- readouts of magnitudes, directions, components, path lengths (lengths of
  legs added), distances between points, and a curve's value at a point.

It cannot animate motion, simulate forces acting over time or collisions,
draw fields, field lines or wave patterns, plot data the request does not
give, or draw anything in 3D."""

_SYSTEM = f"""You check whether a generated 2D physics diagram shows what a \
student actually asked for.

You are given the student's request and a description of the diagram that \
was built. Decide which of three cases holds.

- `matches` — the diagram shows the physics or geometry the student asked \
about, at the numbers asked for. Judge the content, not the styling.
- `wrong_scenario` — what was asked for can be drawn with the capabilities \
below, but the diagram shows something else, or leaves out a quantity the \
request asks to see.
- `not_expressible` — the request needs something the renderer cannot draw, \
so no correct diagram exists for it.

{CAPABILITIES}

Ask whether *any* diagram built from these capabilities would satisfy the \
request; if none would, the verdict is `not_expressible`, however close the \
attempt looks. A request for an animation or a simulation of motion is \
`not_expressible` here, even when a still picture of it is close: a \
different part of the system builds simulations.

In `requested_physics`, name what the student asked for in a few words. \
Write `reason` in one sentence, addressed to the engineer reading the trace. \
**Write both fields in English, whatever language the request was in.**"""


def describe(spec: DiagramSpec) -> str:
    """The diagram as the judge sees it: what is drawn and what it reads."""
    g = vectors.resolve(spec)
    lines = [f"Title: {spec.title}"]
    ax = spec.axes
    lines.append(
        f"Axes: x = {ax.x.label} ({ax.x.unit or 'no unit'}), y = {ax.y.label} "
        f"({ax.y.unit or 'no unit'}), {'equal scale' if ax.equal_scale else 'independent scales'}."
    )
    for p in spec.points:
        lines.append(f"Point {p.id} at ({p.x:g}, {p.y:g}){f', labelled {p.label!r}' if p.label else ''}.")
    for v in spec.vectors:
        t, (dx, dy) = g.tails[v.id], g.vectors[v.id]
        what = f"sum of {', '.join(v.of)}" if v.kind == "sum" else v.kind
        lines.append(
            f"Vector {v.id} ({what}{f', {v.label!r}' if v.label else ''}): from ({t[0]:g}, {t[1]:g}) "
            f"by ({dx:.4g}, {dy:.4g}), length {vectors.magnitude((dx, dy)):.4g} at "
            f"{vectors.angle_deg((dx, dy)):.4g}°."
        )
    for a in spec.angles:
        lines.append(f"Angle mark between {' and '.join(a.between)}{f', {a.label!r}' if a.label else ''}.")
    for c in spec.curves:
        lines.append(f"Curve {c.id}: {c.kind}{f' ({c.quantity} against time)' if c.quantity else ''}"
                     f"{f', {c.label!r}' if c.label else ''}.")
    for r in spec.readouts:
        lines.append(f"Readout {r.label!r}: {r.quantity} of {', '.join(r.of)} = "
                     f"{vectors.readout_value(spec, g, r):.4g}{f' {r.unit}' if r.unit else ''}.")
    for c in spec.controls:
        lines.append(f"Slider {c.label!r} on {c.bind}, from {c.min} to {c.max}.")
    for m in spec.expected_math:
        lines.append("Declared relation: " + vectors.statement(m, vectors.predict(spec, g, m)))
    lines.append(f"Explanation shown to the student:\n{spec.explanation}")
    return "\n".join(lines)


async def judge(
    request: str,
    spec: DiagramSpec,
    *,
    conversation: str | None = None,
    deployment: str | None = None,
) -> FidelityVerdict:
    return await judge_text(
        request, describe(spec), system=_SYSTEM, built="Diagram that was built",
        conversation=conversation, deployment=deployment,
    )
