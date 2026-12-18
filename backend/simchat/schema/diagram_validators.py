"""Validation for `DiagramSpec`, in the same three tiers as a scene's.

Tier A  schema     the payload parses as a `DiagramSpec`.
Tier B  buildable  every reference resolves (no vector chained to itself),
                   each vector, curve and readout has what its kind needs,
                   sliders bind to numbers, and the drawing stays inside the
                   axes at every slider's extremes.
Tier C  agreement  each value the model claims for its declared relation
                   (`expected_math[].claimed`) matches the hand-written
                   formula in `simchat.physics.vectors`.

Tier C is where the model's physics is checked. The renderer computes every
number a student reads from the same formulas, so a drawn readout cannot be
wrong; what can be wrong is the explanation the model writes around it, and
the claimed values are how that is held to the formula.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import ValidationError

from simchat.physics import vectors
from simchat.schema.diagram import (
    DiagramSpec,
    diagram_path_exists,
    resolve_diagram_path,
    set_diagram_path,
)
from simchat.schema.validators import SpecIssue, ValidationReport

#: The values each relation gives, and so the names a claim may use.
CLAIMABLE = {
    "vector_sum": {"dx", "dy", "magnitude", "angle_deg"},
    "path_vs_displacement": {"path_length", "displacement", "angle_deg"},
    "components": {"x", "y", "magnitude", "angle_deg"},
    "uniform_acceleration": {"stop_time", "stop_distance", "position", "velocity"},
}

#: How much of the axes' span may be left to slack before content counts as
#: outside: arrowheads and labels sit a little past an exact endpoint.
AXIS_SLACK = 0.02


def validate_diagram(payload: dict[str, Any] | DiagramSpec) -> ValidationReport:
    if isinstance(payload, DiagramSpec):
        spec = payload
    else:
        try:
            spec = DiagramSpec.model_validate(payload)
        except ValidationError as exc:
            return ValidationReport(issues=[
                SpecIssue("A", "schema", ".".join(str(p) for p in e["loc"]) or "<root>", e["msg"])
                for e in exc.errors()
            ])

    issues = _tier_b(spec)
    if not any(i.severity == "error" for i in issues):
        issues += _tier_c(spec)
    report = ValidationReport(issues=issues)
    if report.ok:
        report.spec = spec  # type: ignore[assignment]
    return report


# ── tier B ─────────────────────────────────────────────────────────────


def _tier_b(spec: DiagramSpec) -> list[SpecIssue]:
    issues: list[SpecIssue] = []

    for name in ("points", "vectors", "angles", "curves"):
        ids = [item.id for item in getattr(spec, name)]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            issues.append(SpecIssue("B", "duplicate_id", name,
                f"{name} ids {dupes} are used more than once.", "Give every item its own id."))

    if not (spec.points or spec.vectors or spec.curves):
        issues.append(SpecIssue("B", "diagram_empty", "<root>",
            "the diagram draws nothing.", "Add the vectors, points or curves the request is about."))

    try:
        g = vectors.resolve(spec)
    except vectors.GeometryError as exc:
        issues.append(SpecIssue("B", "diagram_reference", "vectors", str(exc),
            "A tail is a point id, `head:<vector id>` or null for the origin; "
            "`between` needs `start` and `end`; `sum` lists other vectors in `of`."))
        return issues

    vector_ids = set(g.vectors)
    for i, a in enumerate(spec.angles):
        bad = [r for r in a.between if r not in vector_ids and r not in ("axis:x", "axis:y", "axis:-x", "axis:-y")]
        if len(a.between) != 2 or bad:
            issues.append(SpecIssue("B", "angle_reference", f"angles[{i}].between",
                f"an angle needs two directions; {bad or a.between} do not resolve.",
                "Use two vector ids, or a vector id and an axis: `axis:x`, `axis:y`, `axis:-x`, `axis:-y`."))

    for i, c in enumerate(spec.curves):
        missing = _curve_missing(c)
        if missing:
            issues.append(SpecIssue("B", "curve_incomplete", f"curves[{i}]",
                f"a `{c.kind}` curve needs {missing}.", "Fill in the fields its kind uses."))

    for i, r in enumerate(spec.readouts):
        try:
            vectors.readout_value(spec, g, r)
        except (vectors.GeometryError, KeyError) as exc:
            issues.append(SpecIssue("B", "readout_uncomputable", f"readouts[{i}]", str(exc),
                "Point `of` at what the quantity is about: one vector, several legs, "
                "two points or vector heads, or one curve with `at`."))

    issues += _control_issues(spec)
    issues += _axes_issues(spec, g)

    if not spec.expected_math:
        issues.append(SpecIssue("B", "no_expected_math", "expected_math",
            "the diagram declares no relation.",
            "State the relation it shows (vector_sum, path_vs_displacement, "
            "components, uniform_acceleration) and the values you claim for it.",
            severity="warning"))
    return issues


def _curve_missing(c) -> list[str]:
    need = {
        "line": ["slope", "intercept"],
        "kinematics": ["v0", "a", "quantity"],
    }.get(c.kind, [])
    missing = [f for f in need if getattr(c, f) is None]
    if c.kind == "polynomial" and not c.coefficients:
        missing.append("coefficients")
    if c.kind == "data" and len(c.points) < 2:
        missing.append("at least two points")
    return missing


def _control_issues(spec: DiagramSpec) -> list[SpecIssue]:
    issues: list[SpecIssue] = []
    for i, control in enumerate(spec.controls):
        where = f"controls[{i}]"
        if not diagram_path_exists(spec, control.bind):
            issues.append(SpecIssue("B", "bind_unresolved", f"{where}.bind",
                f"{control.bind!r} does not address a field of this diagram.",
                "Bind to a number by id, e.g. `vectors.east.dx` or `curves.motion.a`."))
            continue
        value = resolve_diagram_path(spec, control.bind)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            issues.append(SpecIssue("B", "bind_not_numeric", f"{where}.bind",
                f"{control.bind!r} is {type(value).__name__}, not a number.",
                "Sliders bind to numeric fields."))
            continue
        lo, hi = control.min, control.max
        if lo is not None and hi is not None:
            if lo >= hi:
                issues.append(SpecIssue("B", "control_range_invalid", where,
                    f"min ({lo}) >= max ({hi}).", "Give the slider an increasing range."))
            elif not lo - 1e-3 * (hi - lo) <= float(value) <= hi + 1e-3 * (hi - lo):
                issues.append(SpecIssue("B", "control_value_outside_range", where,
                    f"current value {value} is outside [{lo}, {hi}].",
                    "Widen the range or move the value inside it."))
    return issues


def _axes_issues(spec: DiagramSpec, g: vectors.Geometry) -> list[SpecIssue]:
    """Content must stay inside fixed axes at the default and at every
    slider's extremes; a leg dragged to its maximum should not leave the plot."""
    issues: list[SpecIssue] = []
    for axis_name in ("x", "y"):
        axis = getattr(spec.axes, axis_name)
        if axis.min is not None and axis.max is not None and axis.min >= axis.max:
            issues.append(SpecIssue("B", "axis_range_invalid", f"axes.{axis_name}",
                f"min ({axis.min}) >= max ({axis.max}).", "Give the axis an increasing range."))
            return issues

    variants = [(None, spec, g)]
    for control in spec.controls:
        for end in (control.min, control.max):
            if end is None or not diagram_path_exists(spec, control.bind):
                continue
            try:
                moved = set_diagram_path(spec, control.bind, end)
                variants.append((f"{control.bind} = {end:g}", moved, vectors.resolve(moved)))
            except (vectors.GeometryError, ValueError, TypeError):
                continue

    for setting, s, geom in variants:
        box = vectors.extent(s, geom)
        if box is None:
            continue
        for axis_name, lo, hi in (("x", box[0], box[1]), ("y", box[2], box[3])):
            axis = getattr(s.axes, axis_name)
            if axis.min is None or axis.max is None:
                continue
            slack = AXIS_SLACK * (axis.max - axis.min)
            if lo < axis.min - slack or hi > axis.max + slack:
                at = f" at {setting}" if setting else ""
                issues.append(SpecIssue("B", "content_outside_axes", f"axes.{axis_name}",
                    f"the drawing spans {lo:g}..{hi:g} along {axis_name}{at}, beyond the "
                    f"axis range {axis.min:g}..{axis.max:g}.",
                    "Widen the axis range to hold every slider setting, or leave min "
                    "and max null to fit the content."))
                return issues
    return issues


# ── tier C ─────────────────────────────────────────────────────────────


def _tier_c(spec: DiagramSpec) -> list[SpecIssue]:
    issues: list[SpecIssue] = []
    g = vectors.resolve(spec)
    for i, m in enumerate(spec.expected_math):
        where = f"expected_math[{i}]"
        try:
            values = vectors.predict(spec, g, m)
        except vectors.GeometryError as exc:
            issues.append(SpecIssue("C", "relation_inapplicable", where, str(exc),
                "Point `of` at the vectors (or the kinematics curve) the relation is about."))
            continue
        allowed = CLAIMABLE[m.law]
        for claim in m.claimed:
            if claim.name not in allowed:
                issues.append(SpecIssue("C", "claim_unknown", f"{where}.claimed",
                    f"{m.law} gives no value {claim.name!r}.",
                    f"Claim one of {sorted(allowed)}."))
                continue
            if claim.name not in values:
                issues.append(SpecIssue("C", "claim_not_applicable", f"{where}.claimed",
                    f"{claim.name!r} does not exist here (for example a stop that never "
                    "happens, or a curve without x_max).",
                    "Remove the claim, or change the diagram so the value exists."))
                continue
            expected = values[claim.name]
            if not _agrees(claim.name, claim.value, expected, m.tolerance):
                issues.append(SpecIssue("C", "claim_contradicts_formula", f"{where}.claimed",
                    f"{claim.name} is claimed as {claim.value:g}, but the formula gives "
                    f"{expected:.4g} for this diagram.",
                    "Correct the claimed value and the explanation that states it, or "
                    "change the diagram if it is the drawing that is wrong."))
    return issues


def _agrees(name: str, claimed: float, expected: float, tolerance: float) -> bool:
    if name == "angle_deg":
        diff = (claimed - expected + 180.0) % 360.0 - 180.0
        return abs(diff) <= max(0.1, tolerance * 360.0 / (2 * math.pi))
    scale = max(abs(expected), 1e-9)
    return abs(claimed - expected) <= max(tolerance * scale, 1e-6)
