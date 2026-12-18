"""The arithmetic of a diagram: where each vector starts and ends, the numbers
its readouts show, and the values its declared relation predicts.

Written by hand, like `analytic.py`, and mirrored in
`frontend/src/diagram/geometry.ts`; the numerical suite runs the same cases
through both. The model never computes a number a student reads off a
diagram: it places the vectors, and these functions do the rest.

Directions are counter-clockwise from +x in degrees, so on a map with x east
and y north, `angle_deg` of a displacement is its angle north of east.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from simchat.schema.diagram import Curve, DiagramMath, DiagramReadout, DiagramSpec, Vector


class GeometryError(ValueError):
    """A reference does not resolve, or vectors refer to each other in a loop."""


Vec2 = tuple[float, float]


@dataclass
class Geometry:
    """Every vector's tail and components, resolved once."""

    tails: dict[str, Vec2] = field(default_factory=dict)
    vectors: dict[str, Vec2] = field(default_factory=dict)
    points: dict[str, Vec2] = field(default_factory=dict)

    def head(self, vid: str) -> Vec2:
        t, v = self.tails[vid], self.vectors[vid]
        return (t[0] + v[0], t[1] + v[1])

    def anchor(self, ref: str | None) -> Vec2:
        """A point id, `head:<vector>`, `tail:<vector>`, or null for the origin."""
        if ref is None or ref == "":
            return (0.0, 0.0)
        if ref.startswith("head:"):
            return self.head(ref[5:])
        if ref.startswith("tail:"):
            return self.tails[ref[5:]]
        if ref in self.points:
            return self.points[ref]
        raise GeometryError(f"{ref!r} is not a point or a vector's head or tail")


def resolve(spec: DiagramSpec) -> Geometry:
    """Resolve every vector, following `head:` chains and sums.

    Raises `GeometryError` on a reference that does not exist or a loop (a
    vector whose tail is the head of a vector that starts at its own head).
    """
    g = Geometry(points={p.id: (p.x, p.y) for p in spec.points})
    by_id = {v.id: v for v in spec.vectors}
    resolving: set[str] = set()

    def anchor(ref: str | None) -> Vec2:
        if ref and (ref.startswith("head:") or ref.startswith("tail:")):
            vid = ref[5:]
            if vid not in by_id:
                raise GeometryError(f"{ref!r}: no vector {vid!r}")
            solve(vid)
        return g.anchor(ref)

    def solve(vid: str) -> None:
        if vid in g.vectors:
            return
        if vid in resolving:
            raise GeometryError(f"vectors refer to each other in a loop through {vid!r}")
        resolving.add(vid)
        v = by_id[vid]
        if v.kind == "between":
            start, end = anchor(v.start), anchor(v.end)
            g.tails[vid] = start
            g.vectors[vid] = (end[0] - start[0], end[1] - start[1])
        else:
            g.tails[vid] = anchor(v.tail)
            g.vectors[vid] = _components(v, by_id, solve, g)
        resolving.discard(vid)

    for v in spec.vectors:
        solve(v.id)
    return g


def _components(v: Vector, by_id: dict[str, Vector], solve, g: Geometry) -> Vec2:
    if v.kind == "components":
        if v.dx is None or v.dy is None:
            raise GeometryError(f"vector {v.id!r} needs dx and dy")
        return (v.dx, v.dy)
    if v.kind == "polar":
        if v.magnitude is None or v.angle_deg is None:
            raise GeometryError(f"vector {v.id!r} needs magnitude and angle_deg")
        a = math.radians(v.angle_deg)
        return (v.magnitude * math.cos(a), v.magnitude * math.sin(a))
    # sum
    if not v.of:
        raise GeometryError(f"vector {v.id!r} sums nothing")
    sx = sy = 0.0
    for other in v.of:
        if other not in by_id:
            raise GeometryError(f"vector {v.id!r} sums {other!r}, which does not exist")
        if other == v.id:
            raise GeometryError(f"vector {v.id!r} sums itself")
        solve(other)
        sx += g.vectors[other][0]
        sy += g.vectors[other][1]
    return (sx, sy)


def magnitude(v: Vec2) -> float:
    return math.hypot(v[0], v[1])


def angle_deg(v: Vec2) -> float:
    """Counter-clockwise from +x, in (-180, 180]."""
    return math.degrees(math.atan2(v[1], v[0]))


# ── curves ─────────────────────────────────────────────────────────────


def curve_value(curve: Curve, x: float) -> float:
    if curve.kind == "line":
        return (curve.slope or 0.0) * x + (curve.intercept or 0.0)
    if curve.kind == "polynomial":
        return sum(c * x**i for i, c in enumerate(curve.coefficients))
    if curve.kind == "kinematics":
        x0, v0, a = curve.x0 or 0.0, curve.v0 or 0.0, curve.a or 0.0
        t = x
        stop = _stop_time(curve)
        if stop is not None and t > stop:
            # At rest from the stop on (see `Curve.stops_at_rest`).
            if curve.quantity in ("velocity", "acceleration"):
                return 0.0
            return x0 + v0 * stop + 0.5 * a * stop * stop
        if curve.quantity == "velocity":
            return v0 + a * t
        if curve.quantity == "acceleration":
            return a
        return x0 + v0 * t + 0.5 * a * t * t
    # data: piecewise linear between the given points
    pts = sorted(curve.points, key=lambda p: p.x)
    if not pts:
        raise GeometryError(f"curve {curve.id!r} has no data points")
    if x <= pts[0].x:
        return pts[0].y
    for a_, b_ in zip(pts, pts[1:]):
        if x <= b_.x:
            f = (x - a_.x) / (b_.x - a_.x) if b_.x != a_.x else 0.0
            return a_.y + f * (b_.y - a_.y)
    return pts[-1].y


def _stop_time(curve: Curve) -> float | None:
    """When a decelerating `kinematics` curve that stops at rest comes to rest."""
    v0, a = curve.v0 or 0.0, curve.a or 0.0
    if curve.kind != "kinematics" or not curve.stops_at_rest or a == 0 or v0 * a >= 0:
        return None
    return -v0 / a


# ── readouts and predictions ───────────────────────────────────────────


def readout_value(spec: DiagramSpec, g: Geometry, r: DiagramReadout) -> float:
    """The number a readout shows. Raises `GeometryError` if it cannot be computed."""
    def one_vector() -> Vec2:
        if len(r.of) != 1 or r.of[0] not in g.vectors:
            raise GeometryError(f"readout {r.label!r} needs one vector in `of`")
        return g.vectors[r.of[0]]

    q = r.quantity
    if q == "magnitude":
        return magnitude(one_vector())
    if q == "angle_deg":
        return angle_deg(one_vector())
    if q == "x_component":
        return one_vector()[0]
    if q == "y_component":
        return one_vector()[1]
    if q == "path_length":
        missing = [vid for vid in r.of if vid not in g.vectors]
        if not r.of or missing:
            raise GeometryError(f"readout {r.label!r}: unknown vectors {missing or 'none given'}")
        return sum(magnitude(g.vectors[vid]) for vid in r.of)
    if q == "distance":
        if len(r.of) != 2:
            raise GeometryError(f"readout {r.label!r} needs two points in `of`")
        a, b = g.anchor(r.of[0]), g.anchor(r.of[1])
        return math.hypot(b[0] - a[0], b[1] - a[1])
    # value_at
    curves = {c.id: c for c in spec.curves}
    if len(r.of) != 1 or r.of[0] not in curves or r.at is None:
        raise GeometryError(f"readout {r.label!r} needs one curve in `of` and `at`")
    return curve_value(curves[r.of[0]], r.at)


def predict(spec: DiagramSpec, g: Geometry, m: DiagramMath) -> dict[str, float]:
    """The values a declared relation gives, by its formula."""
    if m.law in ("vector_sum", "path_vs_displacement"):
        missing = [vid for vid in m.of if vid not in g.vectors]
        if not m.of or missing:
            raise GeometryError(f"{m.law}: unknown vectors {missing or 'none given'}")
        sx = sum(g.vectors[vid][0] for vid in m.of)
        sy = sum(g.vectors[vid][1] for vid in m.of)
        if m.law == "vector_sum":
            return {"dx": sx, "dy": sy, "magnitude": math.hypot(sx, sy), "angle_deg": angle_deg((sx, sy))}
        return {
            "path_length": sum(magnitude(g.vectors[vid]) for vid in m.of),
            "displacement": math.hypot(sx, sy),
            "angle_deg": angle_deg((sx, sy)),
        }
    if m.law == "components":
        if len(m.of) != 1 or m.of[0] not in g.vectors:
            raise GeometryError("components: needs one vector in `of`")
        v = g.vectors[m.of[0]]
        return {"x": v[0], "y": v[1], "magnitude": magnitude(v), "angle_deg": angle_deg(v)}
    # uniform_acceleration
    curves = {c.id: c for c in spec.curves}
    if len(m.of) != 1 or m.of[0] not in curves or curves[m.of[0]].kind != "kinematics":
        raise GeometryError("uniform_acceleration: needs one kinematics curve in `of`")
    c = curves[m.of[0]]
    x0, v0, a = c.x0 or 0.0, c.v0 or 0.0, c.a or 0.0
    out: dict[str, float] = {}
    if a != 0 and v0 * a < 0:
        out["stop_time"] = -v0 / a
        out["stop_distance"] = v0 * v0 / (2 * abs(a))
    if c.x_max is not None:
        out["position"] = curve_value(c.model_copy(update={"quantity": "position"}), c.x_max)
        out["velocity"] = curve_value(c.model_copy(update={"quantity": "velocity"}), c.x_max)
    return out


def statement(m: DiagramMath, values: dict[str, float]) -> str:
    """The prediction in words, shown as the diagram's Theory line."""
    def f(name: str, unit: str = "") -> str:
        v = values.get(name)
        return "—" if v is None else f"{v:.3g}{unit}" if abs(v) < 1e-3 or abs(v) >= 1e4 else f"{v:.2f}{unit}"

    if m.law == "vector_sum":
        return (f"Resultant = sum of {', '.join(m.of)}: ({f('dx')}, {f('dy')}), "
                f"|R| = {f('magnitude')} at {f('angle_deg', '°')}.")
    if m.law == "path_vs_displacement":
        return (f"Path length = sum of the legs' lengths = {f('path_length')}; "
                f"displacement = length of their sum = {f('displacement')} at {f('angle_deg', '°')}.")
    if m.law == "components":
        return (f"Components: x = |v| cos θ = {f('x')}, y = |v| sin θ = {f('y')} "
                f"(|v| = {f('magnitude')}, θ = {f('angle_deg', '°')}).")
    parts = []
    if "stop_time" in values:
        parts.append(f"stops after t = −v₀/a = {f('stop_time', ' s')}, "
                     f"having covered v₀²/(2|a|) = {f('stop_distance')}")
    if "position" in values:
        parts.append(f"at the end of the graph x = {f('position')}, v = {f('velocity')}")
    return "Uniform acceleration: " + ("; ".join(parts) or "x = x₀ + v₀t + ½at²") + "."


# ── extent ─────────────────────────────────────────────────────────────


def extent(spec: DiagramSpec, g: Geometry) -> tuple[float, float, float, float] | None:
    """The box (x_min, x_max, y_min, y_max) holding every point, vector end
    and curve sample, or None for an empty diagram."""
    xs: list[float] = []
    ys: list[float] = []

    def add(p: Vec2) -> None:
        xs.append(p[0])
        ys.append(p[1])

    for p in g.points.values():
        add(p)
    for vid in g.vectors:
        add(g.tails[vid])
        add(g.head(vid))
    for c in spec.curves:
        for x in _curve_xs(c, spec):
            add((x, curve_value(c, x)))
    if not xs:
        return None
    return min(xs), max(xs), min(ys), max(ys)


def _curve_xs(c: Curve, spec: DiagramSpec) -> Iterable[float]:
    if c.kind == "data":
        return [p.x for p in c.points]
    lo = c.x_min if c.x_min is not None else spec.axes.x.min
    hi = c.x_max if c.x_max is not None else spec.axes.x.max
    if lo is None or hi is None or hi <= lo:
        return []
    return [lo + (hi - lo) * i / 50 for i in range(51)]
