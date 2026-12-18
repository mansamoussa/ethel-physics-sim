"""`DiagramSpec`: the contract for a 2D diagram, as `SimulationSpec` is for a scene.

A reviewer asked for a top-down diagram of a hiker walking 300 m east and then
400 m north, with the displacement and its angle north of east, and sliders on
both legs. Nothing moves in that, so it is not a simulation; the system had no
answer but prose, and the chat model wrote an HTML page instead. This is the
answer: the model describes the diagram in this schema, a fixed SVG renderer
draws it, and the numbers the diagram shows are computed by hand-written
formulas (`simchat.physics.vectors`), never by the model.

The same design notes as `spec.py` apply. Fields are flat and nullable rather
than discriminated unions, because strict structured output handles that more
reliably and the validator recovers the invariants. Lists are addressed by `id`
in dotted paths (`vectors.east.dx`), so a slider can bind to any number in the
diagram, and the paths are resolved by the same walker as a scene's.

What a diagram can hold:

- points with labels;
- vectors, given by components, by magnitude and angle, between two points,
  or as the sum of other vectors, each starting at a point or at the head of
  another vector, so legs of a route chain;
- angle marks between two vectors, or a vector and an axis;
- curves from fixed families (a line, a polynomial, motion at constant
  acceleration, given data points), computed by our formulas;
- readouts of magnitudes, angles, components, path lengths and distances;
- `expected_math`: the relation the diagram shows, and the values the model
  claims for it, which the validator checks against the formula.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from simchat.schema.spec import Control, PathError, _walk

DIAGRAM_VERSION = 1

#: Lists whose next path segment is an `id`, as `_ID_LISTS` is for a scene.
#: Mirrored by `DIAGRAM_ID_LISTS` in `frontend/src/diagram/paths.ts`.
DIAGRAM_ID_LISTS = ("points", "vectors", "angles", "curves")

VectorKind = Literal["components", "polar", "between", "sum"]
CurveKind = Literal["line", "polynomial", "kinematics", "data"]
KinematicQuantity = Literal["position", "velocity", "acceleration"]
DiagramQuantity = Literal[
    "magnitude",
    "angle_deg",
    "x_component",
    "y_component",
    "path_length",
    "distance",
    "value_at",
]
DiagramLaw = Literal["vector_sum", "path_vs_displacement", "components", "uniform_acceleration"]


class Axis(BaseModel):
    label: str
    unit: str | None = None
    min: float | None = None
    """Null: chosen from the content."""
    max: float | None = None


class Axes(BaseModel):
    x: Axis
    y: Axis
    equal_scale: bool = False
    """One unit is the same length on both axes, as a map or a vector diagram
    needs; a graph of position against time usually does not."""
    grid: bool = True


class Point(BaseModel):
    id: str
    x: float = 0.0
    y: float = 0.0
    label: str | None = None


class Vector(BaseModel):
    """An arrow. Where it starts is `tail`: a point's id, `head:<vector id>`
    (the tip of another vector, so the legs of a route chain), or null for the
    origin. What it is depends on `kind`:

    - `components`: `dx`, `dy`;
    - `polar`: `magnitude` and `angle_deg`, counter-clockwise from +x;
    - `between`: from point `start` to point `end` (either may be
      `head:<vector id>`), ignoring `tail`;
    - `sum`: the vectors in `of`, added tip to tail, from `tail`.
    """

    id: str
    kind: VectorKind
    tail: str | None = None
    dx: float | None = None
    dy: float | None = None
    magnitude: float | None = None
    angle_deg: float | None = None
    start: str | None = None
    end: str | None = None
    of: list[str] = Field(default_factory=list)
    label: str | None = None
    color: str = "#2563eb"
    dashed: bool = False
    show_components: bool = False
    """Dashed x and y components drawn from the tail."""
    show_magnitude: bool = False
    """The length written beside the arrow."""


class AngleMark(BaseModel):
    """An arc between two directions: vector ids, or an axis direction
    (`axis:x`, `axis:y`, `axis:-x`, `axis:-y`; the last two point down and left)."""

    id: str
    between: list[str]
    label: str | None = None


class DataPoint(BaseModel):
    x: float
    y: float


class Curve(BaseModel):
    """A plotted curve from a fixed family, computed by our formulas:

    - `line`: y = slope·x + intercept;
    - `polynomial`: y = c₀ + c₁x + c₂x² + … (`coefficients`);
    - `kinematics`: motion at constant acceleration, x₀, v₀, a, plotting
      `quantity` (position, velocity or acceleration) against time, and
      holding at rest after a stop when `stops_at_rest`;
    - `data`: the given `points`, joined.

    Drawn from `x_min` to `x_max` (null: the axis range).
    """

    id: str
    kind: CurveKind
    slope: float | None = None
    intercept: float | None = None
    coefficients: list[float] = Field(default_factory=list)
    x0: float | None = None
    v0: float | None = None
    a: float | None = None
    quantity: KinematicQuantity | None = None
    stops_at_rest: bool = False
    """`kinematics` only: the body stays at rest once its speed reaches zero,
    as a braking car does. Without it the motion carries on through zero and
    reverses, as a ball thrown upward does; drawn for a braking car, that line
    ran on to -15 m/s as if it had started reversing."""
    points: list[DataPoint] = Field(default_factory=list)
    x_min: float | None = None
    x_max: float | None = None
    label: str | None = None
    color: str = "#2563eb"


class DiagramReadout(BaseModel):
    """A number computed from the diagram and shown beside it.

    `of` names what it is about: one vector for `magnitude`, `angle_deg`,
    `x_component`, `y_component`; several for `path_length` (their lengths
    added); two points or vector heads for `distance`; one curve for
    `value_at`, at `at`.
    """

    label: str
    quantity: DiagramQuantity
    of: list[str]
    at: float | None = None
    unit: str | None = None


class ClaimedValue(BaseModel):
    """A value the explanation states, given so the validator can check it."""

    name: str
    value: float


class DiagramMath(BaseModel):
    """The relation the diagram shows, and what the model says it gives.

    - `vector_sum`: `of` the vectors added; values `dx`, `dy`, `magnitude`,
      `angle_deg` of the resultant;
    - `path_vs_displacement`: `of` the legs of a route; values `path_length`
      (their lengths added), `displacement` (length of their sum),
      `angle_deg` (its direction);
    - `components`: `of` one vector; values `x`, `y`, `magnitude`, `angle_deg`;
    - `uniform_acceleration`: `of` one `kinematics` curve; values
      `stop_time` and `stop_distance` when it decelerates to rest, and
      `position` and `velocity` at the curve's `x_max`.

    `claimed` lists the values the explanation states. Each is compared with
    the formula, within `tolerance`, so a slip in the model's arithmetic is a
    caught error, not a sentence a student reads.
    """

    law: DiagramLaw
    of: list[str]
    claimed: list[ClaimedValue] = Field(default_factory=list)
    tolerance: float = 0.01


class DiagramSpec(BaseModel):
    version: Literal[1] = DIAGRAM_VERSION
    title: str
    explanation: str = Field(
        description="Markdown with LaTeX, shown above the diagram. Explains the physics."
    )
    axes: Axes
    points: list[Point] = Field(default_factory=list)
    vectors: list[Vector] = Field(default_factory=list)
    angles: list[AngleMark] = Field(default_factory=list)
    curves: list[Curve] = Field(default_factory=list)
    controls: list[Control] = Field(default_factory=list)
    """Sliders bound by dotted path into this diagram (`vectors.east.dx`,
    `curves.motion.a`). The renderer redraws on every change."""
    readouts: list[DiagramReadout] = Field(default_factory=list)
    expected_math: list[DiagramMath] = Field(default_factory=list)


# ── dotted paths ───────────────────────────────────────────────────────


def resolve_diagram_path(diagram: DiagramSpec | dict[str, Any], path: str) -> Any:
    root = diagram.model_dump() if isinstance(diagram, DiagramSpec) else diagram
    container, key = _walk(root, path, DIAGRAM_ID_LISTS)
    return container[key]


def set_diagram_path(diagram: DiagramSpec, path: str, value: Any) -> DiagramSpec:
    data = diagram.model_dump()
    container, key = _walk(data, path, DIAGRAM_ID_LISTS)
    container[key] = value
    return DiagramSpec.model_validate(data)


def diagram_path_exists(diagram: DiagramSpec | dict[str, Any], path: str) -> bool:
    try:
        resolve_diagram_path(diagram, path)
    except (PathError, ValueError, TypeError, KeyError, IndexError):
        return False
    return True
