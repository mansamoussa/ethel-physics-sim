"""Motion given in advance: where a `kinematic` body is at time t.

Mirrored by `motionAt` in `frontend/src/sim/motion.ts`, which moves the body in
the renderer; the numerical suite runs the same cases through both. The two
laws about such motion predict from these functions:

- `path_motion`: a route of legs walked at a speed. Path length (the legs'
  lengths added), displacement (the length of their sum), its heading, and the
  time the walk takes.
- `uniform_acceleration`: v = v0 + a t. When `stop_at_rest` and the
  acceleration opposes the velocity, the body stops after t = |v0| / |a|,
  having covered v0^2 / (2|a|).

A live check of these laws measures the renderer moving the body by this same
function, so it confirms the renderer, not the model. What checks the model's
physics is the validator, which compares the explanation's claims with these
predictions. Said plainly because a reviewer warned that a check written and
passed by the same assumption confirms nothing.
"""

from __future__ import annotations

import math

from simchat.schema.spec import Motion, Vec3

Triple = tuple[float, float, float]


def _t(v: Vec3 | None) -> Triple:
    return (v.x, v.y, v.z) if v is not None else (0.0, 0.0, 0.0)


def _len(v: Triple) -> float:
    return math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)


def path_duration(motion: Motion) -> float:
    if motion.kind != "path" or not motion.speed or motion.speed <= 0:
        return 0.0
    return sum(_len(_t(leg)) for leg in motion.legs) / motion.speed


def stop_time(motion: Motion, v0: Vec3) -> float | None:
    """When a decelerating `uniform` motion that stops at rest comes to rest:
    only when the acceleration points against the velocity."""
    if motion.kind != "uniform" or not motion.stop_at_rest or motion.acceleration is None:
        return None
    a, v = _t(motion.acceleration), _t(v0)
    aa = a[0] ** 2 + a[1] ** 2 + a[2] ** 2
    dot = v[0] * a[0] + v[1] * a[1] + v[2] * a[2]
    if aa == 0 or dot >= 0:
        return None
    return -dot / aa


def motion_at(motion: Motion, start: Vec3, v0: Vec3, t: float) -> tuple[Triple, Triple]:
    """Position and velocity at time t."""
    p0 = _t(start)
    if motion.kind == "path":
        speed = motion.speed or 0.0
        walked = max(0.0, t) * speed
        pos = list(p0)
        for leg in motion.legs:
            d = _t(leg)
            length = _len(d)
            if length == 0:
                continue
            if walked < length:
                f = walked / length
                return (
                    (pos[0] + d[0] * f, pos[1] + d[1] * f, pos[2] + d[2] * f),
                    (d[0] / length * speed, d[1] / length * speed, d[2] / length * speed),
                )
            walked -= length
            pos = [pos[0] + d[0], pos[1] + d[1], pos[2] + d[2]]
        return (pos[0], pos[1], pos[2]), (0.0, 0.0, 0.0)

    a, v = _t(motion.acceleration), _t(v0)
    stop = stop_time(motion, v0)
    tt = min(t, stop) if stop is not None else t
    pos = tuple(p0[i] + v[i] * tt + 0.5 * a[i] * tt * tt for i in range(3))
    vel = (0.0, 0.0, 0.0) if stop is not None and t >= stop else tuple(v[i] + a[i] * tt for i in range(3))
    return pos, vel  # type: ignore[return-value]


def heading_deg(d: Triple, plane: str) -> float:
    """Direction in degrees, counter-clockwise from +x: in `xz` (the ground
    from above, north = -z) that is the angle north of east."""
    if plane == "xz":
        return math.degrees(math.atan2(-d[2], d[0]))
    return math.degrees(math.atan2(d[1], d[0]))


def path_values(motion: Motion) -> dict[str, float]:
    total = [0.0, 0.0, 0.0]
    for leg in motion.legs:
        d = _t(leg)
        total = [total[0] + d[0], total[1] + d[1], total[2] + d[2]]
    disp = (total[0], total[1], total[2])
    ground = path_plane(motion) == "xz"
    return {
        "path_length": sum(_len(_t(leg)) for leg in motion.legs),
        "displacement": _len(disp),
        "heading": heading_deg(disp, "xz" if ground else "xy"),
        "duration": path_duration(motion),
        "ground": 1.0 if ground else 0.0,
    }


def path_plane(motion: Motion) -> str:
    """The plane a route lies in: `xz` (on the ground) unless a leg rises or
    falls, then `xy` (a vertical plane)."""
    return "xy" if any(abs(leg.y) > 1e-9 for leg in motion.legs) else "xz"


def uniform_values(motion: Motion, v0: Vec3) -> dict[str, float]:
    a, v = _t(motion.acceleration), _t(v0)
    out = {"v0": _len(v), "a": _len(a)}
    stop = stop_time(motion, v0)
    if stop is not None:
        out["stop_time"] = stop
        out["stop_distance"] = _len(v) ** 2 / (2 * _len(a))
    return out
