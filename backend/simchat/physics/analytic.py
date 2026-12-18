"""Closed-form solutions for the laws a spec may declare.

These are the ground truth for validator tier C and for the evaluation
harness's physical-correctness metric. Every formula here is the one written
into the corresponding benchmark file header in
`web-physics-benchmarks/src/experiments/`, so the generated simulations are
scored against the same reference the hand-coded ones were.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

G = 9.81


@dataclass
class Prediction:
    """What the law says should happen, in a form the scorer can compare."""

    law: str
    values: dict[str, float]
    """Named scalar predictions, e.g. {'acceleration': 2.94, 'range': 12.7}."""
    statement: str
    """Human-readable summary, shown to the learner and quoted in traces."""
    booleans: dict[str, bool] | None = None
    """Named qualitative predictions, e.g. {'slides': True}."""


# ── 1. Coulomb friction on an inclined plane ──────────────────────────
# InclinedPlane.tsx: slides iff tan(theta) > mu_s;  a = g(sin - mu_k*cos)


def inclined_plane(theta_deg: float, mu_s: float, mu_k: float, g: float = G) -> Prediction:
    theta = math.radians(abs(theta_deg))
    tan_theta = math.tan(theta)
    slides = tan_theta > mu_s
    # Acceleration along the slope once sliding; clamped at 0 because friction
    # cannot drive the body back up the ramp.
    a = max(0.0, g * (math.sin(theta) - mu_k * math.cos(theta)))
    return Prediction(
        law="coulomb_friction",
        values={
            "tan_theta": tan_theta,
            "acceleration": a if slides else 0.0,
            "mu_s": mu_s,
            "mu_k": mu_k,
        },
        booleans={"slides": slides},
        statement=(
            f"tan({abs(theta_deg):.1f}°) = {tan_theta:.3f} "
            f"{'>' if slides else '<='} mu_s = {mu_s:.2f}, so the body "
            + (f"slides with a = {a:.2f} m/s^2." if slides else "stays at rest.")
        ),
    )


# ── 2. Projectile motion ──────────────────────────────────────────────
# ProjectileMotion.tsx: R = v0^2 * sin(2*theta) / g  (equal launch/landing height)


def projectile(vx: float, vy: float, g: float = G, h0: float = 0.0) -> Prediction:
    """Range and flight time from the launch *velocity components*.

    Parameterised by `vx`/`vy` rather than the textbook `v0`/`theta` because
    those are the fields a scene actually stores (`linear_velocity.x/.y`), and
    every law parameter must resolve to a real dotted path. `v0` and `theta`
    are recovered below for the human-readable statement, so the learner still
    sees `R = v0^2 sin(2*theta)/g`.
    """
    if g <= 0:
        raise ValueError("projectile requires positive gravitational acceleration")

    v0 = math.hypot(vx, vy)
    theta = math.atan2(vy, vx)

    if h0 > 0:
        # Solve h0 + vy*t - g*t^2/2 = 0 for the positive root.
        t_flight = (vy + math.sqrt(max(0.0, vy * vy + 2 * g * h0))) / g
    else:
        t_flight = 2 * vy / g

    t_flight = max(0.0, t_flight)
    return Prediction(
        law="projectile_range",
        values={
            "range": vx * t_flight,
            "apex_height": h0 + (vy * vy) / (2 * g),
            "flight_time": t_flight,
            "v0": v0,
            "theta_deg": math.degrees(theta),
        },
        statement=(
            f"Its lowest point starts h0 = {h0:.2f} m above where it lands: "
            f"t = (vy + sqrt(vy^2 + 2*g*h0))/g = "
            f"{t_flight:.2f} s in the air, landing R = vx*t = {vx * t_flight:.2f} m away."
            if h0 > 0
            else f"R = v0^2 sin(2*theta)/g = {v0:.2f}^2 * sin({2 * math.degrees(theta):.1f}°)"
            f"/{g:.2f} = {vx * t_flight:.2f} m after {t_flight:.2f} s."
        ),
    )


# ── 3. Simple harmonic motion ─────────────────────────────────────────
# SpringOscillation.tsx: T = 2*pi*sqrt(m/k)


def shm(mass: float, stiffness: float, damping: float = 0.0) -> Prediction:
    """Oscillation period of a mass on a spring.

    Damping lengthens the period --- T_d = T_0 / sqrt(1 - zeta^2) --- and
    ignoring it biases every damped oscillator low. A car suspension at
    zeta = 0.18 is predicted 1.6% fast, which is enough on its own to fail a 5%
    agreement test against a simulation that is behaving correctly.

    At zeta >= 1 the motion does not oscillate at all, so there is no period to
    predict and declaring `shm_period` is itself the error.
    """
    if mass <= 0 or stiffness <= 0:
        raise ValueError("shm requires positive mass and stiffness")

    omega_0 = math.sqrt(stiffness / mass)
    zeta = damping / (2 * math.sqrt(stiffness * mass)) if damping > 0 else 0.0
    if zeta >= 1:
        raise ValueError(
            f"damping ratio zeta = {zeta:.2f} >= 1: the system is critically or "
            "over-damped and does not oscillate, so it has no period"
        )

    omega = omega_0 * math.sqrt(1 - zeta * zeta)
    period = 2 * math.pi / omega
    statement = (
        f"T = 2*pi*sqrt(m/k) = 2*pi*sqrt({mass:.2f}/{stiffness:.2f}) = {period:.3f} s."
        if zeta == 0
        else (
            f"T = 2*pi*sqrt(m/k)/sqrt(1-zeta^2) = {period:.3f} s "
            f"(m = {mass:.2f}, k = {stiffness:.2f}, zeta = {zeta:.3f})."
        )
    )
    return Prediction(
        law="shm_period",
        values={
            "period": period,
            "omega": omega,
            "frequency": 1.0 / period,
            "zeta": zeta,
        },
        statement=statement,
    )


# ── 5. Pendulum ───────────────────────────────────────────────────────
# A body hinged by a revolute joint and swinging under gravity.


def pendulum(length: float, g: float = G, k2: float = 0.0) -> Prediction:
    """Small-oscillation period of a body swinging about a hinge.

    The general physical-pendulum result, `T = 2*pi*sqrt(I / (m g d))`, written
    with the parallel-axis theorem as

        T = 2*pi*sqrt((d^2 + k2) / (g d))

    where `d` is the pivot-to-centre-of-mass distance and `k2` the squared
    radius of gyration about the centre of mass, `I_cm = m k2`. Both the mass
    and the amplitude cancel, which is the point of the demonstration.

    `k2` is not a declared parameter: it follows from the swinging body's shape
    and is resolved from the scene, in the same way contact friction and spring
    damping are.

    The idealised `2*pi*sqrt(L/g)` is the `k2 = 0` case --- a point mass on a
    massless cord. The arm the schema can actually build is a uniform bar, for
    which `k2 = d^2/3`.

    Two comparisons follow, and they run in opposite directions. Against a
    simple pendulum of the same *overall length* `L = 2d`, the bar is faster by
    `sqrt(2/3)`, about 18%: its mass sits nearer the pivot. Against a point mass
    at the same *centre-of-mass distance* `d`, the bar is slower by
    `sqrt(4/3)`, about 15%: `k2` only ever adds inertia. Quoting the textbook
    simple-pendulum formula for a bar is wrong by far more than the agreement
    tolerance either way, and is the mistake this function exists to prevent.
    """
    if length <= 0:
        raise ValueError("pendulum requires a positive pivot-to-centre distance")
    if g <= 0:
        raise ValueError("pendulum requires positive gravity")
    if k2 < 0:
        raise ValueError("pendulum requires a non-negative radius of gyration")

    period = 2 * math.pi * math.sqrt((length * length + k2) / (g * length))
    simple = 2 * math.pi * math.sqrt(length / g)
    return Prediction(
        law="pendulum_period",
        values={
            "period": period,
            "omega": 2 * math.pi / period,
            "frequency": 1.0 / period,
            "distance": length,
            "k2": k2,
        },
        statement=(
            f"T = 2*pi*sqrt((d^2 + k^2)/(g d)) = {period:.3f} s "
            f"(d = {length:.2f} m, k^2 = {k2:.3f} m^2). "
            f"A point mass at the same distance would give {simple:.3f} s."
        ),
    )


# ── 4. One-dimensional collision ──────────────────────────────────────
# Collision.tsx: elasticV1Final / elasticV2Final, verbatim.


def collision(m1: float, m2: float, v1: float, v2: float, e: float) -> Prediction:
    if m1 <= 0 or m2 <= 0:
        raise ValueError("collision requires positive masses")
    total = m1 + m2
    v1f = ((m1 - e * m2) * v1 + (1 + e) * m2 * v2) / total
    v2f = ((m2 - e * m1) * v2 + (1 + e) * m1 * v1) / total
    p0 = m1 * v1 + m2 * v2
    return Prediction(
        law="momentum_conservation",
        values={
            "v1_final": v1f,
            "v2_final": v2f,
            "momentum_initial": p0,
            "momentum_final": m1 * v1f + m2 * v2f,
            "restitution": e,
        },
        statement=(
            f"Momentum p = {p0:.2f} kg m/s is conserved; post-collision "
            f"v1 = {v1f:.2f} m/s, v2 = {v2f:.2f} m/s (e = {e:.2f})."
        ),
    )


# ── 6. Two-body orbit under an inverse-square attraction ──────────────
# The one law here with no benchmark file behind it: `web-physics-benchmarks`
# has no orbital experiment, so the reference is the standard two-body result
# rather than a ported implementation.


def orbit(mu: float, r0: float, v0: float) -> Prediction:
    """Conic-section orbit of a body launched perpendicular to its radius.

    Parameterised by `(mu, r0, v0)` because those are fields a scene really
    holds --- the field's `mu`, the body's position and its launch velocity ---
    and every law parameter has to resolve to a dotted path.

    The launch is assumed perpendicular to the radius, which is what a scene
    built from `position` and `linear_velocity` on perpendicular axes gives and
    what the prompt asks for. That assumption is what makes `r0` an apsis, and
    it is the only reason the eccentricity below is a closed form: for a general
    launch angle `e` needs the full Laplace-Runge-Lenz vector, and `r0` is
    neither periapsis nor apoapsis.

    From the vis-viva energy `E = v^2/2 - mu/r`:

        a = -mu / (2E)              semi-major axis
        e = |v0^2 r0 / mu - 1|      at an apsis
        T = 2*pi*sqrt(a^3/mu)       Kepler's third law

    `E >= 0` is an escape trajectory --- parabolic or hyperbolic --- which has
    no period and no apoapsis. That is a legitimate thing to demonstrate but
    not a thing `orbital_period` can predict, so it raises rather than
    returning a number the scorer would compare against a body flying away.
    """
    if mu <= 0:
        raise ValueError("orbit requires a positive gravitational parameter mu")
    if r0 <= 0:
        raise ValueError("orbit requires a positive starting radius")

    speed_ratio = v0 / math.sqrt(mu / r0)  # 1.0 is the circular speed
    energy = v0 * v0 / 2 - mu / r0
    if energy >= 0:
        raise ValueError(
            f"specific orbital energy {energy:.3f} >= 0: at v0 = {v0:.2f} m/s the body "
            f"escapes rather than orbiting (circular speed at r0 = {r0:.2f} m is "
            f"{math.sqrt(mu / r0):.2f} m/s, escape speed {math.sqrt(2 * mu / r0):.2f} m/s)"
        )

    a = -mu / (2 * energy)
    eccentricity = abs(v0 * v0 * r0 / mu - 1.0)
    period = 2 * math.pi * math.sqrt(a * a * a / mu)
    return Prediction(
        law="orbital_period",
        values={
            "period": period,
            "semi_major_axis": a,
            "eccentricity": eccentricity,
            "periapsis": a * (1 - eccentricity),
            "apoapsis": a * (1 + eccentricity),
            "circular_speed": math.sqrt(mu / r0),
            "escape_speed": math.sqrt(2 * mu / r0),
            "specific_energy": energy,
            "speed_ratio": speed_ratio,
        },
        booleans={"circular": abs(eccentricity) < 0.02, "bound": True},
        statement=(
            f"T = 2*pi*sqrt(a^3/mu) = {period:.3f} s "
            f"(a = {a:.2f} m, e = {eccentricity:.3f}, mu = {mu:.1f} m^3/s^2). "
            f"At r0 = {r0:.2f} m the circular speed is {math.sqrt(mu / r0):.2f} m/s "
            f"and v0 = {v0:.2f} m/s, so the orbit is "
            + (
                "circular."
                if abs(eccentricity) < 0.02
                else f"an ellipse from {a * (1 - eccentricity):.2f} m to "
                     f"{a * (1 + eccentricity):.2f} m."
            )
        ),
    )


# ── 7. Archimedes' principle ──────────────────────────────────────────
# Also without a benchmark file: `web-physics-benchmarks` has no fluid
# experiment, because until `fluid_regions` existed the schema could not
# express one.


def archimedes(fluid_density: float, mass: float, volume: float, g: float = G) -> Prediction:
    """Whether a body floats, and how deep it sits when it does.

    Parameterised by the fluid's density and the body's *mass*, because those
    are the two fields a scene really holds. The volume is derived from the
    body's shape in the same way a pendulum's radius of gyration is: asking a
    model for a volume invites a plausible wrong number that nothing could
    check, while the dimensions are already there in the collider.

    A body floats when its own density is below the fluid's, and then displaces
    exactly its own weight, so the submerged fraction is the density ratio:

        rho_body = m / V
        floats   <=>  rho_body < rho_fluid
        fraction  =   rho_body / rho_fluid          (capped at 1)

    That ratio is the whole demonstration. Ice at 917 kg/m^3 in water sits with
    91.7% of itself under, which is the number behind the iceberg; oak at 700
    floats two thirds under; steel at 7850 does not float at all.

    The net force while fully submerged is reported too, since that is what
    decides how fast a sinking body sinks — and it is `(rho_fluid - rho_body) V
    g`, not the buoyant force alone.
    """
    if fluid_density <= 0:
        raise ValueError("archimedes requires a positive fluid density")
    if mass <= 0:
        raise ValueError("archimedes requires a positive body mass")
    if volume <= 0:
        raise ValueError("archimedes requires a positive body volume")
    if g <= 0:
        raise ValueError("archimedes requires positive gravity")

    body_density = mass / volume
    floats = body_density < fluid_density
    fraction = min(1.0, body_density / fluid_density)
    buoyant_full = fluid_density * volume * g
    weight = mass * g

    return Prediction(
        law="archimedes",
        values={
            "body_density": body_density,
            "fluid_density": fluid_density,
            "submerged_fraction": fraction,
            "buoyant_force_submerged": buoyant_full,
            "weight": weight,
            "net_force_submerged": buoyant_full - weight,
            "volume": volume,
        },
        booleans={"floats": floats},
        statement=(
            f"rho_body = m/V = {mass:.3g}/{volume:.4g} = {body_density:.0f} kg/m^3 "
            f"{'<' if floats else '>='} rho_fluid = {fluid_density:.0f} kg/m^3, so the body "
            + (
                f"floats with {100 * fraction:.0f}% of its volume submerged."
                if floats
                else f"sinks (net downward force {weight - buoyant_full:.2f} N once under)."
            )
        ),
    )


# ── Dispatch ──────────────────────────────────────────────────────────

#: Law -> parameter names that `ExpectedPhysics.params` must supply as paths.
#
# Every name here must be satisfiable by a real field in a scene. That is why
# `projectile_range` takes velocity components rather than the textbook
# (v0, theta): a spec stores `linear_velocity.x`, not a launch angle, and a
# parameter that cannot be pointed at a field cannot be validated.
def conservation(law: str, initial: float) -> Prediction:
    """A total that stays at its starting value: the system's mechanical energy
    or its momentum along x. `initial` is computed from the scene by the caller
    (`simchat.physics.energy`); the scene is checked against its own value at
    t = 0 while it runs."""
    if law == "energy_conservation":
        return Prediction(
            law=law,
            values={"energy": initial},
            statement=f"The total mechanical energy stays at its starting value, {initial:.2f} J.",
        )
    return Prediction(
        law=law,
        values={"momentum_x": initial},
        statement=f"The total momentum along x stays at its starting value, {initial:.2f} kg·m/s.",
    )


def path_motion(
    path_length: float,
    displacement: float,
    heading: float,
    duration: float,
    ground: float = 1.0,
) -> Prediction:
    """A route of legs walked at a steady speed: values from
    `simchat.physics.motion.path_values`. `heading` is measured in the route's
    plane: north of east on the ground, above the horizontal in a vertical one."""
    where = "north of east" if ground else "above the +x direction"
    return Prediction(
        law="path_motion",
        values={
            "path_length": path_length,
            "displacement": displacement,
            "heading": heading,
            "duration": duration,
        },
        statement=(
            f"Distance travelled = the legs' lengths added = {path_length:.2f} m; displacement = "
            f"the length of their sum = {displacement:.2f} m, at {heading:.1f}° {where}; the walk "
            f"takes {duration:.2f} s."
        ),
    )


def uniform_acceleration(
    v0: float,
    a: float,
    stop_time: float | None = None,
    stop_distance: float | None = None,
) -> Prediction:
    """Motion at a constant acceleration: values from
    `simchat.physics.motion.uniform_values`."""
    values = {"v0": v0, "a": a}
    if stop_time is not None and stop_distance is not None:
        values |= {"stop_time": stop_time, "stop_distance": stop_distance}
        statement = (
            f"v = v₀ + at: from {v0:.2f} m/s at {a:.2f} m/s² against the motion, it stops after "
            f"t = v₀/a = {stop_time:.2f} s, having covered v₀²/(2a) = {stop_distance:.2f} m."
        )
    else:
        statement = f"x = x₀ + v₀t + ½at², from {v0:.2f} m/s with a = {a:.2f} m/s²."
    return Prediction(law="uniform_acceleration", values=values, statement=statement)


# ── Newton's second law: a constant applied force, with friction ──────
# a = (F_x - f) / m, with kinetic friction f = mu_k * N against the motion and
# N = m g - F_y on a level floor. From rest, the body starts only if
# |F_x| > mu_s * N. A body sliding against a smaller pull slows down and stops
# after t = v0 / |a|, d = v0^2 / (2 |a|), then stays if static friction holds it.


def applied_force(
    fx: float,
    mass: float,
    fy: float = 0.0,
    mu_s: float | None = None,
    mu_k: float = 0.0,
    v0: float = 0.0,
    g: float = G,
    on_ground: float = 1.0,
) -> Prediction:
    """A body on a level floor (or free, with `on_ground` 0) pushed or pulled
    by a constant force `(fx, fy)`, moving along x from `v0`.

    `mu_s` defaults to `mu_k`. The values are for the first phase of the motion:
    the acceleration while it slides from `v0` (or from rest, once it starts),
    and, when friction wins, when and where it stops."""
    mu_s = mu_k if mu_s is None else mu_s
    normal = max(0.0, mass * g - fy) if on_ground else 0.0
    values: dict[str, float] = {"normal_force": normal, "fx": fx}
    booleans: dict[str, bool] = {}

    def sliding(direction: float) -> float:
        return (fx - direction * mu_k * normal) / mass

    if abs(v0) > 1e-9:
        direction = math.copysign(1.0, v0)
        a = sliding(direction)
        friction = direction * mu_k * normal
        net = f"({fx:.2f} {'−' if friction >= 0 else '+'} {abs(friction):.2f})/{mass:g}"
        values |= {"acceleration": a, "friction_force": mu_k * normal}
        stops = a * direction < 0
        booleans |= {"moves": True, "stops": stops}
        if stops:
            stop_time = abs(v0 / a)
            stop_distance = v0 * v0 / (2 * abs(a))
            values |= {"stop_time": stop_time, "stop_distance": stop_distance}
            holds = abs(fx) <= mu_s * normal
            booleans["stays_stopped"] = holds
            statement = (
                f"a = (F − μₖN)/m = {net} = {a:.3f} m/s², "
                f"against the motion: it stops after t = v₀/|a| = {stop_time:.2f} s, "
                f"d = v₀²/(2|a|) = {stop_distance:.2f} m"
                + (", and static friction then holds it." if holds else ", then the force starts it the other way.")
            )
        else:
            statement = (
                f"a = (F − μₖN)/m = {net} = {a:.3f} m/s²: "
                "the pull exceeds friction, so it speeds up and does not stop."
            )
    else:
        starts = abs(fx) > mu_s * normal
        booleans |= {"moves": starts, "stops": False}
        a = sliding(math.copysign(1.0, fx)) if starts else 0.0
        values |= {"acceleration": a, "friction_force": mu_k * normal if starts else abs(fx)}
        statement = (
            f"|F| = {abs(fx):.2f} N > μₛN = {mu_s * normal:.2f} N, so it starts and "
            f"a = (F − μₖN)/m = {a:.3f} m/s²."
            if starts
            else f"|F| = {abs(fx):.2f} N ≤ μₛN = {mu_s * normal:.2f} N: static friction holds it at rest."
        )
    return Prediction(law="applied_force", values=values, booleans=booleans, statement=statement)


REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "coulomb_friction": ("theta_deg", "mu_s", "mu_k"),
    "projectile_range": ("vx", "vy"),
    "shm_period": ("mass", "stiffness"),
    "pendulum_period": ("length",),
    "momentum_conservation": ("m1", "m2", "v1", "v2", "e"),
    "orbital_period": ("mu", "r0", "v0"),
    "archimedes": ("fluid_density", "mass"),
    # About a system of bodies, listed in `ExpectedPhysics.bodies`: no parameters.
    "energy_conservation": (),
    "momentum_total": (),
    # Motion given in advance, read off the body named in `bodies`.
    "path_motion": (),
    "uniform_acceleration": (),
    "applied_force": ("fx", "mass"),
}

#: Parameters a law reads when given, beyond its required ones.
OPTIONAL_PARAMS: dict[str, tuple[str, ...]] = {
    "applied_force": ("fy", "mu_s", "mu_k", "v0", "on_ground"),
}

_DISPATCH = {
    "coulomb_friction": inclined_plane,
    "projectile_range": projectile,
    "shm_period": shm,
    "pendulum_period": pendulum,
    "momentum_conservation": collision,
    "orbital_period": orbit,
    "archimedes": archimedes,
    "path_motion": path_motion,
    "uniform_acceleration": uniform_acceleration,
    "applied_force": applied_force,
    "energy_conservation": lambda initial: conservation("energy_conservation", initial),
    "momentum_total": lambda initial: conservation("momentum_total", initial),
}


#: The values the two motion laws are built from (`simchat.physics.motion`).
_MOTION_VALUES = {
    "path_length", "displacement", "heading", "duration", "ground",
    "v0", "a", "stop_time", "stop_distance",
}


def predict(law: str, params: dict[str, Any]) -> Prediction:
    """Evaluate `law` with already-resolved numeric parameters.

    `params` holds values, not paths — the caller resolves
    `ExpectedPhysics.params` through `spec.resolve_path` first.
    """
    fn = _DISPATCH.get(law)
    if fn is None:
        raise ValueError(f"unknown law {law!r}; expected one of {sorted(_DISPATCH)}")

    required = REQUIRED_PARAMS[law]
    missing = [name for name in required if name not in params]
    if missing:
        raise ValueError(f"{law}: missing parameter(s) {missing}")

    # `damping` is not required — a spec need not declare it — but it changes
    # the shm period when present, so it must survive the filter.
    accepted = (
        set(required) | {"g", "h0", "damping", "k2", "volume", "initial"} | _MOTION_VALUES
        | set(OPTIONAL_PARAMS.get(law, ()))
    )
    return fn(**{k: float(v) for k, v in params.items() if k in accepted})


def agrees(
    predicted: float,
    measured: float,
    tolerance: float = 0.05,
    scale: float = 0.0,
    abs_floor: float = 5e-3,
) -> bool:
    """Whether a measurement agrees with a prediction, within `tolerance`.

    Agreement is judged relative to a *characteristic scale* rather than to the
    predicted value alone, because a prediction of exactly zero can never pass
    a purely relative test. An elastic collision between equal masses should
    leave the first ball at rest; Rapier's impulse solver leaves it at
    ~0.05 m/s. Judged against zero that is infinitely wrong, judged against the
    5 m/s the scenario is about it is a 1% residual — plainly the right call.

    Callers pass `scale` as the magnitude the quantity is measured against
    (here, the largest speed in the collision). `abs_floor` remains as a
    backstop for the case where no scale is known.
    """
    error = abs(predicted - measured)
    reference = max(abs(predicted), abs(scale))
    return error <= abs_floor or error <= tolerance * reference
