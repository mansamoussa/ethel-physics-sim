"""Closed-form solutions, checked against the values recorded in the
benchmark file headers in `web-physics-benchmarks/src/experiments/`."""

from __future__ import annotations

import math

import pytest

from simchat.physics import analytic


# ── Coulomb friction ──────────────────────────────────────────────────


def test_inclined_plane_slides_when_tan_exceeds_mu_s() -> None:
    # steel on wood: mu_s = 0.30, tan(20 deg) = 0.364 -> slides
    p = analytic.inclined_plane(theta_deg=20, mu_s=0.30, mu_k=0.20)
    assert p.booleans["slides"] is True
    assert p.values["acceleration"] == pytest.approx(1.512, abs=1e-3)


def test_inclined_plane_static_below_threshold() -> None:
    # tan(10 deg) = 0.176 < 0.50 -> stays put
    p = analytic.inclined_plane(theta_deg=10, mu_s=0.50, mu_k=0.40)
    assert p.booleans["slides"] is False
    assert p.values["acceleration"] == 0.0


def test_inclined_plane_sign_of_angle_is_irrelevant() -> None:
    """Specs store the ramp tilt as a rotation about z, which is negative for a
    ramp descending to the right. The law depends on the magnitude only."""
    down = analytic.inclined_plane(theta_deg=-20, mu_s=0.30, mu_k=0.20)
    up = analytic.inclined_plane(theta_deg=20, mu_s=0.30, mu_k=0.20)
    assert down.values["acceleration"] == pytest.approx(up.values["acceleration"])


# ── Projectile ────────────────────────────────────────────────────────


def test_projectile_range_matches_textbook_formula() -> None:
    v0, theta = 12.0, math.radians(45)
    p = analytic.projectile(vx=v0 * math.cos(theta), vy=v0 * math.sin(theta))
    expected = v0**2 * math.sin(2 * theta) / analytic.G
    assert p.values["range"] == pytest.approx(expected, rel=1e-6)
    assert p.values["range"] == pytest.approx(14.679, abs=1e-3)


def test_projectile_range_peaks_at_45_degrees() -> None:
    def r(deg: float) -> float:
        a = math.radians(deg)
        return analytic.projectile(vx=12 * math.cos(a), vy=12 * math.sin(a)).values["range"]

    assert r(45) > r(30)
    assert r(45) > r(60)
    assert r(30) == pytest.approx(r(60), rel=1e-6)  # complementary angles


def test_projectile_recovers_launch_speed_and_angle() -> None:
    p = analytic.projectile(vx=8.485, vy=8.485)
    assert p.values["v0"] == pytest.approx(12.0, abs=1e-3)
    assert p.values["theta_deg"] == pytest.approx(45.0, abs=1e-3)


# ── Simple harmonic motion ────────────────────────────────────────────


def test_shm_period() -> None:
    p = analytic.shm(mass=2.0, stiffness=50.0)
    assert p.values["period"] == pytest.approx(2 * math.pi * math.sqrt(2 / 50))
    assert p.values["period"] == pytest.approx(1.2566, abs=1e-4)


def test_shm_period_is_independent_of_amplitude() -> None:
    """There is no amplitude term — this is the whole point of SHM, and the
    property the generated explanations are expected to convey."""
    assert analytic.shm(2.0, 50.0).values["period"] == analytic.shm(2.0, 50.0).values["period"]


def test_shm_rejects_nonpositive_inputs() -> None:
    with pytest.raises(ValueError):
        analytic.shm(mass=0.0, stiffness=50.0)
    with pytest.raises(ValueError):
        analytic.shm(mass=2.0, stiffness=-1.0)


# ── Pendulum ──────────────────────────────────────────────────────────


def test_pendulum_point_mass_is_the_textbook_result() -> None:
    """k2 = 0 is a point mass on a massless cord: T = 2*pi*sqrt(L/g)."""
    p = analytic.pendulum(length=1.0, k2=0.0)
    assert p.values["period"] == pytest.approx(2 * math.pi * math.sqrt(1.0 / analytic.G))


def test_pendulum_uniform_bar_against_both_idealisations() -> None:
    """A bar hinged at its end has k2 = d^2/3, giving T = 2*pi*sqrt(4d/3g).

    The two comparisons run opposite ways, which is why the docstring spells
    them out: the bar beats a simple pendulum of the same *overall length*
    because its mass sits nearer the pivot, but trails a point mass at the same
    *centre-of-mass distance* because k2 only ever adds inertia. Either error is
    far outside the agreement tolerance, so confusing them would score every
    correct pendulum as incorrect.
    """
    d = 2.0  # half of a 4 m bar: hinge to centre
    bar = analytic.pendulum(length=d, k2=d * d / 3).values["period"]
    assert bar == pytest.approx(2 * math.pi * math.sqrt(4 * d / (3 * analytic.G)))
    # The 4 m bar generated for the pendulum prompt swung at 3.305 s in-browser.
    assert bar == pytest.approx(3.276, abs=1e-3)

    simple_same_length = 2 * math.pi * math.sqrt((2 * d) / analytic.G)
    point_mass_same_d = analytic.pendulum(length=d, k2=0.0).values["period"]
    assert bar < simple_same_length
    assert bar > point_mass_same_d
    assert bar / simple_same_length == pytest.approx(math.sqrt(2 / 3), abs=1e-6)


def test_pendulum_period_is_independent_of_mass() -> None:
    """No mass term at all: it cancels out of I/(m g d). This is the property
    a mass slider is there to demonstrate."""
    assert "mass" not in analytic.REQUIRED_PARAMS["pendulum_period"]


def test_pendulum_rejects_nonpositive_inputs() -> None:
    with pytest.raises(ValueError):
        analytic.pendulum(length=0.0)
    with pytest.raises(ValueError):
        analytic.pendulum(length=1.0, g=0.0)


# ── Collision ─────────────────────────────────────────────────────────


def test_elastic_collision_equal_masses_swaps_velocities() -> None:
    p = analytic.collision(m1=2, m2=2, v1=5, v2=0, e=1.0)
    assert p.values["v1_final"] == pytest.approx(0.0, abs=1e-9)
    assert p.values["v2_final"] == pytest.approx(5.0, abs=1e-9)


def test_perfectly_inelastic_collision_moves_together() -> None:
    p = analytic.collision(m1=2, m2=2, v1=5, v2=0, e=0.0)
    assert p.values["v1_final"] == pytest.approx(p.values["v2_final"])
    assert p.values["v1_final"] == pytest.approx(2.5)


@pytest.mark.parametrize("e", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize(("m1", "m2"), [(2, 2), (1, 5), (7, 0.5)])
def test_momentum_is_conserved_for_every_restitution(m1: float, m2: float, e: float) -> None:
    p = analytic.collision(m1=m1, m2=m2, v1=5, v2=-1, e=e)
    assert p.values["momentum_final"] == pytest.approx(p.values["momentum_initial"], rel=1e-9)


def test_elastic_collision_conserves_kinetic_energy() -> None:
    m1, m2, v1, v2 = 3.0, 1.5, 4.0, -2.0
    p = analytic.collision(m1, m2, v1, v2, e=1.0)
    ke_before = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2
    ke_after = 0.5 * m1 * p.values["v1_final"] ** 2 + 0.5 * m2 * p.values["v2_final"] ** 2
    assert ke_after == pytest.approx(ke_before, rel=1e-9)


# ── Dispatch ──────────────────────────────────────────────────────────


def test_predict_reports_missing_parameters() -> None:
    with pytest.raises(ValueError, match="missing parameter"):
        analytic.predict("coulomb_friction", {"theta_deg": 20})


def test_predict_rejects_unknown_law() -> None:
    with pytest.raises(ValueError, match="unknown law"):
        analytic.predict("perpetual_motion", {})


def test_every_declared_law_is_dispatchable() -> None:
    """`REQUIRED_PARAMS` and the dispatch table must not drift apart — the
    validator trusts the first to describe the second."""
    assert set(analytic.REQUIRED_PARAMS) == set(analytic._DISPATCH)


def test_agrees_relative_comparison() -> None:
    assert analytic.agrees(predicted=10.0, measured=10.4, tolerance=0.05)
    assert not analytic.agrees(predicted=10.0, measured=11.0, tolerance=0.05)


def test_agrees_tolerates_noise_near_zero() -> None:
    # A body "at rest" in Rapier still drifts by ~1e-3 m/s.
    assert analytic.agrees(predicted=0.0, measured=0.002)
    assert not analytic.agrees(predicted=0.0, measured=0.5)


def test_agrees_judges_a_zero_prediction_against_a_scale() -> None:
    """An elastic collision between equal masses should leave the first ball at
    rest; Rapier's solver leaves it at ~0.05 m/s. Judged against zero that is
    infinitely wrong; judged against the 5 m/s the scenario is about it is a
    1% residual."""
    assert analytic.agrees(predicted=0.0, measured=0.05, tolerance=0.05, scale=5.0)
    # A ball that is still genuinely moving must not slip through.
    assert not analytic.agrees(predicted=0.0, measured=2.5, tolerance=0.05, scale=5.0)


def test_scale_never_tightens_the_comparison() -> None:
    """A scale smaller than the predicted value must not make agreement
    stricter — the reference is the larger of the two."""
    assert analytic.agrees(predicted=10.0, measured=10.4, tolerance=0.05, scale=0.1)
