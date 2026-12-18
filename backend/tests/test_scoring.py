"""Scorer logic in `eval/score_render.py`.

Worth testing because every one of these rules exists to correct a way the
harness previously scored a *demonstrably correct* simulation as wrong. A
scorer that is quietly biased produces thesis numbers that are quietly wrong,
and nothing downstream would reveal it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.score_render import (  # noqa: E402
    Labels,
    body_of,
    compare,
    settle_time,
    _estimate_period,
)


def defs(*entries: tuple[str, str, str | None]):
    return [{"label": lbl, "quantity": q, "body": b} for lbl, q, b in entries]


# ── choosing when to measure ──────────────────────────────────────────


def test_projectile_window_runs_past_touchdown() -> None:
    """How long the run is *watched* is not when it is *measured*.

    The range is still read at the predicted flight time, relative to launch —
    `test_range_is_compared_as_displacement_not_absolute_position` covers that,
    and it is why a late sample cannot report the post-landing roll. But the
    run has to continue past the landing so the recorded series brackets it.
    Stopping exactly at touchdown left the last sample short of the ground and
    the range read low, intermittently, depending on frame timing.
    """
    prediction = {"law": "projectile_range", "values": {"flight_time": 1.73}}
    window = settle_time(prediction, 10.0)
    assert window > 1.73
    # Driven by the flight, not by the scenario's own interval.
    assert window < 10.0


def test_projectile_window_scales_with_the_flight() -> None:
    """A fixed pad would over-watch a short hop and under-watch a long one."""
    short = settle_time({"law": "projectile_range", "values": {"flight_time": 1.0}}, 30.0)
    long = settle_time({"law": "projectile_range", "values": {"flight_time": 4.0}}, 30.0)
    assert (long - 4.0) > (short - 1.0)


def test_other_laws_use_the_scenario_interval() -> None:
    assert settle_time({"law": "shm_period", "values": {}}, 6.0) == 6.0
    assert settle_time(None, 3.0) == 3.0


def test_absurd_flight_time_is_capped() -> None:
    prediction = {"law": "projectile_range", "values": {"flight_time": 5000.0}}
    assert settle_time(prediction, 3.0) == 30.0


# ── matching readouts to predictions ──────────────────────────────────


def test_readouts_are_matched_by_declared_quantity_not_by_label() -> None:
    """Generated labels are prose — "Cart 1 velocity", "Ball 2 velocity" — and
    keyword matching on them silently mismatched, corrupting the RQ2 numbers."""
    labels = Labels(
        defs(("Cart 1 velocity", "velocity_x", "cart1"),
             ("Cart 2 velocity", "velocity_x", "cart2"),
             ("Total momentum", "momentum", None)),
        {"Cart 1 velocity": 0.0, "Cart 2 velocity": 3.9, "Total momentum": 5.9},
    )
    assert labels.velocity_of("cart1") == "Cart 1 velocity"
    assert labels.velocity_of("cart2") == "Cart 2 velocity"
    assert labels.momentum() == "Total momentum"


def test_labels_ignore_readouts_that_published_no_value() -> None:
    labels = Labels(defs(("Ghost", "speed", "box")), {})
    assert labels.velocity_of("box") is None


def test_oscillation_readout_falls_back_across_axes() -> None:
    """A spring may hang vertically or lie on a table; either way the
    oscillation has to be found."""
    vertical = Labels(defs(("Height", "height", "bob")), {"Height": 3.0})
    horizontal = Labels(defs(("Position x", "position_x", "bob")), {"Position x": -2.7})
    assert vertical.oscillating() == "Height"
    assert horizontal.oscillating() == "Position x"


def test_body_is_read_out_of_the_law_parameter_path() -> None:
    prediction = {"params": {"v1": "bodies.ball1.linear_velocity.x",
                             "e": "bodies.ball1.material.restitution"}}
    assert body_of(prediction, "v1") == "ball1"
    assert body_of(prediction, "missing") is None
    assert body_of({"params": {"g": "gravity.y"}}, "g") is None


# ── period estimation ─────────────────────────────────────────────────


def _oscillation(period: float, duration: float, hz: float = 20.0, offset: float = 5.0):
    steps = int(duration * hz)
    return [
        {"t": i / hz, "values": {"Height": offset + 1.5 * math.sin(2 * math.pi * (i / hz) / period)}}
        for i in range(steps)
    ]


def test_period_is_recovered_from_the_series() -> None:
    measured = _estimate_period(_oscillation(period=1.257, duration=8.0), "Height")
    assert measured == pytest.approx(1.257, rel=0.05)


def test_period_needs_at_least_two_crossings() -> None:
    """An oscillation too slow to complete a cycle in the observation window
    is not measurable, and saying so beats guessing."""
    assert _estimate_period(_oscillation(period=30.0, duration=4.0), "Height") is None


def test_period_of_a_missing_readout_is_none() -> None:
    assert _estimate_period(_oscillation(1.2, 6.0), "Nonexistent") is None


# ── comparisons ───────────────────────────────────────────────────────


def test_range_is_compared_as_displacement_not_absolute_position() -> None:
    """A scene that launches from x = -5 is not 5 m short of its own range."""
    series = [
        {"t": 0.0, "values": {"Horizontal position": -5.0}},
        {"t": 1.0, "values": {"Horizontal position": 2.0}},
        {"t": 1.73, "values": {"Horizontal position": 9.6}},
    ]
    checks = compare(
        {"law": "projectile_range", "values": {"range": 14.678, "flight_time": 1.73}, "params": {}},
        {"Horizontal position": 9.6},
        0.05,
        series,
        defs(("Horizontal position", "position_x", "ball")),
    )
    assert len(checks) == 1
    assert checks[0]["measured"] == pytest.approx(14.6)
    assert checks[0]["agrees"]


def test_collision_is_measured_just_after_impact() -> None:
    """Left to run, rolling friction bleeds off momentum and a correct
    simulation scores as wrong."""
    series = [
        {"t": 0.0, "values": {"v1": 5.0, "v2": 0.0, "p": 10.0}},
        {"t": 1.0, "values": {"v1": 0.05, "v2": 4.95, "p": 10.0}},
        {"t": 1.2, "values": {"v1": 0.04, "v2": 4.94, "p": 9.96}},
        {"t": 3.0, "values": {"v1": 0.0, "v2": 3.5, "p": 7.0}},  # friction has eaten it
    ]
    checks = compare(
        {
            "law": "momentum_conservation",
            "values": {"v1_final": 0.0, "v2_final": 5.0, "momentum_initial": 10.0},
            "params": {"v1": "bodies.a.linear_velocity.x", "v2": "bodies.b.linear_velocity.x"},
        },
        {"v1": 0.0, "v2": 3.5, "p": 7.0},
        0.05,
        series,
        defs(("v1", "velocity_x", "a"), ("v2", "velocity_x", "b"), ("p", "momentum", None)),
    )
    assert checks, "expected post-impact checks"
    assert all(c["agrees"] for c in checks), checks
    assert all("post-impact" in c["measured_at"] for c in checks)


def test_a_genuinely_wrong_collision_still_fails() -> None:
    series = [
        {"t": 0.0, "values": {"v1": 5.0, "v2": 0.0, "p": 10.0}},
        {"t": 1.0, "values": {"v1": 4.0, "v2": 1.0, "p": 10.0}},  # barely transferred
        {"t": 1.2, "values": {"v1": 4.0, "v2": 1.0, "p": 10.0}},
    ]
    checks = compare(
        {
            "law": "momentum_conservation",
            "values": {"v1_final": 0.0, "v2_final": 5.0, "momentum_initial": 10.0},
            "params": {"v1": "bodies.a.linear_velocity.x", "v2": "bodies.b.linear_velocity.x"},
        },
        {"v1": 4.0, "v2": 1.0, "p": 10.0},
        0.05,
        series,
        defs(("v1", "velocity_x", "a"), ("v2", "velocity_x", "b"), ("p", "momentum", None)),
    )
    assert not all(c["agrees"] for c in checks)


def test_sliding_prediction_is_checked_qualitatively() -> None:
    prediction = {
        "law": "coulomb_friction",
        "values": {"acceleration": 1.5},
        "booleans": {"slides": True},
        "params": {},
    }
    sliding = compare(prediction, {"Box speed": 0.94}, 0.05, [],
                      defs(("Box speed", "speed", "box")))
    stuck = compare(prediction, {"Box speed": 0.01}, 0.05, [],
                    defs(("Box speed", "speed", "box")))

    assert sliding and sliding[0]["agrees"]
    assert stuck and not stuck[0]["agrees"]
