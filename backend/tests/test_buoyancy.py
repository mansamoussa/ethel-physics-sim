"""Archimedes' principle, and the rules that keep a fluid scene honest.

This capability exists because of a refusal. Asked to show why a wooden block
floats and a steel one sinks, the generator built spring-supported blocks — an
analogy, which it said so itself in the explanation — and the fidelity judge
correctly withheld it as `not_expressible`. The refusal was right, and it was
also an admission that the schema was the wrong shape for a piece of standard
first-year mechanics.

The distinctive thing about fluids, and what most of the tests below are about:
buoyancy is the first physics in the schema that cares about *density*. Every
other scenario is free to give a half-metre box a mass of 2 kg — an implied
16 kg/m^3, lighter than balsa — because nothing ever divided one by the other.
Here that same carelessness decides whether the block floats, so the mass stops
being decoration and becomes the physics.
"""

from __future__ import annotations

import copy

import pytest

from simchat.physics import analytic
from simchat.schema.examples import load_example_json
from simchat.schema.geometry import shape_volume, submerged_volume
from simchat.schema.spec import Shape, SimulationSpec, Vec3
from simchat.schema.validators import validate

WATER = 1000.0


def buoyancy_spec(**overrides) -> dict:
    spec = copy.deepcopy(load_example_json("buoyancy"))
    spec.update(overrides)
    return spec


def spec_codes(payload: dict) -> list[str]:
    return [i.code for i in validate(payload).issues]


def block(body_id: str, spec: dict) -> dict:
    return next(b for b in spec["scene"]["bodies"] if b["id"] == body_id)


# ── geometry ──────────────────────────────────────────────────────────


def test_shape_volumes_are_exact() -> None:
    """Density is mass over *this*, so an approximation here is an
    approximation in whether things float."""
    import math

    sphere = Shape(kind="sphere", radius=0.5)
    box = Shape(kind="box", half_extents=Vec3(x=0.5, y=0.25, z=0.4))
    assert shape_volume(sphere) == pytest.approx(4 / 3 * math.pi * 0.125)
    assert shape_volume(box) == pytest.approx(0.4)


def test_a_sphere_at_the_surface_is_half_submerged() -> None:
    """The spherical-cap formula, at the one point where the answer is obvious
    by symmetry."""
    sphere = Shape(kind="sphere", radius=0.5)
    assert submerged_volume(sphere, 0.0) == pytest.approx(shape_volume(sphere) / 2)
    assert submerged_volume(sphere, 0.5) == pytest.approx(shape_volume(sphere))
    assert submerged_volume(sphere, -0.5) == 0.0


# ── the closed form ───────────────────────────────────────────────────


def test_the_submerged_fraction_is_the_density_ratio() -> None:
    """The whole demonstration in one line."""
    volume = 0.4
    p = analytic.archimedes(WATER, 700.0 * volume, volume)
    assert p.booleans["floats"]
    assert p.values["submerged_fraction"] == pytest.approx(0.70)


def test_ice_sits_ninety_two_percent_under() -> None:
    """The iceberg number, and the reason the density slider is worth having."""
    volume = 0.4
    p = analytic.archimedes(WATER, 917.0 * volume, volume)
    assert p.values["submerged_fraction"] == pytest.approx(0.917, abs=1e-3)


def test_steel_sinks_and_reports_its_net_force() -> None:
    """A sinking body has no waterline, so the useful prediction is the net
    downward force — which is what decides how fast it goes down."""
    volume = 0.4
    p = analytic.archimedes(WATER, 7850.0 * volume, volume)
    assert not p.booleans["floats"]
    assert p.values["submerged_fraction"] == 1.0
    # (rho_body - rho_fluid) * V * g
    assert p.values["net_force_submerged"] == pytest.approx(
        (WATER - 7850.0) * volume * analytic.G
    )


def test_a_body_denser_than_the_fluid_is_never_partly_submerged() -> None:
    """The fraction is capped at 1: a sinking body is all the way under, not
    785% under."""
    assert analytic.archimedes(WATER, 7850.0 * 0.4, 0.4).values["submerged_fraction"] == 1.0


# ── the reference spec ────────────────────────────────────────────────


def test_the_buoyancy_reference_validates() -> None:
    report = validate(buoyancy_spec())
    assert report.ok, [str(i) for i in report.issues]


def test_the_reference_blocks_have_real_densities() -> None:
    """Both blocks are the same size and differ only in mass, which is the
    scene's entire argument."""
    spec = SimulationSpec.model_validate(buoyancy_spec())
    oak = spec.scene.body("oak_block")
    steel = spec.scene.body("steel_block")
    assert shape_volume(oak.shape) == pytest.approx(shape_volume(steel.shape))
    assert oak.mass_kg / shape_volume(oak.shape) == pytest.approx(700, abs=1)
    assert steel.mass_kg / shape_volume(steel.shape) == pytest.approx(7850, abs=1)


def test_a_fluid_region_is_addressable_by_dotted_path() -> None:
    """Controls bind to `fluid_regions.<id>.density`, so the path grammar has to
    reach a region by id the way it reaches a body."""
    from simchat.schema.spec import resolve_path

    spec = SimulationSpec.model_validate(buoyancy_spec())
    assert resolve_path(spec.scene, "fluid_regions.water.density") == WATER


# ── the rules ─────────────────────────────────────────────────────────


def test_a_fluid_without_gravity_is_rejected() -> None:
    """Buoyancy is the weight of the displaced fluid. With g = 0 there is no
    weight to displace and nothing floats — and unlike an orbit, a fluid scene
    genuinely needs gravity switched on."""
    spec = buoyancy_spec()
    spec["scene"]["gravity"] = {"x": 0.0, "y": 0.0, "z": 0.0}
    assert "fluid_without_gravity" in spec_codes(spec)


def test_a_body_with_an_accidental_density_is_rejected() -> None:
    """The failure this rule exists for.

    A 0.245 m^3 block given 2 kg is 8 kg/m^3 — lighter than balsa, and lighter
    than anything is. Everywhere else in the schema that mass is harmless
    decoration; here it silently decides the answer, and the scene renders
    perfectly while demonstrating a material that does not exist."""
    spec = buoyancy_spec()
    block("oak_block", spec)["mass_kg"] = 2.0
    spec["controls"][0]["min"] = 1.0
    assert "body_density_implausible" in spec_codes(spec)


def test_an_implausible_fluid_density_is_rejected() -> None:
    spec = buoyancy_spec()
    spec["scene"]["fluid_regions"][0]["density"] = 0.02
    spec["controls"][1]["min"] = 0.01
    assert "fluid_density_implausible" in spec_codes(spec)


def test_a_fluid_nothing_sits_in_is_rejected() -> None:
    """A pool off to one side of every body is a pool that demonstrates
    nothing, and it renders as a blue box the blocks miss."""
    spec = buoyancy_spec()
    spec["scene"]["fluid_regions"][0]["center"]["x"] = 40.0
    assert "fluid_region_holds_nothing" in spec_codes(spec)


def test_the_prediction_derives_the_volume_from_the_shape() -> None:
    """`archimedes` takes only the fluid density and the mass; supplying a
    volume would invite a plausible wrong number nothing could check.

    Resizing the block must therefore move the waterline, because the volume is
    read from the shape at check time rather than frozen when the spec was
    written."""
    spec = buoyancy_spec()
    oak = block("oak_block", spec)
    # Same mass, twice the volume -> half the density -> half the draft.
    oak["shape"]["half_extents"]["y"] *= 2
    oak["position"]["y"] = 1.35
    report = validate(spec)
    assert report.ok, [str(i) for i in report.issues]

    volume = shape_volume(SimulationSpec.model_validate(spec).scene.body("oak_block").shape)
    p = analytic.archimedes(WATER, oak["mass_kg"], volume)
    assert p.values["submerged_fraction"] == pytest.approx(0.35, abs=0.01)


def test_the_narrative_must_agree_about_floating() -> None:
    """Tier C, reusing the machinery that catches a friction demo promising a
    slide it will not produce. A block that sinks under an explanation about
    floating renders perfectly and teaches the wrong thing."""
    spec = buoyancy_spec()
    block("oak_block", spec)["mass_kg"] = 300.0     # 1224 kg/m^3, denser than water
    spec["controls"][0]["max"] = 320.0
    # The prose still promises a block that floats. The title has to be set
    # too: the check abstains when the text claims *both* outcomes, and the
    # reference title is "Why oak floats and steel sinks" — a two-block scene
    # legitimately says both. That is a real limit of matching on words, shared
    # with the friction narrative check above it, and it errs towards silence.
    spec["title"] = "A floating block"
    spec["explanation"] = "The oak block floats, sitting 70% below the surface."
    spec["expected_physics"]["prediction"] = "It floats."

    volume = shape_volume(SimulationSpec.model_validate(spec).scene.body("oak_block").shape)
    assert not analytic.archimedes(WATER, 300.0, volume).booleans["floats"], (
        "fixture assumption: 300 kg in this volume sinks"
    )
    assert "narrative_contradicts_law" in spec_codes(spec)


def test_a_narrative_that_agrees_with_the_arithmetic_passes() -> None:
    """Guards the guard: the check must be reading the density, not flagging
    every mention of the word."""
    spec = buoyancy_spec()
    spec["title"] = "A floating block"
    spec["explanation"] = "The oak block floats, sitting 70% below the surface."
    assert "narrative_contradicts_law" not in spec_codes(spec)
