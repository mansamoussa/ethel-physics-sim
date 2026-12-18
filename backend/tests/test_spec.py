"""Schema, dotted-path and strict-schema tests."""

from __future__ import annotations

import pytest

from simchat.schema.examples import REFERENCE_SCENARIOS, load_example
from simchat.schema.spec import (
    PathError,
    SimulationSpec,
    path_exists,
    resolve_path,
    set_path,
    strict_schema,
)


@pytest.mark.parametrize("name", sorted(REFERENCE_SCENARIOS))
def test_reference_specs_parse(name: str) -> None:
    spec = load_example(name)
    assert spec.version == 1
    assert spec.title
    assert spec.scene.bodies


# ── dotted paths ──────────────────────────────────────────────────────


def test_resolve_body_field_by_id() -> None:
    spec = load_example("inclined_plane")
    assert resolve_path(spec.scene, "bodies.box.mass_kg") == 2.0
    assert resolve_path(spec.scene, "bodies.ramp.rotation_deg.z") == -20
    assert resolve_path(spec.scene, "bodies.box.material.mu_s") == 0.3
    assert resolve_path(spec.scene, "gravity.y") == -9.81


def test_resolve_joint_field_by_id() -> None:
    spec = load_example("spring")
    assert resolve_path(spec.scene, "joints.spring.stiffness") == 50.0
    assert resolve_path(spec.scene, "joints.spring.rest_length") == 3.0


def test_paths_are_id_based_not_index_based() -> None:
    """Reordering `bodies` must not change what a path addresses — the model
    reorders arrays freely between generation attempts."""
    spec = load_example("collision")
    before = resolve_path(spec.scene, "bodies.ball2.mass_kg")

    reordered = spec.model_copy(deep=True)
    reordered.scene.bodies.reverse()

    assert resolve_path(reordered.scene, "bodies.ball2.mass_kg") == before


def test_resolve_rejects_unknown_paths() -> None:
    spec = load_example("inclined_plane")
    for bad in ("bodies.crate.mass_kg", "bodies.box.weight", "nope", "bodies.box.position.w"):
        assert not path_exists(spec.scene, bad)
        with pytest.raises(PathError):
            resolve_path(spec.scene, bad)


def test_set_path_returns_updated_copy() -> None:
    spec = load_example("inclined_plane")
    updated = set_path(spec, "bodies.ramp.rotation_deg.z", -35.0)

    assert resolve_path(updated.scene, "bodies.ramp.rotation_deg.z") == -35.0
    # original untouched — the renderer relies on this to reset cleanly
    assert resolve_path(spec.scene, "bodies.ramp.rotation_deg.z") == -20
    assert isinstance(updated, SimulationSpec)


def test_set_path_round_trips_every_control_binding() -> None:
    """Every control in every reference spec must be writable, not just
    readable. A read-only binding is a dead slider."""
    for name in REFERENCE_SCENARIOS:
        spec = load_example(name)
        for control in spec.controls:
            original = resolve_path(spec.scene, control.bind)
            probe = (original + 1.0) if isinstance(original, (int, float)) else original
            updated = set_path(spec, control.bind, probe)
            assert resolve_path(updated.scene, control.bind) == probe, (
                f"{name}: control {control.bind!r} did not write through"
            )


# ── strict schema ─────────────────────────────────────────────────────


def _walk_objects(node, seen=None):
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            yield node
        for value in node.values():
            yield from _walk_objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_objects(item)


def test_strict_schema_satisfies_structured_output_rules() -> None:
    schema = strict_schema()
    objects = list(_walk_objects(schema))
    assert objects, "schema produced no object nodes"

    for obj in objects:
        assert obj.get("additionalProperties") is False
        props = obj.get("properties")
        if props:
            # strict mode requires every property to be listed as required
            assert set(obj.get("required", [])) == set(props)


def test_strict_schema_strips_unsupported_keywords() -> None:
    import json

    text = json.dumps(strict_schema())
    for keyword in ('"default"', '"minimum"', '"maxLength"', '"pattern"', '"format"'):
        assert keyword not in text, f"{keyword} survives into the strict schema"


def test_no_object_lacks_properties() -> None:
    """An open-ended mapping (`dict[str, str]`) becomes an object with no
    properties, which strict mode rejects at request time with an error that
    points at the wrong field. `expected_physics.params` was exactly this bug;
    it is now a list of name/path pairs."""
    for obj in _walk_objects(strict_schema()):
        assert obj.get("properties"), f"object with no properties: {obj}"


def test_strict_schema_guard_rejects_an_open_mapping() -> None:
    from pydantic import BaseModel

    class HasOpenMapping(BaseModel):
        lookup: dict[str, str]

    with pytest.raises(ValueError, match="no properties"):
        strict_schema(HasOpenMapping)


def _walk_refs(node):
    if isinstance(node, dict):
        if "$ref" in node:
            yield node
        for value in node.values():
            yield from _walk_refs(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_refs(item)


def test_no_ref_carries_siblings() -> None:
    """`Field(description=...)` on a model-typed field emits the description as
    a sibling of `$ref`, and strict mode rejects the whole request:
    `$ref cannot have keywords {'description'}`. It took down every scenario at
    once, because the 400 happens before any spec is generated."""
    for ref in _walk_refs(strict_schema()):
        assert set(ref) == {"$ref"}, f"$ref carries siblings: {ref}"


def test_strict_schema_strips_a_description_beside_a_ref() -> None:
    from pydantic import BaseModel, Field

    class Inner(BaseModel):
        value: float

    class HasDescribedRef(BaseModel):
        inner: Inner = Field(description="a description strict mode will not accept")

    schema = strict_schema(HasDescribedRef)
    assert schema["properties"]["inner"] == {"$ref": "#/$defs/Inner"}


def test_law_params_round_trip_to_a_map() -> None:
    spec = load_example("inclined_plane")
    params = spec.expected_physics.params_map()
    assert params["mu_s"] == "bodies.box.material.mu_s"
    assert set(params) == {"theta_deg", "mu_s", "mu_k"}


def test_an_attachment_is_addressed_by_its_id() -> None:
    """A model bound "Bob mass" to `bodies.arm.attachments.bob.mass_kg`, by the
    id it had just given the bob, and needed a repair to learn the list took an
    index. Both now resolve, to the same field."""
    from simchat.schema.examples import load_example_json
    from simchat.schema.spec import SimulationSpec, path_exists, resolve_path, set_path

    spec = SimulationSpec.model_validate(load_example_json("pendulum"))
    bob = spec.scene.body("arm").attachments[0]
    by_id = f"bodies.arm.attachments.{bob.id}.mass_kg"
    assert resolve_path(spec.scene, by_id) == resolve_path(spec.scene, "bodies.arm.attachments.0.mass_kg")
    assert set_path(spec, by_id, 7.0).scene.body("arm").attachments[0].mass_kg == 7.0
    assert not path_exists(spec.scene, "bodies.arm.attachments.ghost.mass_kg")
    assert not path_exists(spec.scene, "bodies.0.mass_kg"), "bodies stay addressed by id only"
