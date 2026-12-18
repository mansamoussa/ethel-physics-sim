"""The reference specs.

These are the hand-authored equivalents of the benchmark scenarios in
`web-physics-benchmarks/src/experiments/`, and they do three jobs at once:

1. few-shot examples in the generation prompt,
2. fixtures proving the validators accept a correct spec,
3. renderer parity targets — if the generic renderer cannot reproduce these,
   the spec model is wrong and no prompt engineering will rescue it.

Because they are shared, a change to the schema that breaks a reference spec
fails the test suite immediately rather than silently degrading generation.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from simchat.schema.spec import SimulationSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "agents" / "simgen" / "prompts" / "examples"

#: Reference scenario name -> the law it demonstrates.
#
# `orbit` is the one with no benchmark file behind it: `web-physics-benchmarks`
# has no orbital experiment, because the schema could not express one until
# `force_fields` existed. It earns its place here as job 3 — if the generic
# renderer cannot hold an ellipse, the capability is not real, and a prompt
# section describing it would only produce specs that render wrongly.
REFERENCE_SCENARIOS: dict[str, str] = {
    "inclined_plane": "coulomb_friction",
    "projectile": "projectile_range",
    "spring": "shm_period",
    "collision": "momentum_conservation",
    "orbit": "orbital_period",
    "nested_orbit": "orbital_period",
    "buoyancy": "archimedes",
    "pendulum": "pendulum_period",
}


@lru_cache(maxsize=None)
def _read_example(path: Path, mtime: float) -> dict:  # noqa: ARG001 - mtime is the cache key
    return json.loads(path.read_text(encoding="utf-8"))


def load_example_json(name: str) -> dict:
    """Load a reference spec, re-reading it whenever the file changes.

    Keyed on modification time rather than name alone. These files are read on
    every generation and every gallery request, so caching matters --- but
    caching on the name alone means an edited example is never picked up:
    uvicorn's reloader watches `.py` files only, so the process keeps serving
    the version it read at startup and the edit appears to do nothing.
    """
    path = EXAMPLES_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no reference spec {name!r} in {EXAMPLES_DIR} "
            f"(have {sorted(p.stem for p in EXAMPLES_DIR.glob('*.json'))})"
        )
    return _read_example(path, path.stat().st_mtime)


def load_example(name: str) -> SimulationSpec:
    return SimulationSpec.model_validate(load_example_json(name))


def all_examples() -> dict[str, SimulationSpec]:
    return {name: load_example(name) for name in REFERENCE_SCENARIOS}
