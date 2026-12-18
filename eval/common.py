"""Shared plumbing for the evaluation harness."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml

EVAL_DIR = Path(__file__).resolve().parent
SCENARIO_DIR = EVAL_DIR / "scenarios"
RESULTS_DIR = EVAL_DIR / "results"

# The harness lives beside the backend rather than inside it, so make the
# package importable without an install step.
sys.path.insert(0, str(EVAL_DIR.parent / "backend"))


@dataclass
class ExpectedControl:
    match: str
    """Substring matched against a control's dotted `bind` path."""
    label: str


@dataclass
class Scenario:
    name: str
    law: str
    """The law a correct answer declares. Empty when `expressible` is false —
    there is no right law for physics the schema cannot express."""
    prompts: list[str]
    expected_controls: list[ExpectedControl] = field(default_factory=list)
    expected_readouts: list[str] = field(default_factory=list)
    tolerance: float = 0.05
    check: dict[str, Any] = field(default_factory=dict)
    expressible: bool = True
    """Whether any scene the schema can build would answer these prompts.

    False marks an *out-of-domain* scenario, where the correct behaviour is to
    decline: answer in prose and say which physics is missing. Those scenarios
    invert every metric — a generated spec is the failure and a refusal is the
    pass — and they exist because nothing else in the harness could see this
    failure mode. Render success and physical correctness both score a
    self-consistent simulation of the *wrong phenomenon* full marks, so a
    pipeline that quietly substitutes physics reads as flawless right up until
    a person looks at what it built.

    Scenarios move out of this set when the schema grows to cover them, and
    that migration is the evidence a capability actually landed: `orbit` was
    out-of-domain until `force_fields` existed."""

    held_out: bool = False
    """True for a scenario the generation prompt has never seen.

    The four original scenarios are also the source of the few-shot examples
    baked into every prompt, so a score over them alone partly measures
    copying. Held-out scenarios use the same four laws but different objects,
    materials, numbers and phrasing, and are reported separately — the gap
    between the two is the generalisation result."""

    group: str = "mechanics"
    """Which benchmark the scenario belongs to. `mechanics` is the RQ2
    benchmark every archived run used; `diagrams` (2D diagrams, the
    visualization intent) and `kinematics` (motion given in advance) were added
    later, after a reviewer's diagram request, and are run and reported on
    their own so the RQ2 numbers stay comparable across runs."""

    @property
    def is_diagram(self) -> bool:
        return self.group == "diagrams"

    @property
    def after_s(self) -> float:
        return float(self.check.get("after_s", 3.0))

    @property
    def expect_motion(self) -> bool:
        return bool(self.check.get("expect_motion", True))


def load_scenario(name: str) -> Scenario:
    path = SCENARIO_DIR / f"{name}.yaml"
    if not path.is_file():
        raise SystemExit(f"no scenario {name!r} in {SCENARIO_DIR}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["expected_controls"] = [
        ExpectedControl(**c) for c in raw.get("expected_controls", [])
    ]
    raw.setdefault("law", "")
    return Scenario(**raw)


def in_domain(scenarios: list[Scenario]) -> list[Scenario]:
    return [s for s in scenarios if s.expressible]


def out_of_domain(scenarios: list[Scenario]) -> list[Scenario]:
    return [s for s in scenarios if not s.expressible]


#: Benchmark groups; see `Scenario.group`.
GROUPS = ("mechanics", "diagrams", "kinematics")


def all_scenarios(group: str | None = "mechanics") -> list[Scenario]:
    """Every scenario of one group (the RQ2 `mechanics` benchmark by
    default), or of all groups with `group=None`."""
    found = [load_scenario(p.stem) for p in sorted(SCENARIO_DIR.glob("*.yaml"))]
    return [s for s in found if group is None or s.group == group]


def resolve_scenarios(names: list[str] | None) -> list[Scenario]:
    """`all` (or nothing) is the `mechanics` benchmark; a group's name selects
    that group; otherwise the named scenarios."""
    if not names or names == ["all"]:
        return all_scenarios()
    if len(names) == 1 and names[0] in GROUPS:
        return all_scenarios(names[0])
    return [load_scenario(n) for n in names]


def group_of(scenarios: list[Scenario]) -> str:
    """The group a selection belongs to, for its result files' tag."""
    groups = {s.group for s in scenarios}
    return groups.pop() if len(groups) == 1 else "mechanics"


# ── result files ──────────────────────────────────────────────────────


def results_path(name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


#: Prompt versions, mirroring `simchat.agents.simgen.prompt_text.CONDITIONS`
#: (not imported, so the scorers stay free of the backend's import cost).
CONDITIONS = ("final", "initial")


#: Model profiles, mirroring `simchat.agents.llm.PROFILES`.
MODELS = ("ethel56", "astra")


def run_tag(strategy: str, condition: str = "final", model: str = "ethel56", group: str = "mechanics") -> str:
    """File-name tag for one arm.

    The names predate the rename of the prompt versions and are kept so the
    archived results stay valid: the initial prompt's files carry the bare
    strategy name (`json`, `js`), the final prompt's `-refined`. Runs on a model
    other than Ethel_56sol add the profile (`json-refined-astra`), so the
    original files keep their names."""
    base = strategy if condition == "initial" else f"{strategy}-refined"
    tag = base if model == "ethel56" else f"{base}-{model}"
    # A group beside the RQ2 benchmark gets files of its own (`-kinematics`).
    return tag if group == "mechanics" else f"{tag}-{group}"


def add_condition_arg(parser: Any) -> None:
    """The arm options every generation and scoring script shares."""
    parser.add_argument(
        "--condition", choices=CONDITIONS, default="final",
        help="prompt version; `initial` reproduces the first RQ2 run",
    )
    parser.add_argument(
        "--model", choices=MODELS, default="astra",
        help="model profile: `astra` (gpt-6-astra, default) or `ethel56` "
             "(Ethel's deployment, which produced the original runs)",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_jsonl(path: Path, rows: list[dict[str, Any]], scenarios: set[str]) -> list[dict[str, Any]]:
    """Replace the rows of `scenarios` in `path` with `rows`, keeping the rest.

    For adding a scenario to a finished run without regenerating or re-scoring
    the others: their rows are copied through untouched, so an extension cannot
    move a number that was already reported. Re-running the same scenario
    replaces its earlier rows rather than duplicating them."""
    kept = [r for r in read_jsonl(path) if r.get("scenario") not in scenarios]
    merged = kept + rows
    write_jsonl(path, merged)
    return merged


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{100 * numerator / denominator:.0f}% ({numerator}/{denominator})"
