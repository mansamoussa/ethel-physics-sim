"""RQ2 metric: statically detectable physics defects in generated JavaScript.

    python -m eval.score_jsdefects

The direct-JavaScript arm admits no correctness measurement. A generated
document declares no law and binds no parameter, so there is nothing to
evaluate against closed-form theory (Section "Asymmetric Verifiability").
That is a finding, not a gap to be papered over, and this scorer does not
attempt to repair it: it does not decide whether a simulation is right.

What it does is narrower and defensible. Every generated document drives
Rapier directly, so a small number of Rapier misuse patterns can be detected
by reading the source. Each rule below corresponds to a defect this project
hit in its own renderer, so none of them is hypothetical.

Read the output as a LOWER BOUND on the defect count. A document with no
findings has not been shown to be correct; it has been shown not to contain
the specific mistakes we knew to look for.
"""

from __future__ import annotations

import argparse
import re
from typing import Any, Callable

from eval.common import (
    add_condition_arg, percent, read_jsonl, results_path, run_tag, write_jsonl,
)

# --- rules -----------------------------------------------------------------
#
# Each returns True when the defect is PRESENT.

_ADD_FORCE = re.compile(r"\.(addForce|addTorque)\w*\s*\(")
_RESET_FORCE = re.compile(r"\.(resetForces|resetTorques)\s*\(")


def force_accumulation(html: str) -> bool:
    """Forces applied every frame but never cleared.

    Rapier accumulates applied forces until `resetForces` is called, so a
    force re-applied each frame compounds without bound. Our own renderer
    carried this defect: a measured orbital radius went 10 -> 0.986 ->
    194,130 over three runs before `resetForces` was added ahead of every
    force application. The scene still renders and still animates, which is
    why neither a render check nor a screenshot catches it.
    """
    return bool(_ADD_FORCE.search(html)) and not _RESET_FORCE.search(html)


_RULES: dict[str, Callable[[str], bool]] = {
    "force_accumulation": force_accumulation,
}

# --- practices -------------------------------------------------------------
#
# Not defects. Recorded because their absence would make a defect likely, and
# because a rule that fires on nothing is itself a result worth reporting.

_TIMESTEP = re.compile(r"timestep\s*=")


def _practices(html: str) -> dict[str, bool]:
    return {"explicit_timestep": bool(_TIMESTEP.search(html))}


def score_row(row: dict[str, Any]) -> dict[str, Any]:
    html = row.get("html")
    if not html:
        return {"scored": False, "reason": "no document"}
    # Applies to out-of-domain rows too: the JS arm has no refusal path, so it
    # answers those prompts with code like any other, and that code is exactly
    # as inspectable. Excluding them would discard the cases where the model is
    # furthest outside what it has been shown.
    findings = [name for name, rule in _RULES.items() if rule(html)]
    return {
        "scored": True,
        "findings": findings,
        "defect_count": len(findings),
        "clean": not findings,
        **_practices(html),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["js"], default="js")
    add_condition_arg(parser)
    args = parser.parse_args()
    tag = run_tag(args.strategy, args.condition, args.model)

    rows = list(read_jsonl(results_path(f"generation-{tag}.jsonl")))
    if not rows:
        raise SystemExit("no generation results for js; run eval.run_generation first")

    scored = [
        {**{k: row[k] for k in ("scenario", "strategy", "run", "ok")}, **score_row(row)}
        for row in rows
    ]
    path = results_path(f"jsdefects-{tag}.jsonl")
    write_jsonl(path, scored)

    usable = [s for s in scored if s.get("scored")]
    clean = sum(1 for s in usable if s["clean"])

    print(f"\nstatically detectable defects ({tag})")
    print(f"  documents inspected : {len(usable)}")
    print(f"  free of findings    : {percent(clean, len(usable))}")
    for name in _RULES:
        hit = [s for s in usable if name in s["findings"]]
        # Denominator is the population the rule can fire on, not every
        # document: a rule about clearing forces says nothing about a document
        # that applies none, and folding those in would dilute the rate.
        eligible = [s for s in usable if _ADD_FORCE.search(_html(rows, s))]
        print(f"  {name:20}: {len(hit)} of {len(eligible)} eligible")
        by_scen: dict[str, int] = {}
        for s in hit:
            by_scen[s["scenario"]] = by_scen.get(s["scenario"], 0) + 1
        if by_scen:
            print(f"    {', '.join(f'{k} x{v}' for k, v in sorted(by_scen.items()))}")
    for name in ("explicit_timestep",):
        n = sum(1 for s in usable if s.get(name))
        print(f"  {name:20}: {percent(n, len(usable))}")
    print(f"\n-> {path}")


def _html(rows: list[dict[str, Any]], scored: dict[str, Any]) -> str:
    for row in rows:
        if row["scenario"] == scored["scenario"] and row["run"] == scored["run"]:
            return row.get("html") or ""
    return ""


if __name__ == "__main__":
    main()
