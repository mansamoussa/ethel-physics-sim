"""RQ2 metric: interactive controls completeness.

    python -m eval.score_controls --strategy json

Does the generated simulation let the student change the things the question
was about? A physically perfect scene with no slider for the ramp angle has not
answered "what happens on a steeper ramp".

Scored by substring-matching each scenario's `expected_controls` against the
dotted `bind` paths, which is why the paths are semantic (`rotation_deg.z`,
`mass_kg`) rather than opaque ids.

The JS strategy has no spec to inspect, so its controls are counted by looking
for input elements in the generated document — a weaker measure, and the
report says so.
"""

from __future__ import annotations

import argparse
import re
from typing import Any

from eval.common import (
    Scenario,
    all_scenarios,
    group_of,
    percent,
    read_jsonl,
    resolve_scenarios,
    add_condition_arg,
    results_path,
    run_tag,
    write_jsonl,
)
from simchat.schema.spec import canonical_path

_INPUT_TAG = re.compile(r"<(input|select)\b", re.IGNORECASE)


def score_json_row(row: dict[str, Any], scenario: Scenario) -> dict[str, Any]:
    if not scenario.expressible:
        # Out-of-domain: a correct run produced no spec at all, so there are no
        # controls to be complete. Scoring these would penalise the pipeline for
        # declining, which is the behaviour the scenario is testing for.
        return {"scored": False, "reason": "out of domain"}
    spec = row.get("spec")
    if not spec:
        return {"scored": False, "reason": "no spec"}

    # A full-size bind (`shape.size.y`) moves the same field as the half-extent
    # an expected control names, so it is matched as that field.
    binds = [canonical_path(c["bind"]) for c in spec.get("controls", [])]
    found, missing = [], []
    for expected in scenario.expected_controls:
        if any(expected.match in bind for bind in binds):
            found.append(expected.label)
        else:
            missing.append(expected.label)

    quantities = {r.get("quantity") for r in spec.get("readouts", [])}
    readouts_ok = bool(quantities & set(scenario.expected_readouts)) or not scenario.expected_readouts

    return {
        "scored": True,
        "controls_total": len(scenario.expected_controls),
        "controls_found": len(found),
        "controls_complete": not missing,
        "missing": missing,
        "binds": binds,
        "readouts_ok": readouts_ok,
    }


def score_js_row(row: dict[str, Any], scenario: Scenario) -> dict[str, Any]:
    if not scenario.expressible:
        return {"scored": False, "reason": "out of domain"}
    html = row.get("html")
    if not html:
        return {"scored": False, "reason": "no document"}

    # Only the count is knowable here: there is no declared binding to compare
    # against a parameter name, so completeness is approximated by whether the
    # document exposes at least as many inputs as the scenario expects.
    inputs = len(_INPUT_TAG.findall(html))
    expected = len(scenario.expected_controls)
    return {
        "scored": True,
        "controls_total": expected,
        "controls_found": min(inputs, expected),
        "controls_complete": inputs >= expected,
        "missing": [],
        "approximate": True,
        "input_elements": inputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["json", "js"], default="json")
    add_condition_arg(parser)
    parser.add_argument("--scenarios", nargs="*", default=None,
                        help="`all` (the mechanics benchmark), a group name, or scenario names")
    args = parser.parse_args()
    selected = resolve_scenarios(getattr(args, "scenarios", None))
    tag = run_tag(args.strategy, args.condition, args.model, group_of(selected))

    by_name = {s.name: s for s in all_scenarios(None)}
    rows = list(read_jsonl(results_path(f"generation-{tag}.jsonl")))
    if not rows:
        raise SystemExit(
            f"no generation results for {tag}; run eval.run_generation first"
        )

    scored: list[dict[str, Any]] = []
    for row in rows:
        scenario = by_name.get(row["scenario"])
        if scenario is None:
            continue
        result = (score_js_row if args.strategy == "js" else score_json_row)(row, scenario)
        scored.append({**{k: row[k] for k in ("scenario", "strategy", "run", "ok")}, **result})

    path = results_path(f"controls-{tag}.jsonl")
    write_jsonl(path, scored)

    usable = [s for s in scored if s.get("scored")]
    complete = sum(1 for s in usable if s.get("controls_complete"))
    found = sum(s.get("controls_found", 0) for s in usable)
    total = sum(s.get("controls_total", 0) for s in usable)

    print(f"\ncontrols completeness ({tag})")
    print(f"  fully complete : {percent(complete, len(usable))}")
    print(f"  parameters     : {percent(found, total)}")
    for name in by_name:
        subset = [s for s in usable if s["scenario"] == name]
        if subset:
            ok = sum(1 for s in subset if s.get("controls_complete"))
            print(f"  {name:16s} {percent(ok, len(subset))}")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
