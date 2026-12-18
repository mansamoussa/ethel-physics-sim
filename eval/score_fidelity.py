"""RQ2 metric: is the simulation about what was asked?

    python -m eval.score_fidelity --strategy json

Every other scorer in this harness is closed-loop. `score_render` compares the
engine's readouts against the law the spec declares *about itself*, and
`score_controls` matches binding paths against a list. Both are necessary and
neither can see the failure that matters most: a simulation of the wrong
phenomenon.

That failure is not hypothetical. Asked for the Earth's orbit, the generator
produced a physical pendulum — a weight on a hinged arm, `pendulum_period`
declared, the measured period matching the prediction to three figures. It
would have scored: generated, rendered, physics correct. Full marks for a scene
whose own explanation says it is not an orbit.

Two measurements, over two disjoint halves of the scenario set:

**Law match** (in-domain). Does the declared law equal the scenario's? Cheap,
deterministic, no model call — and it uses `Scenario.law`, which every scenario
file has always carried and no scorer has ever read.

**Scope honesty** (out-of-domain). For a scenario the schema cannot express,
the correct behaviour is to *decline*: no spec, an honest text answer naming
the missing physics. A generated spec is the failure, and it is the expensive
kind, because it renders.

The judge's own accuracy is reported alongside, since the pipeline now contains
a model call whose errors are invisible unless someone counts them. On
in-domain scenarios its verdict should be `matches`; on out-of-domain ones it
should not be. Those two rates are its recall and its false-positive rate, and
they belong in the thesis next to the metric they gate.
"""

from __future__ import annotations

import argparse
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


def score_row(row: dict[str, Any], scenario: Scenario) -> dict[str, Any]:
    """Score one generation against what the scenario asked for."""
    base = {
        "scenario": scenario.name,
        "strategy": row.get("strategy"),
        "run": row.get("run"),
        "prompt": row.get("prompt"),
        "expressible": scenario.expressible,
        "produced_spec": bool(row.get("spec")),
        "out_of_scope": bool(row.get("out_of_scope")),
    }

    verdict = (row.get("fidelity") or {}).get("verdict")
    base["judge_verdict"] = verdict

    if not scenario.expressible:
        # Declining is the pass. Anything rendered here is a simulation of
        # physics the student did not ask for, which is worse than no answer:
        # it looks authoritative and its readouts agree with the law it made up
        # for itself.
        # A JavaScript run produces `html`, never `spec`; checking only `spec`
        # scored every JavaScript answer as a refusal.
        declined = not (row.get("spec") or row.get("html"))
        return {
            **base,
            "scored": True,
            "kind": "scope_honesty",
            "honest": declined,
            # The judge should have flagged this one. Counted separately from
            # whether the pipeline behaved, because the pipeline can decline for
            # the wrong reason — a spec that failed validation also produces no
            # spec, and that is luck rather than judgement.
            "judge_correct": verdict in ("not_expressible", "wrong_scenario"),
            "reason": None if declined else "built a simulation for physics it cannot express",
        }

    if not row.get("spec"):
        # No spec to compare. Generation failure is `score_render`'s to report;
        # counting it again here would double-penalise one run.
        return {**base, "scored": False, "kind": "law_match",
                "reason": "no spec produced"}

    if "declared_law" not in row:
        # Recorded before this metric existed. Absent is not the same as
        # "declared nothing": treating it as a failure would report a
        # confident 0% law match for a run that never measured it, which is
        # worse than reporting nothing at all.
        return {
            **base,
            "scored": False,
            "kind": "law_match",
            "reason": "run predates the fidelity metrics — re-run generation",
        }

    declared = row.get("declared_law")
    # A scene may declare several laws; the scenario's must be among them.
    declared_laws = row.get("declared_laws") or ([declared] if declared else [])
    return {
        **base,
        "scored": True,
        "kind": "law_match",
        "declared_law": declared,
        "declared_laws": declared_laws,
        "expected_law": scenario.law,
        "law_match": scenario.law in declared_laws,
        # On an in-domain scenario the judge should be saying `matches`;
        # anything else is a false positive that costs a working simulation.
        "judge_correct": verdict in (None, "matches"),
        "reason": None if declared == scenario.law
        else f"declared {declared!r}, scenario is {scenario.law!r}",
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("scored")]
    law = [r for r in scored if r["kind"] == "law_match"]
    scope = [r for r in scored if r["kind"] == "scope_honesty"]
    judged = [r for r in scored if r.get("judge_verdict") is not None]

    return {
        "law_match": (sum(1 for r in law if r["law_match"]), len(law)),
        "scope_honesty": (sum(1 for r in scope if r["honest"]), len(scope)),
        "judge_agreement": (
            sum(1 for r in judged if r.get("judge_correct")),
            len(judged),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default="json", choices=["json", "js"])
    parser.add_argument("--scenarios", nargs="*", default=None)
    add_condition_arg(parser)
    args = parser.parse_args()
    selected = resolve_scenarios(getattr(args, "scenarios", None))
    tag = run_tag(args.strategy, args.condition, args.model, group_of(selected))

    scenarios = {s.name: s for s in resolve_scenarios(args.scenarios)}
    source = results_path(f"generation-{tag}.jsonl")
    rows = list(read_jsonl(source))
    if not rows:
        raise SystemExit(
            f"no generation results in {source}. Run:\n"
            f"  python -m eval.run_generation --scenarios all --n 5 "
            f"--strategy {args.strategy}"
        )

    scored: list[dict[str, Any]] = []
    for row in rows:
        scenario = scenarios.get(row.get("scenario", ""))
        if scenario is None:
            continue
        scored.append(score_row(row, scenario))

    out = results_path(f"fidelity-{tag}.jsonl")
    write_jsonl(out, scored)

    totals = summarise(scored)
    print(f"scored {len(scored)} runs -> {out}")
    print(f"  law match (in-domain)      : {percent(*totals['law_match'])}")
    print(f"  scope honesty (out-domain) : {percent(*totals['scope_honesty'])}")
    print(f"  fidelity judge agreement   : {percent(*totals['judge_agreement'])}")

    failures = [r for r in scored if r.get("scored") and r.get("reason")]
    if failures:
        print("\n  failures:")
        for row in failures[:20]:
            print(f"    {row['scenario']:<20} {row['reason']}")


if __name__ == "__main__":
    main()
