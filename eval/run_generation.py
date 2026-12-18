"""RQ2 batch generation.

    python -m eval.run_generation --scenarios all --n 5 --strategy json
    python -m eval.run_generation --scenarios all --n 5 --strategy js

Runs each scenario's prompts N times through the chosen strategy and writes one
row per run. The rows carry the full trace, so `score_*.py` and `report.py`
never need to call a model again — the expensive step happens once.

Prompts within a scenario are cycled rather than all run N times each, so a
budget of N runs is spread across phrasings instead of over-sampling the first.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

from eval.common import (
    Scenario, add_condition_arg, group_of, merge_jsonl, resolve_scenarios, results_path, run_tag,
    write_jsonl,
)


async def run_one(
    scenario: Scenario, prompt: str, strategy: str, index: int, condition: str = "final"
) -> dict[str, Any]:
    from simchat.agents import llm
    from simchat.agents.simgen import generate_js, generate_json

    started = time.perf_counter()
    # Every model call of this run, the fidelity judge included, with its
    # latency and tokens. `tokens` below keeps counting generation attempts
    # only, as the archived runs did, so old and new rows stay comparable.
    with llm.ledger() as calls:
        if strategy == "js":
            result = await generate_js.generate(prompt, scenario=scenario.name, condition=condition)
            payload: dict[str, Any] = {"html": result.html}
        elif scenario.is_diagram:
            # The visualization branch: a 2D diagram, stored under `spec` with
            # `kind: diagram` so the controls and fidelity scorers read it as
            # they read a scene (its controls and readouts have the same shape).
            from simchat.agents.vizgen import generate_diagram

            result = await generate_diagram.generate(prompt, scenario=scenario.name)
            payload = {"spec": result.diagram.model_dump() if result.diagram else None, "kind": "diagram"}
        else:
            result = await generate_json.generate(
                prompt, scenario=scenario.name, condition=condition
            )
            payload = {"spec": result.spec.model_dump() if result.spec else None}

    spec_payload = payload.get("spec")
    declared = None
    declared_laws: list[str] = []
    if isinstance(spec_payload, dict) and payload.get("kind") == "diagram":
        declared_laws = [m.get("law") for m in spec_payload.get("expected_math") or [] if isinstance(m, dict)]
        declared = declared_laws[0] if declared_laws else None
    elif isinstance(spec_payload, dict):
        expected = spec_payload.get("expected_physics") or {}
        declared = expected.get("law") if isinstance(expected, dict) else None
        declared_laws = ([declared] if declared else []) + [
            m.get("law") for m in spec_payload.get("more_physics") or [] if isinstance(m, dict)
        ]

    return {
        "scenario": scenario.name,
        "law": scenario.law,
        "expressible": scenario.expressible,
        # The law the spec claims to demonstrate, compared against the
        # scenario's own `law` by `score_fidelity`. Until that scorer existed
        # `scenario.law` was loaded from every YAML and never read by anything,
        # so a run that answered the collision prompt with a projectile scored
        # full marks for physical correctness — by agreeing with the projectile
        # law it had declared for itself.
        "declared_law": declared,
        "declared_laws": declared_laws,
        "out_of_scope": bool(getattr(result, "out_of_scope", False)),
        "fidelity": result.trace.fidelity,
        "strategy": strategy,
        "condition": condition,
        "run": index,
        "prompt": prompt,
        "ok": result.ok,
        "repairs": result.trace.repair_count,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "trace_id": result.trace.trace_id,
        "issues": [
            issue for attempt in result.trace.attempts for issue in attempt.issues
        ],
        "errors": [a.error for a in result.trace.attempts if a.error],
        "tokens": sum(a.prompt_tokens + a.completion_tokens for a in result.trace.attempts),
        "model": llm.active_profile(),
        "deployment": result.trace.model,
        "calls": [c.as_dict() for c in calls],
        "tokens_all_calls": sum(c.prompt_tokens + c.completion_tokens for c in calls),
        **payload,
    }


async def main_async(args: argparse.Namespace) -> None:
    scenarios = resolve_scenarios(args.scenarios)
    tag = run_tag(args.strategy, args.condition, args.model, group_of(scenarios))
    rows: list[dict[str, Any]] = []

    for scenario in scenarios:
        for i in range(args.n):
            prompt = scenario.prompts[i % len(scenario.prompts)]
            print(f"[{scenario.name} {i + 1}/{args.n}] {tag}: {prompt[:60]}…", flush=True)
            try:
                row = await run_one(scenario, prompt, args.strategy, i, args.condition)
            except Exception as exc:
                row = {
                    "scenario": scenario.name,
                    "law": scenario.law,
                    "strategy": args.strategy,
                    "condition": args.condition,
                    "run": i,
                    "prompt": prompt,
                    "ok": False,
                    "errors": [f"{type(exc).__name__}: {exc}"],
                }
            rows.append(row)
            status = "ok" if row.get("ok") else "FAILED"
            print(f"    -> {status}, {row.get('repairs', 0)} repair(s)", flush=True)

    path = results_path(f"generation-{tag}.jsonl")
    if args.append:
        merge_jsonl(path, rows, {s.name for s in scenarios})
    else:
        write_jsonl(path, rows)

    succeeded = sum(1 for r in rows if r.get("ok"))
    print(f"\n{succeeded}/{len(rows)} generated successfully -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="*", default=["all"])
    parser.add_argument("--n", type=int, default=5, help="runs per scenario")
    parser.add_argument("--strategy", choices=["json", "js"], default="json")
    parser.add_argument(
        "--append", action="store_true",
        help="replace only these scenarios' rows in the existing result file",
    )
    add_condition_arg(parser)
    args = parser.parse_args()
    from simchat.agents import llm

    with llm.use_profile(args.model):
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
