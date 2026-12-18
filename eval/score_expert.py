"""The automated level of the expert evaluation: each graded structured
simulation measured against its own declared laws.

    python -m eval.score_expert                       # traces dir from settings
    python -m eval.score_expert --dir path/to/traces  # a copy of the deployed share

A reviewer proposed a two-level evaluation: the experts judge the simulations
generated from their own requests, and the same simulations are compared with
calibrated references. The benchmark already does the second for its fixed
scenarios; this does it for the experts' scenes, with the benchmark's own
measurement (`score_render.run_in_browser` and `score_physics`, three trials,
majority verdict) and the renderer's live check of every declared law. No model
is called: the specifications are read from the traces.

Writes `results/expert-theory.jsonl`, one row per graded structured simulation;
`export_expert.py` sets the verdicts beside the grades. Needs the frontend dev
server (and the backend, for the access key), as `score_render` does.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eval.common import results_path, write_jsonl
from eval.export_expert import _latest_answers, _read_jsonl_dir
from eval.score_render import (
    embed_url,
    majority_all_laws,
    majority_trial,
    run_in_browser,
    score_physics,
)


# How long a scene runs before it is read when its law sets no time of its own
# (`settle_time` stretches it for a flight or a period). Taken from the
# benchmark's scenarios for the same law, so an expert's scene is read as a
# benchmark one is: a fixed 8 s read every ramp after its box had slid off the
# end, and scored thirteen correct friction scenes as wrong.
FALLBACK_SETTLE_S = 8.0


def settle_by_law() -> dict[str, float]:
    from eval.common import all_scenarios

    out: dict[str, float] = {}
    for scenario in all_scenarios():
        if scenario.law:
            out[scenario.law] = max(out.get(scenario.law, 0.0), scenario.after_s)
    return out


def graded_specs(directory: Path, raters: set[str] | None) -> list[dict[str, Any]]:
    """The structured simulations someone graded, each with its specification."""
    answers = _latest_answers(_read_jsonl_dir(directory, "feedback.jsonl"))
    traces = {t.get("trace_id"): t for t in _read_jsonl_dir(directory, "generation-*.jsonl")}
    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for (trace_id, rater), _ in answers.items():
        if raters and rater not in raters:
            continue
        trace = traces.get(trace_id) or {}
        spec = trace.get("final_spec")
        if trace.get("strategy") != "json" or not spec or trace_id in seen:
            continue
        seen.add(trace_id)
        jobs.append({"trace_id": trace_id, "request": trace.get("request"), "spec": spec})
    return jobs


async def score(jobs: list[dict[str, Any]], base_url: str, repeat: int) -> list[dict[str, Any]]:
    from playwright.async_api import async_playwright

    from simchat.settings import get_settings

    settle = settle_by_law()
    rows: list[dict[str, Any]] = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        context = await browser.new_context(viewport={"width": 1000, "height": 700})
        key = get_settings().author_key
        if key:
            await context.add_init_script(
                f"window.localStorage.setItem('simchat.accessKey', {json.dumps(key)});"
            )
        for job in jobs:
            spec = job["spec"]
            main = spec.get("expected_physics") or {}
            # An expert's scene may rightly stay still (a crate that holds on
            # its ramp), so motion is not required; the law decides.
            scenario = SimpleNamespace(expect_motion=False, tolerance=main.get("tolerance", 0.05))
            url = embed_url(base_url, spec)
            trials = []
            for _ in range(repeat):
                page = await context.new_page()
                try:
                    result = await run_in_browser(page, url, settle.get(main.get("law") or "", FALLBACK_SETTLE_S))
                finally:
                    await page.close()
                trials.append((result, score_physics(result, scenario)))
            result, physics = majority_trial(trials)
            rows.append({
                "trace_id": job["trace_id"],
                "request": job["request"],
                "rendered": result.get("rendered"),
                "declared_laws": [
                    law for law in [main.get("law")] + [m.get("law") for m in spec.get("more_physics") or []]
                    if law
                ],
                # The harness's own measurement of the main law, as in the benchmark.
                "theory_scored": physics.get("physics_scored"),
                "theory_ok": physics.get("physics_ok"),
                # The renderer's live check of every declared law.
                "law_checks": result.get("law_checks") or [],
                "all_laws_ok": majority_all_laws(trials),
                "trials": len(trials),
            })
            mark = {True: "agrees", False: "DIFFERS", None: "not measured"}
            main_ok = physics.get("physics_ok") if physics.get("physics_scored") else None
            print(
                f"[{job['trace_id'][:8]}] main law {mark[main_ok]}, every law "
                f"{mark[rows[-1]['all_laws_ok']]} | {(job['request'] or '')[:60]}",
                flush=True,
            )
        await browser.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=None, help="traces directory")
    parser.add_argument("--raters", nargs="*", default=None, help="only these raters' grades")
    parser.add_argument("--base-url", default="http://localhost:5173")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    from simchat.settings import get_settings

    directory = args.dir or get_settings().trace_path
    jobs = graded_specs(directory, set(args.raters) if args.raters else None)
    print(f"{len(jobs)} graded structured simulations in {directory}")
    rows = asyncio.run(score(jobs, args.base_url, args.repeat))
    out = results_path("expert-theory.jsonl")
    write_jsonl(out, rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

