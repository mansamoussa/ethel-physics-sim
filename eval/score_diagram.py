"""Render the `diagrams` benchmark group and check what each diagram shows.

    python -m eval.score_diagram --model astra     # after run_generation --scenarios diagrams

The diagram counterpart of `score_render`. A diagram does not run, so there is
no physics to measure over time; what can go wrong is that it does not draw,
or that what it draws is not what the formulas give. Each generated diagram is
loaded through `/embed?diagram=`, and the readouts and predictions the page
computes (`__diagramReadouts`, `__diagramPredictions`) are compared with
`simchat.physics.vectors` on the same spec: the renderer's mirror of the
formulas against the original. Whether the model's own claims agree with the
formulas was settled before the diagram was shown (validation tier C), and
whether it answers the request is `score_fidelity`'s question.

Writes `results/render-<tag>-diagrams.jsonl`. Needs the frontend dev server.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from typing import Any

from eval.common import (
    add_condition_arg,
    percent,
    read_jsonl,
    resolve_scenarios,
    results_path,
    run_tag,
    write_jsonl,
)


def expected(spec: dict[str, Any]) -> tuple[dict[str, float], list[dict[str, float]]]:
    from simchat.physics import vectors
    from simchat.schema.diagram import DiagramSpec

    d = DiagramSpec.model_validate(spec)
    g = vectors.resolve(d)
    readouts = {r.label: vectors.readout_value(d, g, r) for r in d.readouts}
    predictions = [vectors.predict(d, g, m) for m in d.expected_math]
    return readouts, predictions


def _close(a: Any, b: Any) -> bool:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


async def score(rows: list[dict[str, Any]], base_url: str) -> list[dict[str, Any]]:
    from playwright.async_api import async_playwright

    from simchat.settings import get_settings

    out: list[dict[str, Any]] = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        context = await browser.new_context(viewport={"width": 1100, "height": 700})
        key = get_settings().author_key
        if key:
            await context.add_init_script(f"window.localStorage.setItem('simchat.accessKey', {json.dumps(key)});")
        for row in rows:
            base = {"scenario": row["scenario"], "run": row.get("run"), "strategy": row.get("strategy")}
            spec = row.get("spec")
            if not spec:
                out.append({**base, "rendered": False, "declined": bool(row.get("out_of_scope")), "diagram_ok": None})
                continue
            encoded = base64.urlsafe_b64encode(json.dumps(spec).encode("utf-8")).decode("ascii")
            page = await context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            try:
                await page.goto(f"{base_url}/embed?diagram={encoded}&controls=0")
                await page.wait_for_function("window.__diagramReady === true", timeout=20000)
                shown = await page.evaluate("({r: window.__diagramReadouts, p: window.__diagramPredictions})")
                rendered = await page.locator("svg").count() > 0
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                shown, rendered = {"r": {}, "p": []}, False
            finally:
                await page.close()
            readouts, predictions = expected(spec)
            readouts_agree = all(_close(shown["r"].get(k), v) for k, v in readouts.items())
            predictions_agree = len(shown["p"]) == len(predictions) and all(
                all(_close(got.get(k), v) for k, v in want.items())
                for got, want in zip(shown["p"], predictions)
            )
            ok = rendered and not errors and readouts_agree and predictions_agree
            out.append({
                **base,
                "rendered": rendered and not errors,
                "diagram_ok": ok,
                # Named as `score_render`'s, so the report reads both alike.
                "physics_scored": True,
                "physics_ok": ok,
                "readouts": shown["r"],
                "readouts_agree": readouts_agree,
                "predictions_agree": predictions_agree,
                "errors": errors,
            })
            print(f"[{row['scenario']} run {row.get('run')}] {'ok ' if ok else 'FAIL'}"
                  f"{'' if readouts_agree else ' readouts differ'}{'' if predictions_agree else ' predictions differ'}", flush=True)
        await browser.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_condition_arg(parser)
    parser.add_argument("--base-url", default="http://localhost:5173")
    args = parser.parse_args()

    tag = run_tag("json", args.condition, args.model, "diagrams")
    names = {s.name for s in resolve_scenarios(["diagrams"])}
    rows = [r for r in read_jsonl(results_path(f"generation-{tag}.jsonl")) if r.get("scenario") in names]
    if not rows:
        raise SystemExit(f"no diagram generations for {tag}; run eval.run_generation --scenarios diagrams first")
    scored = asyncio.run(score(rows, args.base_url))
    path = results_path(f"render-{tag}.jsonl")
    write_jsonl(path, scored)
    drawn = [r for r in scored if r.get("diagram_ok") is not None]
    print(f"\ndiagrams ({tag})")
    print(f"  drawn               : {percent(sum(1 for r in scored if r.get('rendered')), len(scored))}")
    print(f"  drawn as the formulas give: {percent(sum(1 for r in drawn if r['diagram_ok']), len(drawn))}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
