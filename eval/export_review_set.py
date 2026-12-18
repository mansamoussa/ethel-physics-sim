"""The benchmark simulations, with the benchmark's own checks, for review by hand.

    python -m eval.export_review_set

Collects every simulation of the main run (final prompts) on both models, both
strategies, from the stored results, and writes them to
`backend/simchat/data/review_set.json`, which the `/review` page serves. Beside
each simulation goes what the benchmark decided about it: whether it rendered,
each predicted and measured value, whether the declared law is the scenario's,
the fidelity judge's verdict, which expected controls are missing, repairs and
validator issues, and, for JavaScript, the static defect findings.

Nothing is generated or re-scored: these are the simulations and verdicts the
thesis reports, so a grade given on the page describes the same scene the
Results chapter counts. Makes no model calls.

`eval/results/` stays out of the Docker image; this curated file is the only
part of it that ships.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.common import EVAL_DIR, all_scenarios, read_jsonl, results_path, run_tag

OUTPUT = EVAL_DIR.parent / "backend" / "simchat" / "data" / "review_set.json"

#: Profile → deployment name shown on the page.
MODELS = {"ethel56": "Ethel_56sol", "astra": "gpt-6-astra"}


def _index(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Rows of one score file by (scenario, run)."""
    return {(r["scenario"], int(r.get("run", 0))): r for r in read_jsonl(path)}


def _group(scenario: Any) -> str:
    if not scenario.expressible:
        return "out_of_domain"
    return "held_out" if scenario.held_out else "anchor"


def _issues(row: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for issue in row.get("issues") or []:
        if isinstance(issue, dict):
            out.append({k: issue.get(k) for k in ("tier", "code", "severity", "path", "message")})
        else:
            out.append({"message": str(issue)})
    return out


def _checks(
    strategy: str,
    gen: dict[str, Any],
    render: dict[str, Any] | None,
    controls: dict[str, Any] | None,
    fidelity: dict[str, Any] | None,
    defects: dict[str, Any] | None,
    expected_law: str,
) -> dict[str, Any]:
    gen_fidelity = gen.get("fidelity") or {}
    checks: dict[str, Any] = {
        "rendered": render.get("rendered") if render else None,
        "render_errors": (render or {}).get("errors") or [],
        "physics": {"scored": False},
        # Every declared law's live check, as the renderer reported it.
        "law_checks": (render or {}).get("law_checks") or [],
        "law": {
            "declared": gen.get("declared_law"),
            "declared_all": gen.get("declared_laws") or [],
            "expected": expected_law or None,
            "match": (fidelity or {}).get("law_match"),
        },
        # The fidelity judge runs on structured specifications only.
        "fidelity": None if strategy == "js" else {
            "verdict": (fidelity or {}).get("judge_verdict") or gen_fidelity.get("verdict"),
            "reason": (fidelity or {}).get("reason") or gen_fidelity.get("reason"),
        },
        "controls": None,
        "repairs": gen.get("repairs"),
        "issues": _issues(gen),
        "defects": None,
    }
    if strategy == "json" and render and render.get("physics_scored"):
        checks["physics"] = {
            "scored": True,
            "ok": render.get("physics_ok"),
            "statement": render.get("statement"),
            "checks": render.get("checks") or [],
            "trials": render.get("trials"),
        }
    if controls and controls.get("scored", True):
        checks["controls"] = {
            "found": controls.get("controls_found"),
            "total": controls.get("controls_total"),
            "complete": controls.get("controls_complete"),
            "missing": controls.get("missing") or [],
            # The JavaScript figure counts input elements; it cannot say what
            # each one changes.
            "approximate": bool(controls.get("approximate")) or strategy == "js",
        }
    if strategy == "js" and defects and defects.get("scored"):
        checks["defects"] = {
            "findings": defects.get("findings") or [],
            "explicit_timestep": defects.get("explicit_timestep"),
        }
    return checks


def build_items() -> list[dict[str, Any]]:
    scenarios = {s.name: s for s in all_scenarios()}
    items: list[dict[str, Any]] = []
    for profile, model in MODELS.items():
        for strategy in ("json", "js"):
            tag = run_tag(strategy, "final", profile)
            render = _index(results_path(f"render-{tag}.jsonl"))
            controls = _index(results_path(f"controls-{tag}.jsonl"))
            fidelity = _index(results_path(f"fidelity-{tag}.jsonl"))
            defects = _index(results_path(f"jsdefects-{tag}.jsonl"))
            for gen in read_jsonl(results_path(f"generation-{tag}.jsonl")):
                name = gen["scenario"]
                key = (name, int(gen.get("run", 0)))
                scenario = scenarios.get(name)
                declined = strategy == "json" and not gen.get("spec")
                item: dict[str, Any] = {
                    "trace_id": gen.get("trace_id"),
                    "scenario": name,
                    "group": _group(scenario) if scenario else None,
                    "law": scenario.law if scenario else gen.get("law"),
                    "prompt": gen.get("prompt"),
                    "run": key[1],
                    "strategy": strategy,
                    "profile": profile,
                    "model": model,
                    "declined": declined,
                    "checks": _checks(
                        strategy, gen, render.get(key), controls.get(key),
                        fidelity.get(key), defects.get(key),
                        scenario.law if scenario else "",
                    ),
                }
                if declined:
                    reason = (gen.get("fidelity") or {}).get("reason")
                    item["declined_reason"] = reason or "No simulation was produced."
                elif strategy == "json":
                    item["spec"] = gen.get("spec")
                else:
                    item["html"] = gen.get("html")
                items.append(item)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    items = build_items()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")

    declined = sum(1 for i in items if i["declined"])
    print(f"{len(items)} simulations ({declined} declined, not graded) -> {args.out}")
    for model in MODELS.values():
        for strategy in ("json", "js"):
            rows = [i for i in items if i["model"] == model and i["strategy"] == strategy]
            in_domain = [i for i in rows if i["group"] != "out_of_domain"]
            rendered = sum(1 for i in in_domain if i["checks"]["rendered"])
            physics = [i["checks"]["physics"] for i in in_domain if i["checks"]["physics"]["scored"]]
            controls = [i["checks"]["controls"] for i in in_domain if i["checks"]["controls"]]
            print(
                f"  {model:12} {strategy:4} rendered {rendered}/{len(in_domain)}"
                f"  physics {sum(1 for p in physics if p['ok'])}/{len(physics)}"
                f"  controls {sum(c['found'] or 0 for c in controls)}/"
                f"{sum(c['total'] or 0 for c in controls)}"
            )


if __name__ == "__main__":
    main()
