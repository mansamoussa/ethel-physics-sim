"""The author's review of the benchmark simulations: one JSONL line per simulation.

    python -m eval.export_review                       # traces dir from settings
    python -m eval.export_review --dir path/to/traces  # a copy of the deployed share

Joins the author's grades from `feedback.jsonl` (rater `author`, given on the
`/review` page) to the review set `backend/simchat/data/review_set.json`, and
writes `eval/results/author-review.jsonl`. Each line carries the simulation
(model, strategy, scenario, phrasing), the two answers and the comment, and the
benchmark's own verdicts on the same simulation, so the author's judgement and
the benchmark's can be compared directly. Ungraded simulations are included
with empty answers, so the file always has one line per simulation. Makes no
model calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.common import read_jsonl, results_path, write_jsonl
from eval.export_review_set import OUTPUT as REVIEW_SET


def _benchmark(checks: dict[str, Any]) -> dict[str, Any]:
    """The benchmark's verdicts, flattened for comparison."""
    physics = checks.get("physics") or {}
    controls = checks.get("controls") or {}
    fidelity = checks.get("fidelity") or {}
    return {
        "bench_rendered": checks.get("rendered"),
        "bench_physics_ok": physics.get("ok") if physics.get("scored") else None,
        "bench_law_match": (checks.get("law") or {}).get("match"),
        "bench_fidelity": fidelity.get("verdict"),
        "bench_controls": (
            f"{controls.get('found')}/{controls.get('total')}" if controls else None
        ),
        "bench_controls_missing": controls.get("missing") or [],
        "bench_repairs": checks.get("repairs"),
        "bench_js_defects": (checks.get("defects") or {}).get("findings"),
    }


def build_rows(traces_dir: Path, review_set: Path = REVIEW_SET) -> list[dict[str, Any]]:
    items = json.loads(review_set.read_text(encoding="utf-8"))["items"]
    grades: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(traces_dir / "feedback.jsonl"):
        if row.get("rater") != "author":
            continue
        # The store keeps one grade per simulation; on an older copy holding
        # every click, the latest one wins.
        if (row.get("created_at") or "") >= (grades.get(row["trace_id"], {}).get("created_at") or ""):
            grades[row.get("trace_id")] = row

    rows = []
    for item in items:
        grade = grades.get(item["trace_id"], {})
        rows.append({
            "trace_id": item["trace_id"],
            "model": item["model"],
            "strategy": item["strategy"],
            "scenario": item["scenario"],
            "group": item["group"],
            "law": item["law"],
            "run": item["run"],
            "prompt": item["prompt"],
            "declined": item["declined"],
            "matches_request": grade.get("matches_request"),
            "physics_correct": grade.get("physics_correct"),
            "comment": grade.get("comment"),
            "graded_at": grade.get("created_at"),
            **_benchmark(item.get("checks") or {}),
        })
    return rows


def main() -> None:
    from simchat.settings import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=None,
                        help="traces directory holding feedback.jsonl")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    traces_dir = args.dir or get_settings().trace_path
    rows = build_rows(traces_dir)
    out = args.out or results_path("author-review.jsonl")
    write_jsonl(out, rows)

    gradable = [r for r in rows if not r["declined"]]
    graded = [r for r in gradable if r["matches_request"] is not None or r["physics_correct"] is not None]
    print(f"{len(graded)} of {len(gradable)} simulations graded -> {out}")
    unclear = sum(1 for r in graded if r["physics_correct"] == "unclear")
    if unclear:
        print(f"  physics unclear: {unclear}")


if __name__ == "__main__":
    main()
