"""Expert evaluation (RQ4): one CSV row per graded simulation.

    python -m eval.export_expert                       # traces dir from settings
    python -m eval.export_expert --dir path/to/traces  # a copy of the deployed share
    python -m eval.export_expert --raters expert colleague

Joins, by `trace_id`, the three records the deployed app writes beside each
other:

- `feedback.jsonl`: the rater's two answers ("Does the simulation correspond
  to your request?", "Is the physics correct?") and comment;
- `generation-*.jsonl`: what was asked, which strategy and model answered, the
  declared law, validator issues, repairs and the fidelity verdict;
- `requests-*.jsonl`: end-to-end duration and every model call's tokens.

When `eval/results/expert-theory.jsonl` exists (`python -m eval.score_expert`),
each structured simulation also gets the automated verdict beside the grade:
`theory_ok` for the main law, measured as in the benchmark, and `all_laws_ok`
for the live check of every declared law.

A rater may answer the same simulation more than once (each click is sent as it
is given); the last record wins. Every record carries both answers and the
comment as they stood at that moment, so the last one is the rater's final
grade, including a comment they cleared. Makes no model calls.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from eval.common import results_path


def _read_jsonl_dir(directory: Path, pattern: str) -> list[dict[str, Any]]:
    import json

    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob(pattern)):
        for raw in path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if raw:
                try:
                    rows.append(json.loads(raw))
                except ValueError:
                    continue
    return rows


def _latest_answers(feedback: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Collapse repeated submissions to one answer set per (trace, rater): the
    last one, taken whole. Merging field by field would keep a comment the rater
    had cleared, since a cleared comment is stored as `None`."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sorted(feedback, key=lambda r: r.get("created_at") or ""):
        key = (row.get("trace_id") or "", row.get("rater") or row.get("role") or "")
        merged[key] = {
            "trace_id": key[0],
            "rater": key[1],
            **{f: row.get(f) for f in ("matches_request", "physics_correct", "comment", "created_at")},
        }
    return merged


def _theory_verdicts() -> dict[str, dict[str, Any]]:
    """The automated check of each expert scene, by trace, if it was run."""
    from eval.common import read_jsonl

    path = results_path("expert-theory.jsonl")
    if not path.exists():
        return {}
    return {row["trace_id"]: row for row in read_jsonl(path) if row.get("trace_id")}


def build_rows(directory: Path, raters: set[str] | None = None) -> list[dict[str, Any]]:
    theory = _theory_verdicts()
    feedback = _read_jsonl_dir(directory, "feedback.jsonl")
    traces = {t.get("trace_id"): t for t in _read_jsonl_dir(directory, "generation-*.jsonl")}
    requests = {
        r.get("trace_id"): r
        for r in _read_jsonl_dir(directory, "requests-*.jsonl")
        if r.get("trace_id") and r.get("event", "request") == "request"
    }

    rows: list[dict[str, Any]] = []
    for (trace_id, rater), answer in _latest_answers(feedback).items():
        if raters and rater not in raters:
            continue
        trace = traces.get(trace_id, {})
        request = requests.get(trace_id, {})
        spec = trace.get("final_spec") or {}
        expected = spec.get("expected_physics") or {}
        issues = [
            issue.get("code")
            for attempt in trace.get("attempts", [])
            for issue in attempt.get("issues", [])
            if issue.get("severity") != "warning"
        ]
        totals = request.get("totals") or {}
        rows.append({
            "graded_at": answer.get("created_at"),
            "rater": rater,
            "trace_id": trace_id,
            "request": trace.get("request"),
            "conversation": trace.get("conversation"),
            "previous_simulation": trace.get("previous_simulation"),
            "strategy": trace.get("strategy"),
            "deployment": trace.get("model"),
            "matches_request": answer.get("matches_request"),
            "physics_correct": answer.get("physics_correct"),
            "comment": answer.get("comment"),
            "declared_law": expected.get("law") if isinstance(expected, dict) else None,
            "declared_laws": "; ".join(
                ([expected.get("law")] if isinstance(expected, dict) and expected.get("law") else [])
                + [m.get("law") for m in spec.get("more_physics") or [] if isinstance(m, dict)]
            ),
            "succeeded": trace.get("succeeded"),
            "repairs": max(len(trace.get("attempts", [])) - 1, 0) if trace else None,
            "validator_issues": ";".join(i for i in issues if i),
            "fidelity_verdict": (trace.get("fidelity") or {}).get("verdict"),
            "theory_ok": (
                theory[trace_id].get("theory_ok") if theory.get(trace_id, {}).get("theory_scored") else None
            ),
            "all_laws_ok": theory.get(trace_id, {}).get("all_laws_ok"),
            "out_of_scope": trace.get("out_of_scope"),
            "duration_ms": request.get("duration_ms"),
            "model_calls": totals.get("calls"),
            "prompt_tokens": totals.get("prompt_tokens"),
            "completion_tokens": totals.get("completion_tokens"),
        })
    rows.sort(key=lambda r: (r["graded_at"] or "", r["rater"] or ""))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=None, help="traces directory (default: TRACE_DIR)")
    parser.add_argument("--raters", nargs="*", default=None, help="keep only these raters")
    parser.add_argument("--out", default=None, help="CSV path (default: eval/results/expert-feedback.csv)")
    args = parser.parse_args()

    if args.dir:
        directory = Path(args.dir)
    else:
        from simchat.settings import get_settings

        directory = get_settings().trace_path

    rows = build_rows(directory, set(args.raters) if args.raters else None)
    out = Path(args.out) if args.out else results_path("expert-feedback.csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["trace_id"])
        writer.writeheader()
        writer.writerows(rows)

    graded = [r for r in rows if r["physics_correct"] is not None or r["matches_request"] is not None]
    print(f"{len(rows)} graded simulations ({len(graded)} with an answer) -> {out}")
    for strategy in ("json", "js"):
        subset = [r for r in rows if r["strategy"] == strategy]
        if subset:
            match = sum(1 for r in subset if r["matches_request"] is True)
            physics = sum(1 for r in subset if r["physics_correct"] is True)
            # "unclear" is neither a yes nor a no: the scene did not show enough
            # to judge, so it is counted on its own rather than as either.
            unclear = sum(1 for r in subset if r["physics_correct"] == "unclear")
            print(f"  {strategy:<4}: corresponds {match}/{len(subset)}, physics correct {physics}/{len(subset)}"
                  f", physics unclear {unclear}")


if __name__ == "__main__":
    main()
