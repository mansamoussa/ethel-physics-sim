"""RQ3: intent classification accuracy and threshold sweep.

    python -m eval.run_intent_eval --model ethel56 --arm v2
    python -m eval.run_intent_eval --model ethel56 --arm v1 --testset eval/intent_testset_v1.jsonl
    python -m eval.run_intent_eval --model astra --arm v2-astra

Classifies every message of a test set with Ethel's classifier, reports a
confusion matrix, and sweeps the confidence threshold.

The sweep is the point. Ethel ships a default of 0.70 chosen when `simulation`
was a stub; RQ3 asks whether it suits `simulation` as a real intent. Since
classification is the expensive part and thresholding is free, every message
is classified once and re-thresholded offline.

The two error types are not symmetric. A missed simulation is a student who
asked to see something and got prose; a false positive is at worst redundant.
Both are reported separately, and misses are the number to minimise.

Test sets. `intent_testset_v2.jsonl` is the main one: 116 messages over Ethel's
four intents, with its six follow-up requests placed in the conversations they
continue. `intent_testset_v1.jsonl` holds the same messages, each classified on
its own, which shows what the follow-ups lose without their conversation.

Arms. `--arm X` writes `intent-classified-X.jsonl` / `intent-sweep-X.jsonl`;
the stored arms are `v2` and `v1` on `Ethel_56sol` and `v2-astra` on
gpt-6-astra. `--options` (a JSON file) replaces `DEFAULT_INTENT_OPTIONS`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval.common import percent, read_jsonl, results_path, write_jsonl

TESTSET = Path(__file__).resolve().parent / "intent_testset_v2.jsonl"
LABELS = ("simulation", "exercise", "visualization", "chat")


async def classify_all(
    rows: list[dict[str, Any]], concurrency: int, options: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    from simchat.agents.intent import routing as intent_agent

    semaphore = asyncio.Semaphore(concurrency)
    done = 0

    async def one(row: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        async with semaphore:
            try:
                # A row may carry the conversation it continues (v2 follow-ups);
                # the classifier then sees it as Ethel's flow would send it.
                messages = list(row.get("history") or []) + [
                    {"role": "user", "content": row["text"]}
                ]
                result = await intent_agent.classify(messages, intent_options=options)
                out = {
                    **row,
                    "predicted": result.intent,
                    "confidence": result.confidence,
                    "topic": result.topic,
                    "reason": result.reason,
                }
            except Exception as exc:
                out = {**row, "predicted": None, "confidence": 0.0,
                       "error": f"{type(exc).__name__}: {exc}"}
            done += 1
            print(f"  {done}/{len(rows)}", end="\r", file=sys.stderr, flush=True)
            return out

    return await asyncio.gather(*(one(row) for row in rows))


def apply_threshold(row: dict[str, Any], threshold: float) -> str:
    """What the flow would actually do at this threshold.

    Mirrors `routing.matches`: an intent below the threshold falls back to
    `chat`, so a low-confidence `simulation` counts as a `chat` prediction —
    not as a `simulation` error.
    """
    predicted = row.get("predicted")
    if predicted is None:
        return "chat"
    if predicted == "chat":
        return "chat"
    return predicted if row.get("confidence", 0.0) >= threshold else "chat"


def confusion(rows: list[dict[str, Any]], threshold: float) -> dict[tuple[str, str], int]:
    matrix: Counter[tuple[str, str]] = Counter()
    for row in rows:
        matrix[(row["label"], apply_threshold(row, threshold))] += 1
    return dict(matrix)


def summarise(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    matrix = confusion(rows, threshold)
    total = len(rows)
    correct = sum(count for (actual, predicted), count in matrix.items() if actual == predicted)

    # The two errors are not equally bad, and the direction matters more than
    # the totals. A missed simulation is a student who asked to see something
    # and got prose; a false positive is a student who got a simulation they
    # did not need, which is at worst redundant. So `missed_simulations` is the
    # metric to minimise, and accuracy — which weights the two the same — is
    # reported but is not the number to tune on.
    missed = sum(
        count for (actual, predicted), count in matrix.items()
        if actual == "simulation" and predicted != "simulation"
    )
    false_positives = sum(
        count for (actual, predicted), count in matrix.items()
        if actual != "simulation" and predicted == "simulation"
    )
    simulations = sum(1 for r in rows if r["label"] == "simulation")

    # The confusion Ethel's fourth intent introduces: "visualise" and "show"
    # belong to both descriptions.
    sim_to_vis = matrix.get(("simulation", "visualization"), 0)
    vis_to_sim = matrix.get(("visualization", "simulation"), 0)

    # Per-group accuracy. A test set of prototypical messages scores the same at
    # every threshold and therefore cannot say which threshold is better; the
    # ambiguous groups are the ones that discriminate, so they are broken out.
    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        g = groups.setdefault(row.get("group", "ungrouped"), {"n": 0, "correct": 0, "missed": 0})
        g["n"] += 1
        predicted = apply_threshold(row, threshold)
        if predicted == row["label"]:
            g["correct"] += 1
        elif row["label"] == "simulation":
            g["missed"] += 1
    for g in groups.values():
        g["accuracy"] = g["correct"] / g["n"] if g["n"] else 0.0

    return {
        "threshold": threshold,
        "missed_simulations": missed,
        "simulation_recall": (simulations - missed) / simulations if simulations else 0.0,
        "false_positive_simulations": false_positives,
        "simulation_to_visualization": sim_to_vis,
        "visualization_to_simulation": vis_to_sim,
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "matrix": {f"{a}->{p}": c for (a, p), c in matrix.items()},
        "by_group": groups,
    }


def print_matrix(rows: list[dict[str, Any]], threshold: float) -> None:
    matrix = confusion(rows, threshold)
    width = max(len(label) for label in LABELS) + 2

    print(f"\nconfusion matrix at threshold {threshold:.2f}   (rows = actual)")
    print(" " * width + "".join(f"{p:>{width}}" for p in LABELS))
    for actual in LABELS:
        cells = "".join(f"{matrix.get((actual, p), 0):>{width}}" for p in LABELS)
        print(f"{actual:<{width}}{cells}")


async def main_async(args: argparse.Namespace) -> None:
    suffix = f"-{args.arm}" if args.arm else ""
    stored = results_path(f"intent-classified{suffix}.jsonl")
    options = json.loads(Path(args.options).read_text(encoding="utf-8")) if args.options else None
    testset = Path(args.testset) if args.testset else TESTSET

    if args.reuse and stored.is_file():
        classified = list(read_jsonl(stored))
        print(f"reusing {len(classified)} stored classifications from {stored}")
    else:
        rows = list(read_jsonl(testset))
        if not rows:
            raise SystemExit(f"empty test set: {testset}")
        reused: dict[tuple[str, str], dict[str, Any]] = {}
        if args.reuse_from:
            # Rows whose input is unchanged keep the classification an earlier
            # run of the same classifier gave them; only rows that differ (here:
            # follow-ups that gained their conversation) are sent again.
            for old in read_jsonl(Path(args.reuse_from)):
                if not old.get("history") and not old.get("error"):
                    reused[(old["text"], old["label"])] = old
        todo = [r for r in rows if r.get("history") or (r["text"], r["label"]) not in reused]
        print(f"classifying {len(todo)} messages ({len(rows) - len(todo)} reused)…", file=sys.stderr)
        fresh = iter(await classify_all(todo, args.concurrency, options))
        todo_ids = {id(r) for r in todo}
        classified = [
            next(fresh) if id(r) in todo_ids else {**reused[(r["text"], r["label"])], **r}
            for r in rows
        ]
        write_jsonl(stored, classified)
        print(f"\n-> {stored}")

    errors = [r for r in classified if r.get("error")]
    if errors:
        print(f"\n{len(errors)} classification error(s); first: {errors[0]['error']}")

    print_matrix(classified, args.threshold)
    summary = summarise(classified, args.threshold)
    print(f"\n  missed simulations    : {summary['missed_simulations']}  "
          "(costly: the student asked to see it and got prose)")
    print(f"  false-positive sims   : {summary['false_positive_simulations']}  "
          "(tolerable: an extra simulation is at worst redundant)")
    print(f"  accuracy              : {percent(summary['correct'], summary['total'])}  "
          "(weights both errors equally; do not tune on this)")

    if args.sweep:
        print("\nthreshold sweep")
        print(f"  {'thr':>5} {'missed':>8} {'recall':>9} {'false+':>8} {'accuracy':>10}")
        sweeps = []
        for threshold in args.sweep:
            s = summarise(classified, threshold)
            sweeps.append(s)
            print(f"  {threshold:5.2f} {s['missed_simulations']:8d} "
                  f"{s['simulation_recall'] * 100:8.1f}% "
                  f"{s['false_positive_simulations']:8d} {s['accuracy'] * 100:9.1f}%"
                  f"   sim->vis {s['simulation_to_visualization']}, "
                  f"vis->sim {s['visualization_to_simulation']}")
        write_jsonl(results_path(f"intent-sweep{suffix}.jsonl"), sweeps)

        # Fewest missed simulations first; ties broken by fewer false positives,
        # then by the higher threshold, since a higher one is more conservative
        # when nothing distinguishes them.
        best = min(
            sweeps,
            key=lambda s: (s["missed_simulations"], s["false_positive_simulations"], -s["threshold"]),
        )
        print(f"\n  fewest missed simulations at threshold {best['threshold']:.2f} "
              f"({best['missed_simulations']} missed, recall "
              f"{best['simulation_recall'] * 100:.1f}%, "
              f"{best['false_positive_simulations']} false positives)")

        spread = {s["missed_simulations"] for s in sweeps}
        if len(spread) == 1:
            print("  NOTE: every threshold misses the same number of simulations, so "
                  "this sweep cannot distinguish them. That is a property of the "
                  "test set, not evidence that the threshold does not matter.")

        print("\n  per-group accuracy at each threshold  (ambiguous groups discriminate)")
        groups = sorted(sweeps[0]["by_group"], key=lambda g: (g == "prototypical", g))
        print("    " + f"{'group':<22}" + "".join(f"{s['threshold']:>8.2f}" for s in sweeps))
        for group in groups:
            cells = "".join(f"{s['by_group'][group]['accuracy'] * 100:7.0f}%" for s in sweeps)
            print(f"    {group:<22}{cells}   (n={sweeps[0]['by_group'][group]['n']})")

    by_label: dict[str, list[float]] = defaultdict(list)
    for row in classified:
        if row.get("predicted"):
            by_label[row["label"]].append(row.get("confidence", 0.0))
    print("\nmean confidence by true label")
    for label, values in sorted(by_label.items()):
        print(f"  {label:<12} {sum(values) / len(values):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--sweep", nargs="*", type=float,
                        default=[0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--testset", default=None,
                        help="JSONL test set; defaults to the main set, intent_testset_v2.jsonl")
    parser.add_argument("--options", default=None,
                        help="JSON file of intent options; defaults to DEFAULT_INTENT_OPTIONS")
    parser.add_argument("--reuse-from", default=None,
                        help="classified JSONL of an earlier run; "
                             "rows with unchanged input keep their classification")
    parser.add_argument("--arm", default=None,
                        help="tag for the result files, e.g. v2 or v2-astra")
    parser.add_argument("--reuse", action="store_true",
                        help="re-threshold stored classifications without calling the model")
    parser.add_argument("--model", choices=["ethel56", "astra"], default="astra",
                        help="model profile (default astra); name the arm accordingly, "
                             "e.g. --arm v2-astra, and pass --model ethel56 for the v1 and v2 arms")
    args = parser.parse_args()
    from simchat.agents import llm

    with llm.use_profile(args.model):
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
