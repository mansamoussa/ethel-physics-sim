"""Collect scored results into the tables the thesis needs.

    python -m eval.report
    python -m eval.report --latex > ../../results.tex

Reads whatever result files exist and reports the RQ2 metrics side by side —
physical correctness, render success, controls completeness — plus the repair
statistics, which are the direct evidence for whether the validation-and-repair
loop earns its cost.

Fidelity is reported apart from the rest, because it answers a different
question. The other metrics ask whether a simulation works; fidelity asks
whether it is a simulation of what was requested, and a scene can score
perfectly on all of the first while failing the second — which is how an orbit
request came back as a fully validated pendulum. Averaging the two together
would hide exactly the failure the metric was added to expose.
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any

from eval.common import CONDITIONS, RESULTS_DIR, percent, read_jsonl, results_path, run_tag

#: Every arm whose files exist is reported: baseline and refined, per strategy.
STRATEGIES = tuple(run_tag(s, c) for c in CONDITIONS for s in ("json", "js")) + tuple(
    run_tag(s, "final", "astra") for s in ("json", "js")
)


def load(strategy: str) -> dict[str, list[dict[str, Any]]]:
    return {
        "generation": list(read_jsonl(results_path(f"generation-{strategy}.jsonl"))),
        "render": list(read_jsonl(results_path(f"render-{strategy}.jsonl"))),
        "controls": list(read_jsonl(results_path(f"controls-{strategy}.jsonl"))),
        "fidelity": list(read_jsonl(results_path(f"fidelity-{strategy}.jsonl"))),
    }


def metrics(data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    generation = data["generation"]
    render = data["render"]
    controls = [c for c in data["controls"] if c.get("scored")]
    checked = [r for r in render if r.get("physics_scored")]

    fidelity = [f for f in data.get("fidelity", []) if f.get("scored")]
    law = [f for f in fidelity if f.get("kind") == "law_match"]
    scope = [f for f in fidelity if f.get("kind") == "scope_honesty"]
    judged = [f for f in fidelity if f.get("judge_verdict") is not None]

    # Generation is counted over in-domain scenarios only. On an out-of-domain
    # one, *not* generating is the correct outcome, so folding those runs in
    # would score a pipeline down for behaving properly — and reward one that
    # substitutes physics.
    in_domain = [g for g in generation if g.get("expressible", True)]
    generated_ok = sum(1 for g in in_domain if g.get("ok"))
    repairs = [g.get("repairs", 0) for g in in_domain if g.get("ok")]

    return {
        "law_match": (sum(1 for f in law if f.get("law_match")), len(law)),
        "scope_honesty": (sum(1 for f in scope if f.get("honest")), len(scope)),
        "judge_agreement": (
            sum(1 for f in judged if f.get("judge_correct")), len(judged),
        ),
        "runs": len(generation),
        "generated": (generated_ok, len(in_domain)),
        "rendered": (sum(1 for r in render if r.get("rendered")), len(render)),
        "physics": (sum(1 for r in checked if r.get("physics_ok")), len(checked)),
        # Every declared law, by the renderer's live checks (runs from before
        # live checks have none and show "--").
        "all_laws": (
            sum(1 for r in render if r.get("all_laws_ok") is True),
            sum(1 for r in render if r.get("all_laws_ok") is not None),
        ),
        "controls": (sum(1 for c in controls if c.get("controls_complete")), len(controls)),
        "controls_params": (
            sum(c.get("controls_found", 0) for c in controls),
            sum(c.get("controls_total", 0) for c in controls),
        ),
        "mean_tokens": (
            sum(g.get("tokens", 0) for g in generation) / len(generation)
            if generation else 0
        ),
        "first_try": (sum(1 for r in repairs if r == 0), len(repairs)),
        "mean_repairs": sum(repairs) / len(repairs) if repairs else 0.0,
        "mean_latency_ms": (
            sum(g.get("latency_ms", 0) for g in generation) / len(generation)
            if generation else 0
        ),
        "substituted": (
            sum(
                1 for g in generation
                if not g.get("expressible", True) and g.get("ok")
            ),
            sum(1 for g in generation if not g.get("expressible", True)),
        ),
    }


def issue_histogram(data: dict[str, list[dict[str, Any]]]) -> Counter:
    """Which validators actually fire — the error-pattern analysis RQ2 asks for."""
    counter: Counter = Counter()
    for row in data["generation"]:
        for issue in row.get("issues", []):
            if issue.get("severity") != "warning":
                counter[issue.get("code", "?")] += 1
    return counter


def print_text_report() -> None:
    _print_text_report()
    print_group_reports()


def _print_text_report() -> None:
    available = {s: load(s) for s in STRATEGIES}
    available = {s: d for s, d in available.items() if d["generation"]}

    if not available:
        raise SystemExit(
            f"no results in {RESULTS_DIR}. Run:\n"
            "  python -m eval.run_generation --scenarios all --n 5 --strategy json\n"
            "  python -m eval.score_render --strategy json\n"
            "  python -m eval.score_controls --strategy json\n"
            "  python -m eval.score_fidelity --strategy json"
        )

    print("=" * 66)
    print("RQ2 — generation strategy comparison")
    print("=" * 66)

    rows = [
        ("generated (validated)", "generated"),
        ("render success", "rendered"),
        ("physical correctness", "physics"),
        ("  every declared law (live)", "all_laws"),
        ("controls completeness", "controls"),
        ("  expected params exposed", "controls_params"),
        ("valid on first attempt", "first_try"),
    ]
    computed = {s: metrics(d) for s, d in available.items()}

    header = f"{'metric':<26}" + "".join(f"{s:>20}" for s in computed)
    print(header)
    print("-" * len(header))
    for label, key in rows:
        cells = "".join(f"{percent(*computed[s][key]):>20}" for s in computed)
        print(f"{label:<26}{cells}")
    print(f"{'mean repairs':<26}" + "".join(f"{computed[s]['mean_repairs']:>20.2f}" for s in computed))
    print(f"{'mean latency (s)':<26}" + "".join(
        f"{computed[s]['mean_latency_ms'] / 1000:>20.1f}" for s in computed))
    print(f"{'mean tokens':<26}" + "".join(
        f"{computed[s]['mean_tokens']:>20,.0f}" for s in computed))

    # Reported below the table, not in it. These two are measured over
    # different scenario sets from everything above — in-domain and
    # out-of-domain respectively — so a column that mixed them with render
    # success would be an average over incomparable denominators.
    if any(computed[s]["law_match"][1] or computed[s]["scope_honesty"][1] for s in computed):
        print()
        print("fidelity — is the simulation about what was asked?")
        for label, key in (
            ("declared law matches scenario", "law_match"),
            ("declined when inexpressible", "scope_honesty"),
            ("fidelity judge agreed", "judge_agreement"),
        ):
            cells = "".join(f"{percent(*computed[s][key]):>20}" for s in computed)
            print(f"  {label:<24}{cells}")

        substituted = {s: computed[s]["substituted"] for s in computed}
        if any(total for _, total in substituted.values()):
            cells = "".join(f"{percent(*substituted[s]):>20}" for s in computed)
            print(f"  {'substituted physics':<24}{cells}")
            print(
                "    (a rendered simulation for a request the schema cannot "
                "express — the failure that\n     scores full marks on every "
                "other metric)"
            )

    for strategy, data in available.items():
        histogram = issue_histogram(data)
        if not histogram:
            continue
        print(f"\nvalidation failures by type ({strategy})")
        for code, count in histogram.most_common(12):
            print(f"  {code:<34} {count:>4}")

    parity = list(read_jsonl(results_path("render-parity.jsonl")))
    if parity:
        ok = sum(1 for p in parity if p.get("rendered"))
        physics_ok = sum(1 for p in parity if p.get("physics_ok"))
        print(f"\nrenderer parity (hand-authored reference specs)")
        print(f"  rendered  : {percent(ok, len(parity))}")
        print(f"  physics ok: {percent(physics_ok, len(parity))}")
        for row in parity:
            mark = "ok" if row.get("physics_ok") else ("rendered" if row.get("rendered") else "FAIL")
            print(f"    {row['scenario']:<18} {mark}")

    for suffix, title in (
        ("-v2", "Ethel's classifier, v2 with conversations (main result)"),
        ("-v1", "Ethel's classifier, v1 without conversations"),
        ("-v2-astra", "Ethel's classifier on gpt-6-astra, v2"),
    ):
        sweep = list(read_jsonl(results_path(f"intent-sweep{suffix}.jsonl")))
        if not sweep:
            continue
        print("\n" + "=" * 66)
        print(f"RQ3 — intent detection ({title})")
        print("=" * 66)
        print(f"  {'threshold':>10} {'accuracy':>10} {'missed':>8} {'false+':>8} {'sim->vis':>9}")
        for row in sweep:
            print(f"  {row['threshold']:>10.2f} {row['accuracy'] * 100:>9.1f}% "
                  f"{row['missed_simulations']:>8} {row['false_positive_simulations']:>8} "
                  f"{row.get('simulation_to_visualization', 0):>9}")


#: Benchmark groups beside the RQ2 one, each reported in a table of its own.
EXTRA_GROUPS = {
    "diagrams": "2D diagrams (the visualization intent)",
    "kinematics": "motion given in advance (kinematics without forces)",
}


def print_group_reports() -> None:
    """One table per extra group, for every arm whose files exist."""
    for group, title in EXTRA_GROUPS.items():
        arms = [(tag, load(f"{tag}-{group}")) for tag in STRATEGIES]
        arms = [(tag, data) for tag, data in arms if data["generation"]]
        if not arms:
            continue
        print()
        print("=" * 66)
        print(f"{group} — {title}")
        print("=" * 66)
        rows = [metrics(data) for _, data in arms]
        print(f"{'metric':<30}" + "".join(f"{tag:>20}" for tag, _ in arms))
        lines = [
            ("generated (validated)", "generated"),
            ("rendered", "rendered"),
            ("diagram as the formulas give" if group == "diagrams" else "agrees with theory", "physics"),
            ("controls completeness", "controls"),
            ("declared law matches", "law_match"),
            ("valid on first attempt", "first_try"),
        ]
        for label, key in lines:
            print(f"{label:<30}" + "".join(f"{percent(*m[key]):>20}" for m in rows))
        print(f"{'mean latency (s)':<30}" + "".join(f"{m['mean_latency_ms'] / 1000:>20.1f}" for m in rows))


def print_latex_report() -> None:
    available = {s: load(s) for s in STRATEGIES}
    available = {s: d for s, d in available.items() if d["generation"]}
    computed = {s: metrics(d) for s, d in available.items()}
    if not computed:
        raise SystemExit("no results to tabulate")

    def cell(strategy: str, key: str) -> str:
        n, d = computed[strategy][key]
        return f"{100 * n / d:.0f}\\%" if d else "--"

    columns = "l" + "r" * len(computed)
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Generation strategy comparison (RQ2).}")
    print("\\label{tab:rq2}")
    print(f"\\begin{{tabular}}{{{columns}}}")
    print("\\toprule")
    print("Metric & " + " & ".join(s.upper() for s in computed) + " \\\\")
    print("\\midrule")
    for label, key in [
        ("Generated (passes validation)", "generated"),
        ("Render success rate", "rendered"),
        ("Physical correctness", "physics"),
        ("Controls completeness", "controls"),
        ("Expected parameters exposed", "controls_params"),
        ("Valid on first attempt", "first_try"),
    ]:
        print(f"{label} & " + " & ".join(cell(s, key) for s in computed) + " \\\\")
    # Below the rule, because these are measured over different scenario sets
    # from the rows above — in-domain and out-of-domain respectively — and a
    # reader who takes the table as one denominator will misread them.
    print("\\midrule")
    for label, key in [
        ("Declared law matches request", "law_match"),
        ("Declined when inexpressible", "scope_honesty"),
    ]:
        print(f"{label} & " + " & ".join(cell(s, key) for s in computed) + " \\\\")
    print("\\midrule")
    print("Mean repairs & " + " & ".join(
        f"{computed[s]['mean_repairs']:.2f}" for s in computed) + " \\\\")
    print("Mean latency (s) & " + " & ".join(
        f"{computed[s]['mean_latency_ms'] / 1000:.1f}" for s in computed) + " \\\\")
    print("Mean tokens & " + " & ".join(
        f"{computed[s]['mean_tokens']:,.0f}".replace(",", "{,}") for s in computed) + " \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex", action="store_true", help="emit a LaTeX table")
    args = parser.parse_args()
    (print_latex_report if args.latex else print_text_report)()


if __name__ == "__main__":
    main()
