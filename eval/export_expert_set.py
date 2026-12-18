"""Export an expert's chat evaluation for the shared view of the evaluation page.

    python -m eval.export_expert_set --rater "Name"       # Expert A, from the copied Azure logs
    python -m eval.export_expert_set --rater "Name" --label "Expert B"

The first expert evaluated in the chat rather than on the evaluation page: each
question of a textbook asked once with each strategy, and every simulation
graded below it, on 22 and 23 October 2026 (`--since`; what came before was
trying the system out). Those answers live in the Azure request logs and traces,
copied into `traces/` (`requests_azure-*.jsonl`, `generation_azure-*.jsonl`).
This joins them into `backend/simchat/data/expert_set.json`, which the
evaluation page serves read-only to every key holder, as the benchmark review
set is (`eval/export_review_set.py`).

**Anonymised.** The expert appears under `--label` only: the thesis names no
expert, and neither does the page. Key ids and rater names are left out.

**One entry per request**, grouped by question in the order asked:

- `arm` is what answered: `json` (a checked scene), `js` (code the model
  wrote), `json_fallback` (asked of JSON, which built nothing, then written as
  JavaScript without the checks) or `text` (no simulation).
- The grade is the expert's latest for that simulation, as the request log
  keeps every one given.
- A message that is not a scenario of its own ("Show as a simulation") is a
  follow-up, filed under the question it followed in the same conversation.
- Timing text pasted from the chat page at the start of a message ("41.5 s")
  is removed from the question, not from the logs.
- Requests in `EXCLUDED` are left out, each for the reason given there: none
  of them carries a grade, except the one asked on another model. What remains
  is one answer per question and strategy.
- Grades in `AMENDED` were settled with the expert after the evaluation, on
  the cleaned set; they override the logged fields they name.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
TRACES = REPO / "traces"
OUTPUT = REPO / "backend" / "simchat" / "data" / "expert_set.json"

#: How the expert's questions open, as pasted from the textbook list.
SCENARIO_PREFIX = "I need a simulation for the following scenario:"
#: The answer time the chat shows, pasted along with the next question.
_PASTED_TIME = re.compile(r"^\s*(\d+(?:\.\d+)?\s*s|\d+\s*m\s*\d+\s*s)\s*\n")

#: Requests that are not evaluation data, by request id, with the reason.
EXCLUDED = {
    "9e7ad8fdb5da42fba0a1aefb68640645":
        "question 1 asked again on Ethel_56sol; every other answer is gpt-6-astra, "
        "and the gpt-6-astra answer is graded",
    "43013746b5b1469bb2bd6e584deeec16":
        "question 5 asked twice with the structured strategy five minutes apart; "
        "neither fallback was graded, the second is kept",
    "1a91f9596f65455998b0781e2193aeff":
        "follow-up to the text answer of question 11, ungraded; the question was "
        "asked again and that fallback is graded",
    "2249db0716854786bc146384cad5d15a":
        "question 26 failed to load because the expert's laptop lost its network "
        "connection (the expert's own comment); asked again",
    "9f15283002654b539fb8efc5861df745":
        "question 26 failed to load because the expert's laptop lost its network "
        "connection (the expert's own comment); asked again",
    "0af696b6fd90498ea700e7f7d591f5da":
        "question 11 answered in text, nothing to grade; the simulation the "
        "expert asked for next is kept",
    "c3f63d91841247b7a2c21c0549937e9b":
        "question 19 answered in text, nothing to grade; the simulation the "
        "expert asked for next is kept",
}


#: Grades the expert gave or changed on 20 November 2026, after seeing the
#: cleaned set, by request id. They replace what the request log holds for
#: those fields; the rest of the logged grade stays.
AMENDED = {
    # Glider, fallback: left ungraded in the chat; "correct on both questions".
    "28c341": {"matches_request": True, "physics_correct": True},
    # Mass on a spring, structured: "unclear" in the chat. The total energy of
    # an ideal undamped oscillator falls at the default settings, so the
    # physics is wrong as observed, whatever the cause.
    "8cc091": {"physics_correct": False,
               "comment": "Very hard to judge frequency. Also, based on amplitude, seems to loose "
                          "energy. Suspected numerical issue."},
    # RC circuit, JavaScript: only a comment in the chat; "runs fine".
    "77fd63": {"matches_request": True, "physics_correct": True},
    # Two charges, JavaScript: a script error, so no simulation corresponds to
    # the request; the physics stays unclear, as nothing can be assessed.
    "528353": {"matches_request": False, "physics_correct": "unclear"},
}


def _amended(request_id: str) -> dict[str, Any] | None:
    return next((v for k, v in AMENDED.items() if request_id.startswith(k)), None)


def _jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clean(message: str) -> str:
    """The question as asked, without timing text pasted in front of it."""
    return _PASTED_TIME.sub("", message or "", count=1).strip()


def _key(question: str) -> str:
    return " ".join(question.replace(SCENARIO_PREFIX, "").split()).lower()


def arm(request: dict[str, Any]) -> str:
    if request.get("fell_back"):
        return "json_fallback"
    if request.get("answer_kind") not in ("simulation", "diagram"):
        return "text"
    return request.get("strategy") or "json"


def build(rater: str, traces: Path, since: str = "") -> dict[str, Any]:
    logs = _jsonl(sorted(traces.glob("requests_azure-*.jsonl")))
    generations = {g["trace_id"]: g for g in _jsonl(sorted(traces.glob("generation_azure-*.jsonl")))}
    requests = sorted(
        (r for r in logs if r.get("event") == "request" and r.get("rater") == rater
         and r["started_at"] >= since),
        key=lambda r: r["started_at"],
    )
    grades: dict[str, dict[str, Any]] = {}
    for f in sorted((r for r in logs if r.get("event") == "feedback" and r.get("rater") == rater),
                    key=lambda f: f["created_at"]):
        grades[f["trace_id"]] = f

    questions: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    last_in_conversation: dict[str | None, dict[str, Any]] = {}
    for r in requests:
        text = clean(r.get("message") or "")
        conversation = r.get("conversation_id")
        follow_up = bool(conversation) and not text.startswith(SCENARIO_PREFIX) and conversation in last_in_conversation
        if follow_up:
            question = last_in_conversation[conversation]
        else:
            question = by_key.get(_key(text))
            if question is None:
                question = {"n": len(questions) + 1, "question": text.replace(SCENARIO_PREFIX, "").strip(),
                            "answers": []}
                questions.append(question)
                by_key[_key(text)] = question
        if conversation:
            last_in_conversation[conversation] = question
        # Left out only now, once grouped: a follow-up to an excluded answer
        # still belongs to the question that answer was filed under.
        if r["request_id"] in EXCLUDED:
            continue

        trace = generations.get(r.get("trace_id") or "") or {}
        declined = generations.get(r.get("declined_trace_id") or "") or {}
        final = trace.get("final_spec") or {}
        grade = grades.get(r.get("trace_id") or "")
        amended = _amended(r["request_id"])
        if grade or amended:
            grade = {
                "matches_request": (grade or {}).get("matches_request"),
                "physics_correct": (grade or {}).get("physics_correct"),
                "comment": (grade or {}).get("comment"),
                "graded_at": (grade or {}).get("created_at"),
                **(amended or {}),
            }
        a = arm(r)
        answer = {
            "id": r["request_id"],
            "arm": a,
            "strategy": r.get("strategy"),
            "model": r.get("profile"),
            "asked_at": r["started_at"],
            "duration_ms": r.get("duration_ms"),
            "follow_up": text if follow_up else None,
            "trace_id": r.get("trace_id"),
            "answer_kind": r.get("answer_kind"),
            "out_of_scope": bool(r.get("out_of_scope")),
            # What the structured strategy said when it built nothing: the
            # judge's reading of the request, from the declined trace.
            "declined": (declined.get("fidelity") or trace.get("fidelity")) if a in ("json_fallback", "text") else None,
            "spec": final if a == "json" and trace.get("strategy") == "json" and final else None,
            "diagram": final if trace.get("strategy") == "diagram" and final else None,
            "html": final.get("html") if a in ("js", "json_fallback") else None,
            "grade": grade,
        }
        question["answers"].append(answer)

    return {"questions": questions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rater", required=True, help="the rater name in the logs")
    parser.add_argument("--label", default="Expert A", help="how the page names the expert")
    parser.add_argument("--traces", type=Path, default=TRACES)
    parser.add_argument("--since", default="2026-10-22",
                        help="first day of the evaluation (UTC); earlier requests were trials")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    data = build(args.rater, args.traces, args.since)
    answers = [a for q in data["questions"] for a in q["answers"]]
    if not answers:
        raise SystemExit(f"no requests by {args.rater!r} in {args.traces}/requests_azure-*.jsonl")
    out = {
        "label": args.label,
        "from": min(a["asked_at"] for a in answers)[:10],
        "to": max(a["asked_at"] for a in answers)[:10],
        **data,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    graded = sum(1 for a in answers if a["grade"])
    arms: dict[str, int] = {}
    for a in answers:
        arms[a["arm"]] = arms.get(a["arm"], 0) + 1
    print(f"{args.label}: {len(data['questions'])} questions, {len(answers)} answers, {graded} graded, "
          f"by arm {arms} -> {args.out}")


if __name__ == "__main__":
    main()
