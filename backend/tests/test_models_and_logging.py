"""Model profiles, the per-request call ledger, the request log and raters.

What is pinned here: a request never mixes models; every model call a request
makes is recorded with its purpose, deployment and tokens; each request leaves
one log line even when it fails; and each expert's feedback carries their name.
No test reaches a real deployment — clients are fakes or scripted.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from simchat import feedback, request_log
from simchat.agents import llm
from simchat.schema.examples import load_example_json


def intent_payload(name: str, confidence: float) -> dict:
    return {"intent": name, "confidence": confidence, "topic": "test",
            "language": "en", "reason": "test"}


class FakeClient:
    """Answers every completion with `text` and a fixed usage."""

    def __init__(self, text: str = "{}", fail: Exception | None = None) -> None:
        self.text = text
        self.fail = fail
        self.models: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.models.append(kwargs["model"])
        if self.fail:
            raise self.fail
        usage = SimpleNamespace(
            prompt_tokens=120, completion_tokens=30,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=7),
        )
        message = SimpleNamespace(content=self.text, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


# ── profiles ──────────────────────────────────────────────────────────


def test_each_profile_resolves_its_own_deployments() -> None:
    assert llm.active_profile() == "ethel56"
    assert llm.default_deployment() != "gpt-6-astra"
    with llm.use_profile("astra"):
        assert llm.active_profile() == "astra"
        # One deployment for every kind of call: a request never mixes models.
        assert {llm.default_deployment(k) for k in ("reasoning", "intent", "fidelity")} == {
            "gpt-6-astra"
        }
    assert llm.active_profile() == "ethel56", "the profile is scoped to the block"


def test_an_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError):
        with llm.use_profile("gpt-5-mystery"):
            pass


def test_a_profile_without_its_key_says_which_variable_to_set(monkeypatch) -> None:
    from simchat.settings import get_settings

    monkeypatch.setenv("AZURE_ASTRA_OPENAI_API_KEY", "")
    get_settings.cache_clear()
    with pytest.raises(llm.LLMError, match="AZURE_ASTRA_OPENAI_API_KEY"):
        llm.get_client("astra")


# ── ledger ────────────────────────────────────────────────────────────


async def test_the_ledger_records_every_call_with_its_purpose(monkeypatch) -> None:
    client = FakeClient(text='{"ok": true}')
    monkeypatch.setattr(llm, "get_client", lambda *_a, **_k: client)

    with llm.use_profile("astra"), llm.ledger() as calls:
        await llm.complete_structured([{"role": "user", "content": "x"}],
                                      schema={"type": "object"}, schema_name="t",
                                      purpose="generate")
        await llm.complete([{"role": "user", "content": "y"}], purpose="judge")

    assert [c.purpose for c in calls] == ["generate", "judge"]
    assert {c.deployment for c in calls} == {"gpt-6-astra"}
    assert client.models == ["gpt-6-astra", "gpt-6-astra"]
    assert calls[0].prompt_tokens == 120 and calls[0].completion_tokens == 30
    assert calls[0].reasoning_tokens == 7
    assert all(c.profile == "astra" for c in calls)


async def test_a_failed_call_is_recorded_before_it_is_raised(monkeypatch) -> None:
    client = FakeClient(fail=RuntimeError("rate limited"))
    monkeypatch.setattr(llm, "get_client", lambda *_a, **_k: client)

    with llm.ledger() as calls:
        with pytest.raises(RuntimeError):
            await llm.complete([{"role": "user", "content": "x"}], purpose="chat")

    assert len(calls) == 1
    assert "rate limited" in calls[0].error


async def test_ethels_classifier_is_logged_without_changing_it(scripted) -> None:
    """The verbatim port is wrapped from outside, so its calls reach the ledger."""
    from simchat.agents.intent import ethel_classify
    from simchat.agents.intent.models import DEFAULT_INTENT_OPTIONS

    scripted([intent_payload("simulation", 0.9)])
    with llm.ledger() as calls:
        result = await ethel_classify.classify(
            [{"role": "user", "content": "show me a ramp"}],
            intent_options=DEFAULT_INTENT_OPTIONS,
        )
    assert result.intent == "simulation"
    assert [c.purpose for c in calls] == ["intent"]


# ── request log and raters, through the API ───────────────────────────


@pytest.fixture
def api():
    from simchat.__main__ import app

    return TestClient(app)


def test_every_request_leaves_one_log_line(api, scripted) -> None:
    scripted([intent_payload("simulation", 0.95), load_example_json("inclined_plane")])
    response = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "show me a box on a ramp"}],
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["kind"] == "simulation" and body["model"] == "ethel56"

    lines = request_log.read_all()
    assert len(lines) == 1
    line = lines[0]
    assert line["event"] == "request"
    assert line["trace_id"] == body["trace_id"]
    assert line["profile"] == "ethel56"
    assert line["duration_ms"] >= 0
    assert line["intent"]["label"] == "simulation"
    assert [c["purpose"] for c in line["calls"]][:1] == ["intent"]
    assert line["totals"]["calls"] == len(line["calls"])
    assert line["message"] == "show me a box on a ramp"
    assert line["source"] == "chat"


def test_a_message_answered_as_text_is_logged_with_what_was_asked(api, scripted) -> None:
    """A simulation request the classifier missed leaves no generation trace;
    the request log is then the only record of what was asked."""
    scripted([intent_payload("chat", 0.9), "Here is how friction works..."])
    api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "what would a 45 degree slope look like?"}],
    })
    line = request_log.read_all()[-1]
    assert line["answer_kind"] == "text" and line["trace_id"] is None
    assert line["message"] == "what would a 45 degree slope look like?"


def test_a_failed_request_is_logged_too(api, scripted) -> None:
    # A failed classification falls back to chat by design, so the request only
    # fails when the chat answer cannot be written either.
    scripted([RuntimeError("classifier down"), RuntimeError("upstream down")])
    response = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "show me a box on a ramp"}],
    })
    assert response.status_code == 502
    line = request_log.read_all()[-1]
    assert "upstream down" in line["error"]
    assert line["answer_kind"] == "error"


def test_only_the_latest_grade_of_a_simulation_is_kept(api) -> None:
    """Each click sends both answers and the comment as they stand, so the last
    save is the grade; earlier ones are replaced, in both places they are kept."""
    for body in (
        {"trace_id": "t1", "matches_request": True},
        {"trace_id": "t1", "matches_request": True, "physics_correct": False},
        {"trace_id": "t1", "matches_request": False, "physics_correct": False, "comment": "wrong"},
        {"trace_id": "t2", "matches_request": True},
    ):
        assert api.post("/api/feedback", json=body).status_code == 200

    grades = {row["trace_id"]: row for row in feedback.read_all()}
    assert len(feedback.read_all()) == 2, "one grade per simulation"
    assert grades["t1"]["matches_request"] is False and grades["t1"]["comment"] == "wrong"

    logged = [l for l in request_log.read_all() if l.get("event") == "feedback"]
    assert sorted(l["trace_id"] for l in logged) == ["t1", "t2"]
    assert next(l for l in logged if l["trace_id"] == "t1")["comment"] == "wrong"


def test_a_request_may_choose_the_model(api, scripted) -> None:
    scripted([intent_payload("chat", 0.97), "An answer."])
    response = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "what is work?"}], "model": "astra",
    })
    assert response.status_code == 200
    assert response.json()["model"] == "astra"
    assert request_log.read_all()[-1]["profile"] == "astra"


def test_an_issued_key_identifies_its_rater_in_every_log(api, monkeypatch) -> None:
    from simchat.settings import get_settings

    monkeypatch.setenv("AUTHOR_KEY", "author-secret")
    get_settings.cache_clear()
    created = api.post("/api/admin/keys", json={"name": "Prof. A"},
                       headers={"X-Access-Key": "author-secret"}).json()
    key = created["key"]

    response = api.post(
        "/api/feedback",
        json={"trace_id": "t-js", "matches_request": True, "physics_correct": False,
              "comment": "wrong period"},
        headers={"X-Access-Key": key},
    )
    assert response.status_code == 200 and response.json()["stored"] is True
    row = feedback.read_all()[-1]
    assert row["rater"] == "Prof. A"
    assert row["matches_request"] is True and row["physics_correct"] is False
    # The grade is in the request log too.
    logged = [l for l in request_log.read_all() if l.get("event") == "feedback"]
    assert logged and logged[-1]["rater"] == "Prof. A"
    assert logged[-1]["physics_correct"] is False and logged[-1]["trace_id"] == "t-js"

    assert api.post("/api/feedback", json={"trace_id": "t"},
                    headers={"X-Access-Key": "wrong"}).status_code == 401


def test_the_expert_export_joins_feedback_to_its_generation(tmp_path) -> None:
    from eval.export_expert import build_rows

    # Every save carries both answers and the comment as they stand, so the
    # last record is the rater's final grade.
    (tmp_path / "feedback.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"trace_id": "t1", "rater": "expert", "matches_request": True, "physics_correct": None,
         "comment": None, "created_at": "1"},
        {"trace_id": "t1", "rater": "expert", "matches_request": True, "physics_correct": False,
         "comment": "too slow", "created_at": "2"},
        # The rater then cleared the comment: it must not survive in the export.
        {"trace_id": "t1", "rater": "expert", "matches_request": True, "physics_correct": False,
         "comment": None, "created_at": "3"},
        # An older row with the previous questions is still read.
        {"trace_id": "t0", "role": "reviewer", "accurate": True, "useful": True, "created_at": "0"},
    ]) + "\n")
    (tmp_path / "generation-2026-09-28.jsonl").write_text(json.dumps({
        "trace_id": "t1", "request": "I mean visually", "strategy": "js", "model": "gpt-6-astra",
        "conversation": "Student: Visualise a mass on a spring", "previous_simulation": False,
        "attempts": [{"issues": []}], "succeeded": True,
    }) + "\n")
    (tmp_path / "requests-2026-09-28.jsonl").write_text(json.dumps({
        "trace_id": "t1", "duration_ms": 41000,
        "totals": {"calls": 2, "prompt_tokens": 900, "completion_tokens": 8000},
    }) + "\n")

    rows = {r["trace_id"]: r for r in build_rows(tmp_path)}
    assert rows["t1"]["matches_request"] is True
    assert rows["t1"]["physics_correct"] is False
    assert rows["t1"]["comment"] is None, "a cleared comment stays cleared"
    assert rows["t1"]["conversation"] == "Student: Visualise a mass on a spring", (
        "a follow-up is exported with the turns it continues"
    )
    assert rows["t1"]["strategy"] == "js" and rows["t1"]["duration_ms"] == 41000
    assert rows["t0"]["matches_request"] is None
