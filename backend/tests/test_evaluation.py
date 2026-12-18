"""Expert evaluation batches: who may submit, what is queued, how answers are stored."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from simchat import evaluation, request_log
from simchat.schema.examples import load_example_json

AUTHOR = {"X-Access-Key": "author-secret"}


def intent_payload(name: str, confidence: float) -> dict:
    return {"intent": name, "confidence": confidence, "topic": "test",
            "language": "en", "reason": "test"}


@pytest.fixture
def api(monkeypatch):
    """Keys on, and no background worker: the tests answer items themselves."""
    from simchat.__main__ import app
    from simchat.settings import get_settings

    monkeypatch.setenv("AUTHOR_KEY", "author-secret")
    get_settings.cache_clear()
    monkeypatch.setattr(evaluation, "ensure_worker", lambda: None)
    return TestClient(app)


def issue(api, **body) -> dict:
    data = api.post("/api/admin/keys", json={"name": "Prof. A", **body}, headers=AUTHOR).json()
    return {"X-Access-Key": data["key"]}


def test_only_unlimited_keys_may_use_the_evaluation(api) -> None:
    unlimited = issue(api)
    limited = issue(api, limit=10)
    assert api.get("/api/evaluation/items", headers=AUTHOR).status_code == 200
    assert api.get("/api/evaluation/items", headers=unlimited).status_code == 200
    assert api.get("/api/evaluation/items", headers=limited).status_code == 403
    assert api.get("/api/evaluation/items").status_code == 401


def test_each_question_is_queued_once_per_strategy_in_order(api) -> None:
    prof = issue(api)
    response = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["A box on a ramp", "  ", "A pendulum"], "strategies": ["json", "js"],
    })
    assert response.status_code == 200
    items = response.json()["items"]
    assert [(i["question"], i["strategy"]) for i in items] == [
        ("A box on a ramp", "json"), ("A box on a ramp", "js"),
        ("A pendulum", "json"), ("A pendulum", "js"),
    ], "blank questions are dropped"
    assert {i["profile"] for i in items} == {"astra"}, "gpt-6-astra by default"
    assert all(i["status"] == "queued" and i["rater"] == "Prof. A" for i in items)
    assert [i["queue_position"] for i in items] == [0, 1, 2, 3]


def test_a_waiting_question_can_be_edited_or_removed_and_nobody_elses(api) -> None:
    prof, other = issue(api), issue(api, name="Prof. B")
    first, second = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["A box on a ramp", "A pendulum"], "strategies": ["json"],
    }).json()["items"]

    edited = api.patch(f"/api/evaluation/items/{first['id']}", headers=prof,
                       json={"question": "A steel box on a 30 degree ramp"})
    assert edited.json()["item"]["question"] == "A steel box on a 30 degree ramp"
    assert api.patch(f"/api/evaluation/items/{first['id']}", headers=other,
                     json={"question": "x"}).status_code == 409
    assert api.get("/api/evaluation/items", headers=other).json()["items"] == []

    assert api.delete(f"/api/evaluation/items/{second['id']}", headers=prof).status_code == 200
    assert [i["id"] for i in api.get("/api/evaluation/items", headers=prof).json()["items"]] == [first["id"]]


async def test_an_answered_item_stores_its_simulation_and_is_logged(api, scripted) -> None:
    prof = issue(api)
    [queued] = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["Show me a box sliding down a ramp"], "strategies": ["json"], "model": "ethel56",
        "force_simulation": False,
    }).json()["items"]
    scripted([intent_payload("simulation", 0.95), load_example_json("inclined_plane")])

    await evaluation.process(evaluation.get(queued["id"]))

    item = api.get(f"/api/evaluation/items/{queued['id']}", headers=prof).json()
    assert item["status"] == "done" and item["answer_kind"] == "simulation"
    assert item["spec"]["title"] and item["trace_id"]
    line = request_log.read_all()[-1]
    assert line["rater"] == "Prof. A" and line["message"] == "Show me a box sliding down a ramp"
    assert line["trace_id"] == item["trace_id"]
    # Unforced, so only `source` tells it from a chat request.
    assert line["source"] == "evaluation" and line["intent"]["forced"] is False

    # A finished item can be removed from the page; its trace and any grade stay.
    assert api.delete(f"/api/evaluation/items/{queued['id']}", headers=prof).status_code == 200


async def test_a_failed_item_is_recorded_and_can_be_retried(api, scripted) -> None:
    prof = issue(api)
    [queued] = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["Show me a pendulum"], "strategies": ["json"], "force_simulation": False,
    }).json()["items"]
    scripted([RuntimeError("classifier down"), RuntimeError("upstream down")])

    await evaluation.process(evaluation.get(queued["id"]))

    failed = evaluation.get(queued["id"])
    assert failed.status == "failed" and "upstream down" in failed.error
    retried = api.post(f"/api/evaluation/items/{queued['id']}/retry", headers=prof).json()["item"]
    assert retried["status"] == "queued" and retried["error"] is None


def test_an_item_interrupted_by_a_restart_is_queued_again(api) -> None:
    prof = issue(api)
    [queued] = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["Show me a pendulum"], "strategies": ["js"],
    }).json()["items"]
    evaluation._update(queued["id"], status="running")
    assert evaluation.requeue_interrupted() == 1
    assert evaluation.get(queued["id"]).status == "queued"


async def test_a_forced_question_skips_the_classifier_and_is_logged_as_forced(api, scripted) -> None:
    """The default on the evaluation page: a textbook example pasted as it is
    still yields a simulation, and the log keeps it out of the classifier data."""
    prof = issue(api)
    [queued] = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["A 2 kg box rests on a 30 degree incline with mu_s = 0.4."],
        "strategies": ["json"], "model": "ethel56",
    }).json()["items"]
    assert queued["force_simulation"] is True
    # The classifier still runs, to choose between a simulation and a diagram,
    # but its `chat` cannot send a forced question to chat.
    scripted([intent_payload("chat", 0.97), load_example_json("inclined_plane")])

    await evaluation.process(evaluation.get(queued["id"]))

    item = evaluation.get(queued["id"])
    assert item.status == "done" and item.answer_kind == "simulation"
    line = request_log.read_all()[-1]
    assert line["intent"]["forced"] is True and line["intent"]["label"] == "simulation"


def test_stopping_affects_only_my_waiting_questions(api) -> None:
    prof, other = issue(api), issue(api, name="Prof. B")
    mine = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["A box on a ramp", "A pendulum"], "strategies": ["json"],
    }).json()["items"]
    theirs = api.post("/api/evaluation/items", headers=other, json={
        "questions": ["A spring"], "strategies": ["json"],
    }).json()["items"]

    assert api.post(f"/api/evaluation/items/{mine[0]['id']}/stop", headers=prof).json() == {"stopped": 1}
    assert api.post("/api/evaluation/stop", headers=prof).json() == {"stopped": 1}
    assert {evaluation.get(i["id"]).status for i in mine} == {"stopped"}
    assert evaluation.get(theirs[0]["id"]).status == "queued"

    resumed = api.post(f"/api/evaluation/items/{mine[0]['id']}/retry", headers=prof).json()["item"]
    assert resumed["status"] == "queued"


def test_clearing_my_list_leaves_everyone_elses(api) -> None:
    prof, other = issue(api), issue(api, name="Prof. B")
    api.post("/api/evaluation/items", headers=prof, json={"questions": ["A", "B"], "strategies": ["json", "js"]})
    api.post("/api/evaluation/items", headers=other, json={"questions": ["C"], "strategies": ["json"]})

    assert api.delete("/api/evaluation/items", headers=prof).json() == {"removed": 4}
    assert api.get("/api/evaluation/items", headers=prof).json()["items"] == []
    assert len(api.get("/api/evaluation/items", headers=other).json()["items"]) == 1


async def test_a_generation_stopped_midway_is_recorded_as_stopped(api, monkeypatch) -> None:
    import asyncio

    from simchat import answering

    prof = issue(api)
    [queued] = api.post("/api/evaluation/items", headers=prof, json={
        "questions": ["A pendulum"], "strategies": ["js"],
    }).json()["items"]

    started = asyncio.Event()

    async def slow_answer(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(answering, "answer", slow_answer)
    task = asyncio.create_task(evaluation.process(evaluation.get(queued["id"])))
    await started.wait()
    assert evaluation.get(queued["id"]).status == "running"

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert evaluation.get(queued["id"]).status == "stopped"


def test_the_shared_expert_evaluation_is_read_only_and_open_to_every_key(api, tmp_path, monkeypatch) -> None:
    from simchat.routes import evaluation as routes

    shared = {"label": "Expert A", "from": "2026-10-22", "to": "2026-10-23", "questions": [
        {"n": 1, "question": "A box on a ramp", "answers": [
            {"id": "r1", "arm": "json", "spec": load_example_json("inclined_plane"), "html": None,
             "diagram": None, "grade": {"matches_request": True, "physics_correct": True, "comment": None}},
        ]},
    ]}
    path = tmp_path / "expert_set.json"
    path.write_text(__import__("json").dumps(shared), encoding="utf-8")
    monkeypatch.setattr(routes, "EXPERT_SET", path)
    routes._expert_set.cache_clear()

    limited = issue(api, limit=10)
    listing = api.get("/api/evaluation/shared", headers=limited)
    assert listing.status_code == 200
    [answer] = listing.json()["questions"][0]["answers"]
    assert "spec" not in answer and answer["has_simulation"] is True
    one = api.get("/api/evaluation/shared/r1", headers=limited).json()
    assert one["spec"]["title"] and one["grade"]["physics_correct"] is True
    assert api.get("/api/evaluation/shared/nope", headers=limited).status_code == 404
    assert api.get("/api/evaluation/shared").status_code == 401
    routes._expert_set.cache_clear()
