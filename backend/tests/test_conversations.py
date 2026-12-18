"""Saved conversations: each person's own, renamed or deleted at will. Deleting
hides one; it is kept, and so is the research record behind it."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from simchat import conversations, request_log
from simchat.schema.examples import load_example_json

AUTHOR = {"X-Access-Key": "author-secret"}


def intent_payload(name: str, confidence: float) -> dict:
    return {"intent": name, "confidence": confidence, "topic": "test",
            "language": "en", "reason": "test"}


@pytest.fixture
def api(monkeypatch):
    from simchat.__main__ import app
    from simchat.settings import get_settings

    monkeypatch.setenv("AUTHOR_KEY", "author-secret")
    get_settings.cache_clear()
    return TestClient(app)


def issue(api, name: str = "Prof. A", **body) -> dict:
    data = api.post("/api/admin/keys", json={"name": name, **body}, headers=AUTHOR).json()
    return {"X-Access-Key": data["key"]}


def thread(text: str = "Show me a box sliding down a ramp") -> list[dict]:
    return [
        {"id": "a", "role": "user", "kind": "text", "text": text},
        {"id": "b", "role": "assistant", "kind": "simulation", "text": "A box on a ramp.",
         "spec": load_example_json("inclined_plane"), "traceId": "t1"},
    ]


def test_a_saved_conversation_is_listed_and_reopened(api) -> None:
    saved = api.put("/api/conversations/conv-0001", json={"messages": thread()}, headers=AUTHOR)
    assert saved.status_code == 200
    assert saved.json()["title"] == "Show me a box sliding down a ramp"
    [summary] = api.get("/api/conversations", headers=AUTHOR).json()["conversations"]
    assert summary["id"] == "conv-0001" and summary["count"] == 2
    opened = api.get("/api/conversations/conv-0001", headers=AUTHOR).json()
    assert opened["messages"][1]["spec"]["title"] == load_example_json("inclined_plane")["title"]


def test_the_title_follows_the_first_message_until_renamed(api) -> None:
    api.put("/api/conversations/conv-0002", json={"messages": thread("x " * 100)}, headers=AUTHOR)
    title = api.get("/api/conversations", headers=AUTHOR).json()["conversations"][0]["title"]
    assert len(title) <= conversations.TITLE_CHARS and title.endswith("…")
    assert api.patch("/api/conversations/conv-0002", json={"title": "Ramp"}, headers=AUTHOR).json()["title"] == "Ramp"
    api.put("/api/conversations/conv-0002", json={"messages": thread("Another first message")}, headers=AUTHOR)
    assert api.get("/api/conversations/conv-0002", headers=AUTHOR).json()["title"] == "Ramp"


def test_each_key_sees_only_its_own(api) -> None:
    alice, bob = issue(api, "Prof. A"), issue(api, "Prof. B")
    api.put("/api/conversations/conv-alice", json={"messages": thread()}, headers=alice)
    assert api.get("/api/conversations", headers=bob).json()["conversations"] == []
    assert api.get("/api/conversations/conv-alice", headers=bob).status_code == 404
    assert api.delete("/api/conversations/conv-alice", headers=bob).status_code == 404
    assert len(api.get("/api/conversations", headers=alice).json()["conversations"]) == 1
    assert api.get("/api/conversations").status_code == 401


def test_ids_cannot_reach_outside_the_folder(api) -> None:
    assert api.get("/api/conversations/..%2F..%2Fkeys", headers=AUTHOR).status_code in (404, 422)
    assert api.put("/api/conversations/a.b", json={"messages": []}, headers=AUTHOR).status_code == 422


def test_a_message_records_its_conversation_on_the_log_and_the_trace(api, scripted) -> None:
    from simchat.agents.simgen import trace as trace_log

    scripted([intent_payload("simulation", 0.95), load_example_json("inclined_plane")])
    body = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "Show me a box sliding down a ramp"}],
        "conversation_id": "conv-0005",
    }, headers=AUTHOR).json()
    line = request_log.read_all()[-1]
    assert line["conversation_id"] == "conv-0005" and line["trace_id"] == body["trace_id"]
    [trace] = [t for t in trace_log.read_all() if t["trace_id"] == body["trace_id"]]
    assert trace["conversation_id"] == "conv-0005"


def test_deleting_hides_a_conversation_and_keeps_everything_behind_it(api, scripted) -> None:
    from simchat.agents.simgen import trace as trace_log

    scripted([intent_payload("simulation", 0.95), load_example_json("inclined_plane")])
    body = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "Show me a box sliding down a ramp"}],
        "conversation_id": "conv-0003",
    }, headers=AUTHOR).json()
    api.put("/api/conversations/conv-0003", json={"messages": thread()}, headers=AUTHOR)

    assert api.delete("/api/conversations/conv-0003", headers=AUTHOR).json() == {"deleted": True}
    # Gone for its owner...
    assert api.get("/api/conversations", headers=AUTHOR).json()["conversations"] == []
    assert api.get("/api/conversations/conv-0003", headers=AUTHOR).status_code == 404
    assert api.patch("/api/conversations/conv-0003", json={"title": "x"}, headers=AUTHOR).status_code == 404
    assert api.put("/api/conversations/conv-0003", json={"messages": thread()}, headers=AUTHOR).status_code == 409
    assert api.delete("/api/conversations/conv-0003", headers=AUTHOR).status_code == 404
    # ...kept on the server, marked, with its trace and log line.
    from simchat.conversations import _path

    kept = __import__("json").loads(_path("author", "conv-0003").read_text(encoding="utf-8"))
    assert kept["deleted"] is True and kept["deleted_at"] and len(kept["messages"]) == 2
    assert any(line.get("conversation_id") == "conv-0003" for line in request_log.read_all())
    assert any(t["trace_id"] == body["trace_id"] and t["conversation_id"] == "conv-0003"
               for t in trace_log.read_all())


def test_a_request_without_a_conversation_records_none(api, scripted) -> None:
    scripted([intent_payload("simulation", 0.95), load_example_json("inclined_plane")])
    api.post("/api/chat", json={"messages": [{"role": "user", "content": "Show me a ramp"}]}, headers=AUTHOR)
    assert request_log.read_all()[-1]["conversation_id"] is None


def test_a_conversation_past_its_size_is_refused(api, monkeypatch) -> None:
    monkeypatch.setattr(conversations, "MAX_BYTES", 2_000)
    big = thread()
    assert api.put("/api/conversations/conv-0004", json={"messages": big}, headers=AUTHOR).status_code == 413


# ── turns written by the server ──────────────────────────────────────


def test_the_server_writes_the_turn_into_the_conversation(api, scripted) -> None:
    """Saved by the browser after the reply came back, a turn was lost when the
    tab was closed meanwhile; the server now writes it itself."""
    scripted([intent_payload("simulation", 0.95), load_example_json("inclined_plane")])
    body = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "Show me a box sliding down a ramp"}],
        "conversation_id": "conv-0010",
    }, headers=AUTHOR).json()
    saved = api.get("/api/conversations/conv-0010", headers=AUTHOR).json()
    user, reply = saved["messages"]
    assert user["role"] == "user" and user["text"] == "Show me a box sliding down a ramp"
    assert reply["kind"] == "simulation" and reply["traceId"] == body["trace_id"]
    assert reply["spec"]["title"] and reply["durationMs"] >= 0
    assert saved["pending"] is None and saved["title"] == "Show me a box sliding down a ramp"


def test_a_turn_in_progress_shows_a_placeholder(api) -> None:
    pending = conversations.begin_turn("author", "conv-0011", "Show me a pendulum")
    [summary] = api.get("/api/conversations", headers=AUTHOR).json()["conversations"]
    assert summary["pending"] is True
    last = api.get("/api/conversations/conv-0011", headers=AUTHOR).json()["messages"][-1]
    assert last["id"] == pending and last["kind"] == "pending"
    conversations.finish_turn("author", "conv-0011", pending, {"role": "assistant", "kind": "text", "text": "Done."})
    last = api.get("/api/conversations/conv-0011", headers=AUTHOR).json()["messages"][-1]
    assert last["kind"] == "text" and last["text"] == "Done."


def test_a_turn_the_server_never_finished_is_closed_as_interrupted(api, monkeypatch) -> None:
    conversations.begin_turn("author", "conv-0012", "Show me a pendulum")
    monkeypatch.setattr(conversations, "STALE_PENDING_S", -1)
    last = api.get("/api/conversations/conv-0012", headers=AUTHOR).json()["messages"][-1]
    assert last["kind"] == "error" and "interrupted" in last["text"]


def test_a_failed_answer_is_written_as_an_error(api, scripted) -> None:
    scripted([RuntimeError("classifier down"), RuntimeError("upstream down")])
    response = api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "Show me a ramp"}],
        "conversation_id": "conv-0013",
    }, headers=AUTHOR)
    assert response.status_code == 502
    last = api.get("/api/conversations/conv-0013", headers=AUTHOR).json()["messages"][-1]
    assert last["kind"] == "error" and "upstream down" in last["text"]


def test_a_reply_to_a_conversation_deleted_meanwhile_is_dropped(api) -> None:
    pending = conversations.begin_turn("author", "conv-0014", "Show me a pendulum")
    conversations.remove("author", "conv-0014")
    conversations.finish_turn("author", "conv-0014", pending, {"role": "assistant", "kind": "text", "text": "Done."})
    from simchat.conversations import _path

    kept = __import__("json").loads(_path("author", "conv-0014").read_text(encoding="utf-8"))
    assert kept["deleted"] and kept["messages"][-1]["kind"] == "pending"
    assert api.post("/api/chat", json={
        "messages": [{"role": "user", "content": "again"}], "conversation_id": "conv-0014",
    }, headers=AUTHOR).status_code == 409
