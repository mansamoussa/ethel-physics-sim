"""Keys issued from the admin page: hashing, limits, revoking, author-only.

Every message counts against a limited key, before any model is called; a key
at its limit is refused with 429 and costs nothing; a revoked key logs out.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from simchat import keys, request_log
from simchat.schema.examples import load_example_json

AUTHOR = {"X-Access-Key": "author-secret"}


def intent_payload(name: str, confidence: float) -> dict:
    return {"intent": name, "confidence": confidence, "topic": "t", "language": "en", "reason": "t"}


@pytest.fixture
def api(monkeypatch):
    from simchat.__main__ import app
    from simchat.settings import get_settings

    monkeypatch.setenv("AUTHOR_KEY", "author-secret")
    get_settings.cache_clear()
    return TestClient(app)


def issue(api, **body) -> tuple[str, dict]:
    response = api.post("/api/admin/keys", json={"name": "Prof. A", **body}, headers=AUTHOR)
    assert response.status_code == 200, response.text
    data = response.json()
    return data["key"], data["entry"]


def test_the_key_is_stored_only_hashed_and_encrypted(api) -> None:
    key, entry = issue(api)
    stored = keys.store_path().read_text(encoding="utf-8")
    assert key not in stored
    assert keys.hash_key(key) in stored
    assert "key_hash" not in entry, "the hash is not sent to the browser either"
    assert "key_enc" not in entry, "nor the encrypted key"
    assert entry["retrievable"] is True


def test_the_author_can_show_a_key_again(api) -> None:
    key, entry = issue(api)
    response = api.get(f"/api/admin/keys/{entry['id']}/key", headers=AUTHOR)
    assert response.status_code == 200
    assert response.json() == {"key": key}
    assert api.get(f"/api/admin/keys/{entry['id']}/key",
                   headers={"X-Access-Key": key}).status_code == 403


def test_a_key_from_before_encryption_is_renewed_not_shown(api) -> None:
    key, entry = issue(api)
    stored = keys.all_keys()  # as a key issued before encryption was stored
    stored[0].key_enc = None
    keys._save(stored)
    assert api.get(f"/api/admin/keys/{entry['id']}/key", headers=AUTHOR).status_code == 404

    renewed = api.post(f"/api/admin/keys/{entry['id']}/regenerate", headers=AUTHOR).json()
    assert renewed["key"] != key
    assert renewed["entry"]["name"] == entry["name"] and renewed["entry"]["retrievable"]
    # The old key now behaves like an unknown one: the session says so and chat
    # refuses it with 401, which sends the browser back to the login page.
    old = {"X-Access-Key": key}
    assert api.get("/api/session", headers=old).json()["authenticated"] is False
    assert api.post("/api/chat", json={"messages": [{"role": "user", "content": "x"}]},
                    headers=old).status_code == 401
    assert api.get("/api/session",
                   headers={"X-Access-Key": renewed["key"]}).json()["name"] == entry["name"]


def test_the_admin_api_is_author_only(api) -> None:
    key, _ = issue(api)
    assert api.get("/api/admin/keys", headers={"X-Access-Key": key}).status_code == 403
    assert api.get("/api/admin/keys").status_code == 401
    assert api.get("/api/admin/keys", headers=AUTHOR).status_code == 200


def test_every_message_counts_and_the_limit_is_enforced(api, scripted) -> None:
    key, _ = issue(api, limit=2)
    headers = {"X-Access-Key": key}
    session = api.get("/api/session", headers=headers).json()
    assert session["name"] == "Prof. A"
    assert session["quota"] == {"limit": 2, "used": 0, "remaining": 2}

    scripted([intent_payload("chat", 0.97), "one", intent_payload("chat", 0.97), "two"])
    first = api.post("/api/chat", json={"messages": [{"role": "user", "content": "a"}]}, headers=headers)
    assert first.json()["quota"]["remaining"] == 1
    second = api.post("/api/chat", json={"messages": [{"role": "user", "content": "b"}]}, headers=headers)
    assert second.json()["quota"]["remaining"] == 0

    stub = scripted([intent_payload("chat", 0.97), "never sent"])
    third = api.post("/api/chat", json={"messages": [{"role": "user", "content": "c"}]}, headers=headers)
    assert third.status_code == 429
    assert stub.call_count == 0, "a key at its limit must not reach the model"

    lines = [l for l in request_log.read_all() if l.get("event") == "request"]
    assert [l["rater"] for l in lines] == ["Prof. A", "Prof. A"]
    assert lines[0]["key_id"]


def test_an_unlimited_key_shows_no_counter(api, scripted) -> None:
    key, entry = issue(api)
    assert entry["limit"] is None
    assert api.get("/api/session", headers={"X-Access-Key": key}).json()["quota"] is None


def test_limits_can_be_changed_and_keys_revoked_or_deleted(api) -> None:
    key, entry = issue(api, limit=5)
    headers = {"X-Access-Key": key}
    patched = api.patch(f"/api/admin/keys/{entry['id']}", json={"unlimited": True}, headers=AUTHOR).json()
    assert patched["entry"]["limit"] is None

    api.patch(f"/api/admin/keys/{entry['id']}", json={"revoked": True}, headers=AUTHOR)
    assert api.get("/api/session", headers=headers).json()["authenticated"] is False

    assert api.delete(f"/api/admin/keys/{entry['id']}", headers=AUTHOR).json() == {"deleted": True}
    assert api.get("/api/admin/keys", headers=AUTHOR).json()["keys"] == []


def test_a_deleted_or_unknown_key_is_sent_back_to_login(api) -> None:
    """Refused with 401, which is what makes the browser drop the stored key
    and show the login page."""
    key, entry = issue(api)
    headers = {"X-Access-Key": key}
    assert api.get("/api/session", headers=headers).json()["authenticated"] is True
    api.delete(f"/api/admin/keys/{entry['id']}", headers=AUTHOR)
    assert api.get("/api/session", headers=headers).json()["authenticated"] is False
    chat = api.post("/api/chat", json={"messages": [{"role": "user", "content": "x"}]}, headers=headers)
    assert chat.status_code == 401
    assert api.post("/api/chat", json={"messages": [{"role": "user", "content": "x"}]},
                    headers={"X-Access-Key": "made-up"}).status_code == 401
