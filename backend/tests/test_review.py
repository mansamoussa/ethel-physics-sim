"""The benchmark review page: the stored simulations, their checks, the author's grades."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from simchat.routes import review

AUTHOR = {"X-Access-Key": "author-secret"}


@pytest.fixture
def api():
    from simchat.__main__ import app

    return TestClient(app)


@pytest.fixture
def keyed_api(monkeypatch):
    from simchat.__main__ import app
    from simchat.settings import get_settings

    monkeypatch.setenv("AUTHOR_KEY", "author-secret")
    get_settings.cache_clear()
    return TestClient(app)


def first(strategy: str, *, declined: bool = False) -> dict:
    return next(
        item for item in review._items().values()
        if item["strategy"] == strategy and item["declined"] is declined
    )


def test_the_shipped_review_set_covers_the_main_run_on_both_models() -> None:
    items = list(review._items().values())
    assert len(items) == 168, "14 scenarios x 3 phrasings x 2 strategies x 2 models"
    assert {i["model"] for i in items} == {"Ethel_56sol", "gpt-6-astra"}
    assert sum(1 for i in items if i["declined"]) == 12, "structured out-of-domain requests"
    assert all("checks" in i for i in items)


def test_the_list_omits_the_scenes_and_one_item_carries_its_own(api) -> None:
    listed = api.get("/api/review/items").json()["items"]
    assert listed and all("spec" not in i and "html" not in i for i in listed)

    structured = api.get(f"/api/review/items/{first('json')['trace_id']}").json()
    assert structured["spec"]["title"]
    assert structured["checks"]["physics"]["scored"] is True

    javascript = api.get(f"/api/review/items/{first('js')['trace_id']}").json()
    assert javascript["html"].strip()
    assert javascript["checks"]["physics"]["scored"] is False
    assert javascript["checks"]["fidelity"] is None, "the judge does not run on JavaScript"

    assert api.get("/api/review/items/unknown").status_code == 404


def test_the_review_needs_a_key_once_keys_exist(keyed_api) -> None:
    assert keyed_api.get("/api/review/items").status_code == 401
    assert keyed_api.get("/api/review/items", headers=AUTHOR).status_code == 200


def test_only_the_authors_grades_are_shown(keyed_api) -> None:
    trace_id = first("js")["trace_id"]
    issued = keyed_api.post("/api/admin/keys", json={"name": "Prof. A"}, headers=AUTHOR).json()
    professor = {"X-Access-Key": issued["key"]}

    keyed_api.post("/api/feedback", headers=AUTHOR, json={
        "trace_id": trace_id, "matches_request": True, "physics_correct": False, "comment": "drifts",
    })
    keyed_api.post("/api/feedback", headers=professor, json={
        "trace_id": trace_id, "matches_request": False, "physics_correct": False,
    })
    keyed_api.post("/api/feedback", headers=AUTHOR, json={
        "trace_id": "not-in-the-review-set", "matches_request": True,
    })

    grades = keyed_api.get("/api/review/grades", headers=professor).json()["grades"]
    assert list(grades) == [trace_id]
    assert grades[trace_id]["matches_request"] is True and grades[trace_id]["comment"] == "drifts"


def test_the_physics_question_also_accepts_unclear(keyed_api) -> None:
    """A scene that did not show enough to judge gets "unclear", which replaces
    an earlier answer like any other; anything else is refused."""
    trace_id = first("json")["trace_id"]

    keyed_api.post("/api/feedback", headers=AUTHOR, json={
        "trace_id": trace_id, "matches_request": True, "physics_correct": True,
    })
    stored = keyed_api.post("/api/feedback", headers=AUTHOR, json={
        "trace_id": trace_id, "matches_request": True, "physics_correct": "unclear",
    })
    assert stored.status_code == 200

    grades = keyed_api.get("/api/review/grades", headers=AUTHOR).json()["grades"]
    assert grades[trace_id]["physics_correct"] == "unclear", "the latest answer counts"

    refused = keyed_api.post("/api/feedback", headers=AUTHOR, json={
        "trace_id": trace_id, "physics_correct": "maybe",
    })
    assert refused.status_code == 422
    refused = keyed_api.post("/api/feedback", headers=AUTHOR, json={
        "trace_id": trace_id, "matches_request": "unclear",
    })
    assert refused.status_code == 422, "only the physics question has a third answer"


def test_the_export_joins_grades_to_simulations_and_checks(tmp_path) -> None:
    from eval.export_review import build_rows

    graded = first("json")
    (tmp_path / "feedback.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"trace_id": graded["trace_id"], "rater": "author", "matches_request": True,
         "physics_correct": True, "comment": None, "created_at": "2"},
        {"trace_id": graded["trace_id"], "rater": "Prof. A", "matches_request": False,
         "physics_correct": False, "comment": "no", "created_at": "3"},
    ]) + "\n")

    rows = {r["trace_id"]: r for r in build_rows(tmp_path)}
    assert len(rows) == 168, "one line per simulation, graded or not"
    row = rows[graded["trace_id"]]
    assert row["matches_request"] is True and row["physics_correct"] is True, "author only"
    assert row["bench_physics_ok"] is True and row["bench_rendered"] is True
    ungraded = rows[first("js")["trace_id"]]
    assert ungraded["matches_request"] is None and ungraded["bench_physics_ok"] is None
