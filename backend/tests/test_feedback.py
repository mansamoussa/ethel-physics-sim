"""Rater feedback on a simulation (RQ4).

Two binary questions, joined to the generation by `trace_id`. What is pinned
here is mostly that the join works and that failing to record never reaches the
student: a lost data point is a cost to the study, an exception is a broken
page under a working simulation.
"""

from __future__ import annotations

from simchat import feedback


def test_a_response_joins_to_its_generation(tmp_path, monkeypatch) -> None:
    from simchat.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))

    assert feedback.record(
        feedback.Feedback(trace_id="abc123", matches_request=True, physics_correct=False)
    )
    rows = feedback.read_all()
    assert len(rows) == 1
    assert rows[0]["trace_id"] == "abc123"
    # The two answers are stored apart, because they disagree in the cases
    # worth looking at: exactly what was asked for, and wrong physics.
    assert rows[0]["matches_request"] is True
    assert rows[0]["physics_correct"] is False
    get_settings.cache_clear()


def test_half_an_answer_is_still_recorded(tmp_path, monkeypatch) -> None:
    """Each answer is sent as it is given. A rater who answers one question
    and moves on has still told us something, and a form that must be completed
    to count is a form most people abandon."""
    from simchat.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))

    feedback.record(feedback.Feedback(trace_id="t1", matches_request=True))
    rows = feedback.read_all()
    assert rows[0]["matches_request"] is True
    assert rows[0]["physics_correct"] is None
    get_settings.cache_clear()


def test_an_unwritable_store_does_not_raise(tmp_path, monkeypatch) -> None:
    """Feedback that cannot be stored is a lost data point. Raising here would
    take down the response that carries the simulation."""
    from simchat.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))

    def explode(*_args, **_kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(feedback.Path, "open", explode, raising=False)
    monkeypatch.setattr(
        "simchat.feedback.feedback_path", lambda: tmp_path / "nope" / "feedback.jsonl"
    )
    monkeypatch.setattr("pathlib.Path.open", explode)
    assert feedback.record(feedback.Feedback(trace_id="t2", physics_correct=True)) is False
    get_settings.cache_clear()
