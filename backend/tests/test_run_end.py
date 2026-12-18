"""A run that ends at the time the request names, and values held at its end.

A reviewer asked for a crate to "run for 3 s, but end earlier if it stops"
and, if it had not stopped by then, to say so. `duration_s` is only a hint for
how long a scene is worth watching, so the run went on, and nothing could be
read at its end.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from simchat.schema.examples import load_example_json
from simchat.schema.spec import SimulationSpec
from simchat.schema.validators import validate

FIXTURES = Path(__file__).parent / "fixtures"


def crate() -> dict:
    return json.loads((FIXTURES / "pulled_crate.json").read_text(encoding="utf-8"))


def codes(payload: dict) -> set[str]:
    return {i.code for i in validate(payload).issues}


def test_a_three_second_run_with_a_value_at_its_end_validates() -> None:
    report = validate(crate())
    assert report.ok and not report.issues, report.as_prompt_feedback()
    spec = SimulationSpec.model_validate(crate())
    assert spec.stop_after_s == 3
    assert [r.at for r in spec.readouts][-1] == "end"


def test_most_scenes_have_no_time_limit() -> None:
    assert SimulationSpec.model_validate(load_example_json("inclined_plane")).stop_after_s is None


def test_the_time_limit_must_be_a_run_time() -> None:
    for bad in (0, -3, 3600):
        payload = crate()
        payload["stop_after_s"] = bad
        assert "stop_time_invalid" in codes(payload)


def test_a_value_at_the_end_without_a_time_limit_is_a_warning() -> None:
    payload = crate()
    payload["stop_after_s"] = None
    report = validate(payload)
    assert report.ok
    assert "readout_end_needs_stop" in {i.code for i in report.issues if i.severity == "warning"}


def test_a_run_that_ends_before_the_law_concludes_is_flagged() -> None:
    swing = copy.deepcopy(load_example_json("pendulum"))
    swing["stop_after_s"] = 0.5
    assert "run_ends_before_outcome" in codes(swing)
    swing["stop_after_s"] = 30
    assert "run_ends_before_outcome" not in codes(swing)


def test_a_crate_that_has_not_stopped_by_the_end_is_not_flagged() -> None:
    # "Has it stopped by 3 s" is the question, not a scene that ends too early.
    assert "run_ends_before_outcome" not in codes(crate())
