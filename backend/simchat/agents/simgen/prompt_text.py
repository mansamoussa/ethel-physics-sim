"""The generation prompt, assembled from files.

Split out of `generate_json` so that reading it costs nothing. That module
imports the Azure client, which imports `openai`, which on a cloud-synced
working copy takes eighty-four seconds to load at one percent CPU — so any tool
that merely wanted to know what the prompt *says* paid for an HTTP client it
would never call.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from simchat.schema.examples import load_example_json

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

#: Few-shot examples included in the system prompt. Two is enough to fix the
#: conventions (units, ids, dotted paths) without crowding out the student's
#: actual request, and keeps the prompt affordable at scale.
FEWSHOT = ("inclined_plane", "collision")


#: Prompt versions. `final` is the prompt the system uses. `initial` is the
#: version the first RQ2 run used, before one rule per strategy was added from
#: that run's errors; it lives in `prompts/initial/` and exists only so the
#: evaluation can reproduce that run.
CONDITIONS = ("final", "initial")


def prompt_file(strategy: str, condition: str = "final") -> Path:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown prompt version {condition!r}")
    folder = PROMPTS_DIR if condition == "final" else PROMPTS_DIR / "initial"
    return folder / f"system_{strategy}.md"


@lru_cache(maxsize=len(CONDITIONS))
def system_prompt(condition: str = "final") -> str:
    base = prompt_file("json", condition).read_text(encoding="utf-8")
    blocks = [base, "\n## Worked examples\n"]
    for name in FEWSHOT:
        blocks.append(
            f"\n### {name.replace('_', ' ').title()}\n\n```json\n"
            + json.dumps(load_example_json(name), indent=2, ensure_ascii=False)
            + "\n```\n"
        )
    return "".join(blocks)
