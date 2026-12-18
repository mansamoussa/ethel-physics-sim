"""Intent contract, copied from Ethel.

These models mirror `ethelflow/agents/intent/models.py` field for field, and
`DEFAULT_INTENT_OPTIONS` mirrors `ethelflow/flows/rag_intent_chat.py`, including
its `visualization` option, which has no branch here and is answered as chat. The
copy is deliberate: RQ3 asks whether adding a `simulation` intent to Ethel's
classifier works using only a description and examples in the deployment
config. That claim only transfers if what is measured here is shaped exactly
like what production runs.

When this moves into Ethel, the intent work reduces to a config diff.
"""

from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel, Field


class IntentOption(BaseModel):
    description: str = Field(..., min_length=1)
    examples: list[str] | None = None


class IntentOptionsSpec(BaseModel):
    version: int = 1
    default_intent: str = "chat"
    options: Dict[str, IntentOption] = Field(default_factory=dict)
    confidence_threshold: float = 0.70


class IntentResult(BaseModel):
    intent: str
    topic: str | None = None
    confidence: float = 0.0
    language: str | None = None
    reason: str | None = None


#: The `simulation` option extends Ethel's stub entry. Ethel ships with a
#: one-line description and four examples; the extra examples here are the
#: RQ3 experiment — whether richer examples move the confusion matrix.
DEFAULT_INTENT_OPTIONS: dict[str, Any] = {
    "version": 1,
    "default_intent": "chat",
    "options": {
        "simulation": {
            "description": (
                "The student wants to SEE a physical situation play out — an "
                "interactive, visual, animated demonstration they can adjust. "
                "Typically mechanics: objects sliding, falling, colliding, "
                "oscillating, orbiting. Choose this when the student asks to "
                "show, visualise, animate, or demonstrate something, or asks "
                "'what happens if…' about a physical setup they want to watch."
            ),
            # Ethel's classifier shows only the first four examples per intent,
            # so the first four are the varied ones (chosen before the arm E run).
            "examples": [
                "simulate",
                "show me what happens to a box on a steeper ramp",
                "can I see how two balls collide",
                "let me play with the spring constant and see the effect",
                "model this",
                "run a simulation",
                "numerically solve",
                "visualise a pendulum swinging",
                "animate projectile motion at different angles",
                "what does it look like if I double the mass",
                "demonstrate how friction affects sliding",
            ],
        },
        "exercise": {
            "description": (
                "The student wants a practice problem to solve themselves — an "
                "exercise, quiz question, or worked example to attempt."
            ),
            "examples": [
                "give me a practice problem",
                "quiz me on momentum",
                "I want an exercise about friction",
                "can you write a problem like the one in the exam",
            ],
        },
        # Verbatim from Ethel. It claims "visualize" and "draw", which overlap the
        # simulation examples above; that overlap is what RQ3 now measures.
        "visualization": {
            "description": "User wants a visualization (plot/diagram/image).",
            "examples": ["plot", "visualize", "draw", "show me a graph", "make an image"],
        },
        "chat": {
            "description": (
                "An ordinary question answered in words: a definition, an "
                "explanation, a derivation, help with a specific calculation, "
                "or course logistics. This is the default."
            ),
            "examples": [
                "what is Newton's first law",
                "explain the difference between static and kinetic friction",
                "why does the mass cancel in the acceleration formula",
                "derive the range equation",
                "when is the exam",
            ],
        },
    },
    "confidence_threshold": 0.70,
}
