"""Intent classification as the flow uses it.

Ethel runs the classifier as a separate HTTP service (`ethelflow/agents/intent/
node_adapter.py` POSTs to `intent.default.svc:8000`). Here it is an in-process
call to a verbatim port of that service (`ethel_classify.py`). This module adds
the two things the flow needs around it, both taken from Ethel's flow rather
than its service: a failed classification defaults to chat, and `matches`
decides, as `unpack_intent` does, whether a result triggers its branch.

The asymmetry that matters: a missed simulation request leaves a student who
asked to *see* something reading prose instead, while a false positive gives
them a simulation they did not need — redundant at worst. So the errors are not
equally bad, and `missed_simulations` is what the RQ3 sweep minimises rather
than plain accuracy. The confidence threshold makes the trade explicit, and RQ3
asks whether Ethel's default of 0.70 suits the simulation intent.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

from simchat.agents.intent import ethel_classify
from simchat.agents.intent.models import (
    DEFAULT_INTENT_OPTIONS,
    IntentOptionsSpec,
    IntentResult,
)

logger = logging.getLogger(__name__)


async def classify(
    messages: list[dict[str, Any]],
    *,
    intent_options: dict[str, Any] | None = None,
    deployment: str | None = None,
) -> IntentResult:
    """Classify the latest message with Ethel's classifier.

    A failure defaults to chat, as Ethel's `unpack_intent` does when the intent
    service errors.
    """
    options = intent_options or copy.deepcopy(DEFAULT_INTENT_OPTIONS)
    try:
        return await ethel_classify.classify(messages, intent_options=options, deployment=deployment)
    except Exception as exc:  # network, auth, deployment gone, rate limit
        # Routing is not worth failing a conversation over. Classification is a
        # *branch selector*, so when it cannot be made the honest move is to take
        # the default branch — ordinary chat — and let the answer itself succeed
        # or fail on its own merits.
        logger.warning("intent classification failed, defaulting to chat: %s", exc)
        spec = IntentOptionsSpec.model_validate(options)
        return IntentResult(
            intent=spec.default_intent,
            confidence=0.0,
            reason=f"classifier unavailable ({type(exc).__name__}); defaulted",
        )


def matches(
    result: IntentResult,
    *,
    intent_options: dict[str, Any] | None = None,
    threshold: float | None = None,
) -> bool:
    """Whether `result` should trigger its specialised branch.

    Ported from `unpack_intent` in `rag_intent_chat.py`: an intent counts as
    matched only if it is a declared option *and* clears the threshold. Note
    that the default intent (`chat`) never needs to match — it is where an
    unmatched message goes.

    The threshold comes from the options, as in Ethel's `normalize_context`. A
    course's environment pod may supply its own `intent_options`, threshold
    included; otherwise the flow defaults apply. `threshold` is an explicit
    override for the RQ3 sweep.
    """
    options = intent_options or DEFAULT_INTENT_OPTIONS
    spec = IntentOptionsSpec.model_validate(options)
    limit = spec.confidence_threshold if threshold is None else threshold

    return (
        result.intent in spec.options
        and result.intent != spec.default_intent
        and result.confidence >= limit
    )
