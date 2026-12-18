"""The `sim_intent_chat` flow.

Deliberately parallel to `ethelflow/flows/rag_intent_chat.py`, whose
`build_intent_answer` node returns the placeholder

    "*** I would make a {intent} about {topic} ***"

This flow is what replaces that stub.

    normalize_context → classify_intent → unpack_intent ─┬─ simulation ─→ retrieve_context
                                                         │                      ↓
                                                         │                generate_sim
                                                         │                      ↓
                                                         │               build_sim_answer
                                                         └─ chat ───────→ build_chat_answer

The repair loop lives inside `generate_sim` rather than being unrolled into
graph edges: it is a bounded retry against a single node's own output, and
modelling it as edges would put attempt-counter bookkeeping into the graph
state for no benefit.
"""

from __future__ import annotations

import copy
from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from simchat.agents import llm
from simchat.agents.intent import routing as intent_agent
from simchat.agents.intent.models import DEFAULT_INTENT_OPTIONS, IntentResult
from simchat.agents.simgen import generate_json
from simchat.rag import retriever as rag
from simchat.settings import get_settings

CHAT_SYSTEM = """You are a teaching assistant for a university physics course. \
Answer clearly and concisely, at the level of a first-year undergraduate. Use \
LaTeX for mathematics: $...$ inline and $$...$$ for display. If a question \
would be better answered by watching something happen, say so and invite the \
student to ask to see it.

**Write the entire reply in the language the student used.** All of it — any \
apology, any statement of what the simulator cannot do, and the physics \
itself. A reply that opens in English and continues in the student's language \
reads as two voices talking past each other, and it is the shape a hard-coded \
preamble takes when it is glued in front of a generated answer. Keep symbols, \
units and equations as they are; those are the same in every language."""


# ── canned text ───────────────────────────────────────────────────────
#
# Everything the student reads is normally written by the model, in whatever
# language they wrote in. These two cases cannot be: the note beside a `js`
# document has no generated prose to carry it, and the outage message is what
# is said precisely when no model can be reached. Canned text can only be
# translated ahead of time, so it is, for the languages this course is taught
# and asked in. Anything else falls back to English, which is a worse answer
# than a translated one and a much better answer than a wrong-language one.


def _language_key(code: str | None) -> str:
    """Normalise an ISO code from the intent classifier to a bare language."""
    if not code:
        return "en"
    return code.strip().lower().replace("_", "-").split("-")[0]


_JS_NOTE = {
    "en": "Generated as a standalone document, written directly by the model. "
          "It runs in a sandboxed frame.",
    "fr": "Généré sous forme de document autonome, écrit directement par le "
          "modèle. Il s'exécute dans un cadre isolé.",
    "de": "Als eigenständiges Dokument erzeugt, direkt vom Modell geschrieben. "
          "Es läuft in einem isolierten Rahmen.",
    "it": "Generato come documento autonomo, scritto direttamente dal modello. "
          "Viene eseguito in un frame isolato.",
    "es": "Generado como documento independiente, escrito directamente por el "
          "modelo. Se ejecuta en un marco aislado.",
}

#: Beside a `js` page written because the structured simulator could not build
#: the request (`fallback_to_js`). No reason is interpolated, for the reason
#: given below for `_OUT_OF_SCOPE_MESSAGE`.
_FALLBACK_NOTE = {
    "en": "The checked simulator cannot build this, so the model wrote this "
          "simulation directly, without the theory checks. It runs in a "
          "sandboxed frame.",
    "fr": "Le simulateur vérifié ne peut pas construire cela : le modèle a donc "
          "écrit cette simulation directement, sans les vérifications "
          "théoriques. Elle s'exécute dans un cadre isolé.",
    "de": "Der geprüfte Simulator kann dies nicht aufbauen, daher hat das "
          "Modell diese Simulation direkt geschrieben, ohne die Theorieprüfung. "
          "Sie läuft in einem isolierten Rahmen.",
    "it": "Il simulatore verificato non può costruirlo, quindi il modello ha "
          "scritto questa simulazione direttamente, senza i controlli teorici. "
          "Viene eseguita in un frame isolato.",
    "es": "El simulador verificado no puede construir esto, así que el modelo "
          "escribió esta simulación directamente, sin las comprobaciones "
          "teóricas. Se ejecuta en un marco aislado.",
}

#: No interpolation. The obvious version names the physics — "I can't simulate
#: {physics}" — and the phrase to put there comes from the fidelity judge or the
#: intent classifier, which produce English. Dropping an English noun phrase
#: into a French sentence is the same defect as the English preamble this
#: replaced, just smaller. On the one path where no model can be reached, a
#: clean generic sentence in the right language beats a precise one in two.
_OUT_OF_SCOPE_MESSAGE = {
    "en": "I can't simulate that — the simulator only covers rigid-body "
          "mechanics. Ask me to explain it in words instead.",
    "fr": "Je ne peux pas simuler cela : le simulateur ne couvre que la "
          "mécanique des corps rigides. Demande-moi plutôt une explication.",
    "de": "Das kann ich nicht simulieren — der Simulator deckt nur "
          "Starrkörpermechanik ab. Frag mich stattdessen nach einer Erklärung.",
    "it": "Non posso simularlo: il simulatore copre solo la meccanica dei corpi "
          "rigidi. Chiedimi piuttosto una spiegazione.",
    "es": "No puedo simular eso: el simulador solo cubre mecánica de cuerpos "
          "rígidos. Pídeme una explicación en su lugar.",
}

_FAILURE_MESSAGE = {
    "en": "I was not able to build a simulation for that. Try rephrasing, or "
          "ask me to explain it in words instead.",
    "fr": "Je n'ai pas réussi à construire une simulation pour cela. Essaie de "
          "reformuler, ou demande-moi une explication.",
    "de": "Ich konnte dafür keine Simulation bauen. Formuliere es anders, oder "
          "frag mich nach einer Erklärung.",
    "it": "Non sono riuscito a costruire una simulazione. Prova a riformulare, "
          "oppure chiedimi una spiegazione.",
    "es": "No he podido construir una simulación. Prueba a reformularlo, o "
          "pídeme una explicación.",
}


def _outage_message(language: str | None, out_of_scope: bool) -> str:
    table = _OUT_OF_SCOPE_MESSAGE if out_of_scope else _FAILURE_MESSAGE
    return table.get(_language_key(language), table["en"])


class SimIntentState(TypedDict, total=False):
    # input
    messages: list[dict[str, Any]]
    intent_options: dict[str, Any]
    strategy: str
    """Generation strategy for *this* request, defaulting to the configured one.

    Per-request rather than a mutable global, and not by accident. Flipping
    `settings.simgen_strategy` at runtime would change the baseline underneath
    any request already in flight, and RQ2 is precisely the comparison between
    the two strategies — a mislabelled trace there is worse than no trace,
    because nothing downstream can detect it. Carrying the choice in the state
    means the trace records the strategy that actually ran. (`get_settings()`
    is `lru_cache`d, so mutating it would also mean cache surgery.)
    """
    role: Optional[str]
    """Access-key role of the caller; recorded on the trace. See `simchat.auth`."""
    previous_spec: Optional[dict[str, Any]]
    """The most recent structured simulation in the conversation, sent by the
    client so a follow-up can edit it. Used by the `json` strategy only."""
    previous_html: Optional[str]
    """The most recent JavaScript document in the conversation; `js` only."""
    previous_diagram: Optional[dict[str, Any]]
    """The most recent 2D diagram in the conversation, so a follow-up edits it."""
    force_simulation: bool
    """Always build something: never answer in chat.

    Set only by the expert evaluation page, where every question is meant to
    produce something to judge. The classifier still runs, but only to choose
    between a simulation and a 2D diagram (a reviewer's top-down hiker diagram
    is a visualization, not a simulation); a `chat` label becomes a
    simulation. Recorded in the request log as `intent.forced`, so these
    requests never count as classifier decisions (RQ3 evaluates the classifier
    on its own test set)."""

    # intent
    intent_response: dict[str, Any]
    intent: str
    intent_confidence: float
    intent_topic: Optional[str]
    intent_language: Optional[str]
    intent_matched: bool

    # retrieval
    rag_context: str
    rag_sources: list[str]

    # generation
    diagram_spec: Optional[dict[str, Any]]
    """A 2D diagram, from the `visualization` branch with the `json` strategy."""
    simulation_spec: Optional[dict[str, Any]]
    simulation_html: Optional[str]
    """Payload of the `js` baseline. Mutually exclusive with `simulation_spec`:
    that path produces a standalone document, never a spec."""
    generation_issues: list[dict[str, Any]]
    generation_attempts: int
    trace_id: Optional[str]
    out_of_scope: bool
    """The request needed physics the schema cannot express.

    Separate from a failed generation: nothing broke, the simulator is simply
    the wrong instrument for the question. The answer is prose either way, but
    only this case can say *why* — and saying why is what stops the pipeline
    substituting a scene of different physics."""
    requested_physics: str
    """What the student actually asked about, as named by the fidelity judge.
    Empty unless `out_of_scope`."""
    fallback_to_js: bool
    """When the `json` strategy builds nothing, write the simulation as a
    standalone document instead (`generate_js`), without the theory checks.

    Set by the chat, not by the expert evaluation page: there each question is
    answered by both strategies anyway, and a declined `json` item has to stay
    a decline, or a JavaScript page would be graded as a structured one."""
    fell_back: bool
    """The `json` strategy built nothing and the `js` generator answered."""
    declined_trace_id: Optional[str]
    """The `json` generation that built nothing, when `fell_back`."""

    # output
    answer_kind: Literal["text", "simulation", "diagram", "error"]
    assistant_answer: str


# ── nodes ─────────────────────────────────────────────────────────────


def _latest_user_message(state: SimIntentState) -> str:
    for message in reversed(state.get("messages") or []):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


#: Turns of history handed to the generator with the request.
CONTEXT_TURNS = 6
#: Assistant answers are quoted, not repeated in full: a generated explanation
#: runs to several paragraphs and would crowd out the request itself.
CONTEXT_EXCERPT_CHARS = 400


def _conversation_context(state: SimIntentState) -> str:
    """The turns before the request, as the generator's context.

    The intent classifier has always received the whole message list; the
    generator received one string. So a follow-up carried no subject. Asked
    about static and kinetic friction and then for "one simulation example",
    the system produced a projectile: structurally valid, correctly scored, and
    about the wrong thing entirely — a failure no validator could see, because
    nothing downstream of the request knew what the request was about.

    Reported by a reviewer on the deployed instance. Follow-ups are ordinary
    conversation, and the benchmark prompts are all self-contained, so no scored
    run could have produced one.
    """
    messages = state.get("messages") or []
    if len(messages) < 2:
        return ""

    lines: list[str] = []
    for message in messages[-(CONTEXT_TURNS + 1):-1]:
        role = "Student" if message.get("role") == "user" else "Assistant"
        text = " ".join(str(message.get("content") or "").split())
        if not text:
            continue
        if len(text) > CONTEXT_EXCERPT_CHARS:
            text = text[:CONTEXT_EXCERPT_CHARS].rstrip() + "…"
        lines.append(f"{role}: {text}")

    return "\n".join(lines)


async def normalize_context(state: SimIntentState) -> SimIntentState:
    state.setdefault("messages", [])
    if not state.get("intent_options"):
        state["intent_options"] = copy.deepcopy(DEFAULT_INTENT_OPTIONS)
    if not state.get("strategy"):
        state["strategy"] = get_settings().simgen_strategy
    state.setdefault("role", None)

    # Seed every output field so the final state has the same shape whichever
    # branch runs. Without this, a caller has to know which path was taken
    # before it can safely read the result.
    state.setdefault("simulation_spec", None)
    state.setdefault("diagram_spec", None)
    state.setdefault("simulation_html", None)
    state.setdefault("generation_issues", [])
    state.setdefault("generation_attempts", 0)
    state.setdefault("out_of_scope", False)
    state.setdefault("requested_physics", "")
    state.setdefault("trace_id", None)
    state.setdefault("rag_context", "")
    state.setdefault("rag_sources", [])
    state.setdefault("answer_kind", "text")
    state.setdefault("assistant_answer", "")
    return state


async def classify_intent(state: SimIntentState) -> SimIntentState:
    result = await intent_agent.classify(
        state["messages"], intent_options=state["intent_options"]
    )
    response = result.model_dump()
    if state.get("force_simulation"):
        # Something is always built: a diagram when the request is one, a
        # simulation otherwise. Kept at full confidence so the threshold, which
        # belongs to the chat page, cannot send it to chat.
        response["intent"] = "visualization" if result.intent == "visualization" else "simulation"
        response["confidence"] = 1.0
        response["reason"] = f"forced (classifier said {result.intent}): {response.get('reason') or ''}".strip()
    state["intent_response"] = response
    return state


async def unpack_intent(state: SimIntentState) -> SimIntentState:
    """Compute `intent_matched` here, not in the router.

    Ported from `rag_intent_chat.py`, where the same comment appears — a
    conditional edge that recomputes routing logic is a place for the two
    copies to disagree.
    """
    result = IntentResult.model_validate(state.get("intent_response") or {"intent": "chat"})
    state["intent"] = result.intent
    state["intent_topic"] = result.topic
    state["intent_language"] = result.language
    state["intent_confidence"] = result.confidence
    state["intent_matched"] = intent_agent.matches(
        result, intent_options=state["intent_options"]
    )
    return state


def decide_intent_branch(state: SimIntentState) -> str:
    if state.get("intent_matched") and state.get("intent") == "simulation":
        return "simulation"
    # Ethel's `visualization` intent has no handler there yet; here it builds a
    # 2D diagram (json) or a generated page (js). A deliberate departure from
    # the copy of Ethel's flow, made after a reviewer's diagram request was
    # answered in chat with raw HTML.
    if state.get("intent_matched") and state.get("intent") == "visualization":
        return "visualization"
    return "chat"


async def retrieve_context(state: SimIntentState) -> SimIntentState:
    query = state.get("intent_topic") or _latest_user_message(state)
    chunks = await rag.get_retriever().retrieve(query)
    state["rag_context"] = rag.format_context(chunks)
    state["rag_sources"] = [c.source for c in chunks if c.source]
    return state


async def generate_sim(state: SimIntentState) -> SimIntentState:
    request = _latest_user_message(state)
    strategy = state.get("strategy") or get_settings().simgen_strategy
    role = state.get("role")
    conversation = _conversation_context(state)

    if strategy == "js":
        from simchat.agents.simgen import generate_js

        result = await generate_js.generate(
            request,
            context=state.get("rag_context"),
            conversation=conversation,
            previous_html=state.get("previous_html"),
            role=role,
        )
    else:
        result = await generate_json.generate(
            request,
            context=state.get("rag_context"),
            conversation=conversation,
            previous_spec=state.get("previous_spec"),
            role=role,
        )

    state["trace_id"] = result.trace.trace_id
    state["generation_attempts"] = len(result.trace.attempts)
    state["generation_issues"] = (
        [i.as_dict() for i in result.report.issues] if result.report else []
    )
    state["simulation_spec"] = result.spec.model_dump() if result.spec else None
    # `JsGenerationResult.spec` is always None; its payload is `html`. Reading
    # only `spec` would make every `js` generation look like a failure and burn
    # a second model call on a fallback answer for a document that generated
    # fine.
    state["simulation_html"] = getattr(result, "html", None)
    # An out-of-scope request is not a failed generation, and conflating the
    # two costs the student the one useful thing we know: *which* physics they
    # asked for and why no scene can show it.
    state["out_of_scope"] = bool(getattr(result, "out_of_scope", False))
    state["requested_physics"] = getattr(result, "requested_physics", "") or ""
    if not result.spec and not state["simulation_html"]:
        state["assistant_answer"] = result.failure_summary
        if strategy == "json" and state.get("fallback_to_js"):
            await _fall_back_to_js(state, request, conversation, role)
    return state


async def _fall_back_to_js(state: SimIntentState, request: str, conversation: str, role: str | None) -> None:
    """Write the simulation the structured strategy could not build.

    A schema of hand-written physics cannot cover every force a request may
    name; a reviewer's crate pulled by a constant force was declined because
    the schema had no applied force. The student gets a simulation either way,
    and the note beside it says it was built without the theory checks. The
    declined attempt stays in its own trace, named in the request log."""
    from simchat.agents.simgen import generate_js

    declined = state.get("trace_id")
    result = await generate_js.generate(
        request,
        context=state.get("rag_context"),
        conversation=conversation,
        previous_html=state.get("previous_html"),
        role=role,
    )
    if not result.html:
        return  # the decline stands, and is answered in words
    state["fell_back"] = True
    state["declined_trace_id"] = declined
    state["trace_id"] = result.trace.trace_id
    state["generation_attempts"] = len(result.trace.attempts)
    state["generation_issues"] = []
    state["simulation_html"] = result.html


async def generate_visual(state: SimIntentState) -> SimIntentState:
    """A 2D diagram with the `json` strategy; the `js` generator otherwise,
    which already draws diagrams as a page of its own."""
    strategy = state.get("strategy") or get_settings().simgen_strategy
    if strategy == "js":
        return await generate_sim(state)

    from simchat.agents.vizgen import generate_diagram

    result = await generate_diagram.generate(
        _latest_user_message(state),
        context=state.get("rag_context"),
        conversation=_conversation_context(state),
        previous_diagram=state.get("previous_diagram"),
        role=state.get("role"),
    )
    state["trace_id"] = result.trace.trace_id
    state["generation_attempts"] = len(result.trace.attempts)
    state["generation_issues"] = [i.as_dict() for i in result.report.issues] if result.report else []
    state["diagram_spec"] = result.diagram.model_dump() if result.diagram else None
    state["out_of_scope"] = result.out_of_scope
    state["requested_physics"] = result.requested_physics
    return state


def decide_after_visual(state: SimIntentState) -> str:
    """A diagram or a page to show, or the ordinary chat answer.

    Not the "cannot simulate" answer a declined simulation gets: a request for
    a picture of something no diagram can draw (a plot of data nobody gave) is
    best answered in words, without a refusal."""
    if state.get("diagram_spec") or state.get("simulation_html") or state.get("simulation_spec"):
        return "show"
    return "chat"


async def build_visual_answer(state: SimIntentState) -> SimIntentState:
    diagram = state.get("diagram_spec")
    if diagram:
        state["answer_kind"] = "diagram"
        state["assistant_answer"] = diagram.get("explanation", "")
        return state
    return await build_sim_answer(state)


async def build_sim_answer(state: SimIntentState) -> SimIntentState:
    spec = state.get("simulation_spec")
    if spec:
        state["answer_kind"] = "simulation"
        state["assistant_answer"] = spec.get("explanation", "")
        return state

    if state.get("simulation_html"):
        # The `js` baseline. There is no explanation field to lift — the model
        # wrote a whole document — so the card carries a note instead, and the
        # frontend mounts it in the sandboxed frame.
        state["answer_kind"] = "simulation"
        notes = _FALLBACK_NOTE if state.get("fell_back") else _JS_NOTE
        state["assistant_answer"] = notes.get(_language_key(state.get("intent_language")), notes["en"])
        return state

    # Nothing renderable. Two quite different reasons land here, and the
    # student is owed a different answer for each.
    state["answer_kind"] = "text"
    out_of_scope = bool(state.get("out_of_scope"))
    # Only ever reaches the *model*, never the student directly: both fields are
    # English by construction, and the reply is written in the student's
    # language from them rather than around them.
    requested = state.get("requested_physics") or state.get("intent_topic") or "that"

    # The opening line is written by the model along with the rest, not pasted
    # in front of it. A hard-coded preamble is always in one language and the
    # generated explanation is always in the student's, so the two only agree
    # by luck — a French question came back with an English apology followed by
    # a French explanation.
    if out_of_scope:
        # The renderer builds rigid-body mechanics; this asked for something
        # else. Saying so is the whole point — the alternative is a scene of
        # different physics wearing the right title, which renders perfectly
        # and teaches the wrong thing. Offering the nearest mechanical analogue
        # is useful, but only when it is named as an analogue.
        instruction = (
            f"{_latest_user_message(state)}\n\n"
            f"(Answer in words, in the student's own language. This asks about "
            f"{requested}, which the simulator cannot show: it builds rigid "
            "bodies under gravity, friction, collisions, springs, hinges, "
            "inverse-square attraction and buoyancy in still fluid, and nothing "
            "else. Open by saying plainly that you cannot simulate it and why — "
            "one sentence, no apology beyond that — then explain the physics "
            "properly. Finally, if a rigid-body scene would illustrate part of "
            "it by analogy, offer that and say which part it does not capture.)"
        )
    else:
        instruction = (
            f"{_latest_user_message(state)}\n\n"
            "(Answer in words, in the student's own language. A simulation was "
            "attempted and could not be built — say so in one sentence, then "
            "explain the physics instead.)"
        )

    try:
        fallback = await llm.complete(
            [
                {"role": "system", "content": CHAT_SYSTEM},
                {"role": "user", "content": instruction},
            ],
            purpose="fallback",
        )
        state["assistant_answer"] = fallback.text
    except Exception:
        # No model to write it, so this one has to be canned — and canned text
        # can only be translated in advance. The classifier already reports the
        # language, so use it; anything unlisted falls back to English.
        state["assistant_answer"] = _outage_message(
            state.get("intent_language"), out_of_scope
        )
    return state


async def build_chat_answer(state: SimIntentState) -> SimIntentState:
    history = [{"role": "system", "content": CHAT_SYSTEM}]
    for message in state.get("messages") or []:
        if message.get("role") in ("user", "assistant"):
            history.append({"role": message["role"], "content": str(message.get("content") or "")})

    context = state.get("rag_context")
    if context:
        history.insert(1, {"role": "system", "content": f"Course material:\n{context}"})

    result = await llm.complete(history, purpose="chat")
    state["answer_kind"] = "text"
    state["assistant_answer"] = result.text
    return state


# ── graph ─────────────────────────────────────────────────────────────


def build_flow():
    workflow = StateGraph(SimIntentState)

    workflow.add_node("normalize_context", normalize_context)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("unpack_intent", unpack_intent)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("generate_sim", generate_sim)
    workflow.add_node("build_sim_answer", build_sim_answer)
    workflow.add_node("build_chat_answer", build_chat_answer)
    workflow.add_node("retrieve_visual_context", retrieve_context)
    workflow.add_node("generate_visual", generate_visual)
    workflow.add_node("build_visual_answer", build_visual_answer)

    workflow.add_edge(START, "normalize_context")
    workflow.add_edge("normalize_context", "classify_intent")
    workflow.add_edge("classify_intent", "unpack_intent")

    workflow.add_conditional_edges(
        "unpack_intent",
        decide_intent_branch,
        {
            "simulation": "retrieve_context",
            "visualization": "retrieve_visual_context",
            "chat": "build_chat_answer",
        },
    )
    workflow.add_edge("retrieve_visual_context", "generate_visual")
    workflow.add_conditional_edges(
        "generate_visual",
        decide_after_visual,
        {"show": "build_visual_answer", "chat": "build_chat_answer"},
    )
    workflow.add_edge("build_visual_answer", END)

    workflow.add_edge("retrieve_context", "generate_sim")
    workflow.add_edge("generate_sim", "build_sim_answer")
    workflow.add_edge("build_sim_answer", END)
    workflow.add_edge("build_chat_answer", END)

    return workflow.compile()


_compiled = None


def get_flow():
    global _compiled
    if _compiled is None:
        _compiled = build_flow()
    return _compiled


async def run(
    messages: list[dict[str, Any]],
    *,
    intent_options: dict[str, Any] | None = None,
    strategy: str | None = None,
    role: str | None = None,
    previous_spec: dict[str, Any] | None = None,
    previous_html: str | None = None,
    previous_diagram: dict[str, Any] | None = None,
    force_simulation: bool = False,
    fallback_to_js: bool = False,
) -> SimIntentState:
    state: SimIntentState = {"messages": messages}
    if force_simulation:
        state["force_simulation"] = True
    if fallback_to_js:
        state["fallback_to_js"] = True
    if intent_options:
        state["intent_options"] = intent_options
    if strategy:
        state["strategy"] = strategy
    if role:
        state["role"] = role
    if previous_spec:
        state["previous_spec"] = previous_spec
    if previous_html:
        state["previous_html"] = previous_html
    if previous_diagram:
        state["previous_diagram"] = previous_diagram
    return await get_flow().ainvoke(state)
