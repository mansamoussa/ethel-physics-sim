"""Does the simulation show what the student asked for?

Every other check in the pipeline is closed-loop. Tier A asks whether the spec
parses, tier B whether it is physically buildable, tier C whether it agrees
with *the law it declares itself*. A spec can pass all three and still be a
simulation of something else entirely — and that is not hypothetical. Asked to
show the Earth orbiting the Sun, the generator returned a physical pendulum: a
weight on a hinged arm, `expected_physics.law` set to `pendulum_period`, the
predicted period matching the rendered one exactly. Perfectly self-consistent,
fully validated, and not an orbit. Its own explanation said so.

Nothing in `schema.validators` can catch that, because the validators never see
the request. They are handed a spec and asked whether it holds together. This
module asks the other question, and it is the only place in the pipeline where
the student's words and the finished scene are compared.

Two failure modes come back, and they need opposite responses:

`wrong_scenario`
    The physics is expressible and the generator built the wrong thing. Worth
    one more repair round, with the mismatch as the feedback.

`not_expressible`
    The request needs physics the schema cannot represent — a fluid, a charge,
    a thermodynamic cycle. No amount of repair fixes that, and repairing is
    exactly what produces the pendulum: told to try again, the model reaches
    for the nearest expressible shape and relabels it. The honest answer is
    prose, and `flows.sim_intent_chat` gives it.

The judge is a cost, so it is gated behind `FIDELITY_CHECK` and runs once, on
the spec that already passed validation --- never on a candidate that is about
to be repaired anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from simchat.agents import llm
from simchat.schema.spec import SimulationSpec
from simchat.settings import get_settings

#: What the schema can and cannot build, stated for the judge.
#
# Kept as prose rather than derived from the models, because the question is
# not "which fields exist" but "which physics do those fields add up to" — and
# the answer changes only when a physics family is added, which is a deliberate
# act that should update this text in the same commit.
CAPABILITIES = """\
The renderer builds rigid-body mechanics and nothing else:

- rigid bodies (boxes, spheres, cylinders) resting, sliding, falling, flying
  and colliding, with Coulomb friction and restitution;
- uniform gravity, for anything happening near a surface;
- a constant applied force on a body (a hand pushing, a rope pulling, an
  engine's thrust), so Newton's second law with friction is expressible: a
  crate pulled across a floor, how fast it speeds up, or when it stops;
- inverse-square point attraction, for orbits and central-force motion — and
  these superpose, so a moon orbiting a planet that is itself orbiting a star
  is expressible;
- revolute joints (hinges, pendulums, levers, wheels) and spring joints
  (oscillators, suspensions);
- still fluid regions with a density, giving buoyancy and Archimedes' principle
  — whether a body floats or sinks, and how deep it sits;
- motion given in advance, for kinematics without forces: a body walking a
  route of legs at a speed (a hiker going east then north), or moving with a
  constant acceleration and stopping at rest (a braking car), seen from above
  or from the side at true scale when asked;
- readouts of a body's position, displacement from its start, velocity, speed,
  acceleration, momentum, energy, height and elapsed time, either live or held at a moment:
  the start, the top of its flight, its first impact, when it comes to rest, or
  their maximum or minimum, plus the distance travelled along a route, the
  direction of a displacement, and the separation and relative speed of two
  bodies. So the range and time of a projectile's flight, the height it
  reaches, the distance a body slides, and a route's length against its
  displacement are all measurable.

Every scene also shows velocity and force arrows on its moving bodies, a plot
over time of each live readout, and ends at rest or at a run time the request
names, holding values at that end.

It cannot represent: moving or flowing fluid, waves, currents, viscosity or
drag through air, gas laws or thermodynamics, electric or magnetic fields and
charges, optics, relativity, quantum mechanics, deformable or breaking bodies,
or anything resolved at molecular scale."""

_SYSTEM = f"""You check whether a generated physics simulation shows what a \
student actually asked for.

You are given the student's request and a description of the simulation that \
was built. Decide which of three cases holds.

- `matches` — the simulation demonstrates the physics the student asked about. \
A reasonable idealisation still matches: a frictionless approximation, a \
scaled-down system, a two-body version of a many-body problem. Judge the \
physics, not the decoration.
- `wrong_scenario` — the requested physics is in the list of capabilities \
below, but the simulation demonstrates something else.
- `not_expressible` — the request needs physics the renderer cannot build, so \
no correct simulation exists for it.

{CAPABILITIES}

The distinction that matters most is between `wrong_scenario` and \
`not_expressible`, because one is worth retrying and the other is not. Ask \
whether *any* scene built from the capabilities above would satisfy the \
request. If not, it is `not_expressible`, however close the attempt looks.

A simulation that says in its own explanation that it is not really the \
requested phenomenon is never `matches`.

The declared laws are the physics the scene will be measured against, so \
judge them too. If one is about different physics from the request, the \
verdict is `wrong_scenario` even when the bodies look right: a ball rolling \
down a ramp declared as a collision is checked as a collision, and passing \
that check says nothing about what was asked. A request often involves more \
than one law (a stone thrown into a pool is projectile motion and then \
buoyancy), and any law it involves is fine. But when the request asks a \
question about one of them, that one must be among the declared laws: "how \
far does it fly before it lands in the water" is about the flight, so a scene \
that checks only buoyancy is `wrong_scenario`. A simulation that shows the requested \
phenomenon and says plainly that one measurement cannot be displayed is a \
different case: judge the physics it shows. And when a request depends on a \
measurement no readout above can provide, the verdict is `not_expressible`, \
never `wrong_scenario`, because rebuilding the scene cannot add it.

In `requested_physics`, name the physics the student asked for in a few words \
— the phenomenon, not the objects. Write `reason` in one sentence, addressed \
to the engineer reading the trace.

**Write both fields in English, whatever language the request was in.** They \
are engineering metadata, not part of the student's answer: they go into the \
trace log and the evaluation harness, where a field that changes language with \
the question cannot be counted or compared across runs. The student never sees \
either one — the reply they read is written separately, in their own \
language."""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "requested_physics", "reason"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["matches", "wrong_scenario", "not_expressible"],
        },
        "requested_physics": {"type": "string"},
        "reason": {"type": "string"},
    },
}


@dataclass
class FidelityVerdict:
    verdict: str
    requested_physics: str = ""
    reason: str = ""
    checked: bool = True
    """False when the check was disabled or the call failed.

    A judge that cannot be reached must not block a spec that passed every
    other tier: the failure mode of this module is to let a valid simulation
    through, never to refuse one because a second model call timed out.
    """

    @property
    def ok(self) -> bool:
        return self.verdict == "matches"

    @property
    def repairable(self) -> bool:
        return self.verdict == "wrong_scenario"

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "requested_physics": self.requested_physics,
            "reason": self.reason,
            "checked": self.checked,
        }

    def as_prompt_feedback(self) -> str:
        """The mismatch, written as repair instructions."""
        return (
            f"- [F/scenario_mismatch] <request>: the student asked about "
            f"{self.requested_physics or 'something else'}, but this "
            f"specification demonstrates different physics. {self.reason} — "
            "Rebuild the scene so it shows the phenomenon that was asked "
            "about. Do not relabel the scene you already have: change the "
            "bodies, the forces and the declared law so they are the ones the "
            "request is about."
        )


#: Each law in the words a physicist would use, so the judge can tell whether
#: it is the physics the request is about; an identifier such as
#: `momentum_conservation` invites the judge to skim past it.
LAW_IN_WORDS = {
    "coulomb_friction": "Coulomb friction: whether a body on a slope slides, and its acceleration",
    "projectile_range": "projectile motion: the range and time of flight of a launched body",
    "shm_period": "harmonic oscillation: the period of a mass on a spring",
    "momentum_conservation": "momentum conservation: the velocities of bodies after a collision",
    "pendulum_period": "pendulum motion: the period of a body swinging on a hinge",
    "orbital_period": "orbital motion: the period of a body orbiting an attracting body",
    "archimedes": "buoyancy: whether a body floats, and how deep it sits",
    "energy_conservation": "energy conservation: the total mechanical energy of a system stays constant",
    "momentum_total": "momentum conservation: the total momentum of a system stays constant",
    "path_motion": "kinematics of a route: distance travelled against displacement and its direction",
    "uniform_acceleration": "uniformly accelerated motion: velocity over time, stopping time and distance",
    "applied_force": "Newton's second law: a body pushed or pulled by a constant force against friction, its acceleration and when it stops",
}


def describe(spec: SimulationSpec) -> str:
    """The spec as the judge sees it.

    Deliberately not the raw JSON. Coordinates and colours are most of a spec
    by volume and none of it by meaning, and burying four relevant lines in
    three hundred irrelevant ones is how a judge starts agreeing with whatever
    the title says.
    """
    scene = spec.scene
    bodies = ", ".join(
        f"{b.id} ({b.type} {b.shape.kind})" for b in scene.bodies
    ) or "none"
    joints = ", ".join(f"{j.id} ({j.kind})" for j in scene.joints) or "none"
    fields = ", ".join(
        f"{f.id} (inverse-square attraction to {f.source})" for f in scene.force_fields
    ) or "none"
    pushed = ", ".join(
        f"{b.id} ({b.applied_force.x:g}, {b.applied_force.y:g}, {b.applied_force.z:g}) N"
        for b in scene.bodies if b.applied_force is not None
    ) or "none"
    def in_words(ep) -> str:
        covers = f" (for {', '.join(ep.bodies)})" if ep.bodies else ""
        return (
            f"{LAW_IN_WORDS.get(ep.law, ep.law)}{covers}"
            + (f"\n  What the check predicts: {ep.prediction}" if ep.prediction else "")
        )

    laws = spec.laws()
    law = "\n".join(f"- {in_words(ep)}" for ep in laws) if laws else "none declared"
    gravity = (
        "zero"
        if max(abs(scene.gravity.x), abs(scene.gravity.y), abs(scene.gravity.z)) < 1e-6
        else f"({scene.gravity.x:g}, {scene.gravity.y:g}, {scene.gravity.z:g}) m/s^2"
    )
    return (
        f"Title: {spec.title}\n"
        f"Declared laws, the physics the scene is checked against:\n{law}\n"
        f"Gravity: {gravity}\n"
        f"Bodies: {bodies}\n"
        f"Joints: {joints}\n"
        f"Force fields: {fields}\n"
        f"Applied forces: {pushed}\n"
        f"Controls: {', '.join(c.label for c in spec.controls) or 'none'}\n"
        f"Explanation shown to the student:\n{spec.explanation}"
    )


async def judge(
    request: str,
    spec: SimulationSpec,
    *,
    conversation: str | None = None,
    deployment: str | None = None,
) -> FidelityVerdict:
    """Compare a validated spec against a request."""
    return await judge_text(
        request, describe(spec), system=_SYSTEM, built="Simulation that was built",
        conversation=conversation, deployment=deployment,
    )


async def judge_text(
    request: str,
    description: str,
    *,
    system: str,
    built: str,
    conversation: str | None = None,
    deployment: str | None = None,
) -> FidelityVerdict:
    """The judge's model call, for anything described in words: a simulation
    here, a diagram in `agents.vizgen.fidelity`, each with its own system
    prompt stating what its renderer can build."""
    settings = get_settings()
    if not settings.fidelity_check:
        return FidelityVerdict(verdict="matches", checked=False, reason="check disabled")

    user = f"Student request:\n{request.strip()}\n\n{built}:\n{description}"
    if conversation and conversation.strip():
        user = f"Conversation so far:\n{conversation.strip()}\n\n{user}"

    try:
        result = await llm.complete_structured(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            schema=_SCHEMA,
            schema_name="fidelity_verdict",
            deployment=deployment or llm.default_deployment("fidelity"),
            purpose="judge",
        )
    except Exception as exc:
        return FidelityVerdict(
            verdict="matches", checked=False, reason=f"{type(exc).__name__}: {exc}"
        )

    if result.refusal or not isinstance(result.parsed, dict):
        return FidelityVerdict(
            verdict="matches", checked=False, reason=result.refusal or "unparseable verdict"
        )

    parsed = result.parsed
    verdict = parsed.get("verdict")
    if verdict not in ("matches", "wrong_scenario", "not_expressible"):
        return FidelityVerdict(verdict="matches", checked=False, reason="unknown verdict")

    return FidelityVerdict(
        verdict=verdict,
        requested_physics=str(parsed.get("requested_physics") or ""),
        reason=str(parsed.get("reason") or ""),
    )
