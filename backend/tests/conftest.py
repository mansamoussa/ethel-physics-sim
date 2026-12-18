from __future__ import annotations

import json
from typing import Any

import pytest

from simchat.agents import llm


@pytest.fixture(autouse=True)
def isolated_traces(tmp_path, monkeypatch):
    """Keep test runs from writing into the real trace directory."""
    from simchat.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key-not-real")
    # Off unless a test asks for it. The fidelity judge is a second model call
    # on every successful generation, so leaving it on would make every test in
    # the repair-loop suite consume an extra scripted response to answer a
    # question it is not about. `fidelity_on` turns it back on.
    monkeypatch.setenv("FIDELITY_CHECK", "false")
    # Isolated from the developer's `.env`, which holds real keys: no test may
    # reach a real deployment, and access keys set there would put every API
    # test behind a login. The model profile is pinned for the same reason.
    monkeypatch.setenv("AZURE_ASTRA_OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("MODEL_PROFILE", "ethel56")
    for name in ("AUTHOR_KEY",):
        monkeypatch.setenv(name, "")
    from simchat.agents import llm

    llm._clients.clear()
    yield
    llm._clients.clear()
    get_settings.cache_clear()


@pytest.fixture
def fidelity_on(monkeypatch):
    """Enable the fidelity judge for a test that is about it."""
    from simchat.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("FIDELITY_CHECK", "true")
    yield
    get_settings.cache_clear()


class ScriptedLLM:
    """Replays a fixed list of responses in order.

    Lets the repair loop be tested deterministically: hand it a broken spec
    followed by a good one and assert the loop converges, with no network call
    and no dependence on what a model happens to produce today.
    """

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def _next(self) -> Any:
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)

    async def complete_structured(self, messages, **kwargs) -> llm.LLMResult:
        self.calls.append(messages)
        payload = self._next()
        if isinstance(payload, Exception):
            raise payload
        if isinstance(payload, str):
            return llm.LLMResult(text=payload, parsed=None, latency_ms=1)
        return llm.LLMResult(
            text=json.dumps(payload),
            parsed=payload,
            latency_ms=1,
            prompt_tokens=100,
            completion_tokens=200,
        )

    async def complete(self, messages, **kwargs) -> llm.LLMResult:
        self.calls.append(messages)
        payload = self._next()
        if isinstance(payload, Exception):
            raise payload
        text = payload if isinstance(payload, str) else json.dumps(payload)
        return llm.LLMResult(text=text, latency_ms=1)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def client(self) -> Any:
        """A stand-in for the Azure client, for code that calls it directly.

        Ethel's intent classifier (`agents.intent.ethel_classify`) is a verbatim
        port and talks to the client itself, so it is scripted here from the
        same queue, answering with the payload as JSON text."""
        from types import SimpleNamespace

        stub = self

        async def create(**kwargs):
            stub.calls.append(kwargs.get("messages", []))
            payload = stub._next()
            if isinstance(payload, Exception):
                raise payload
            text = payload if isinstance(payload, str) else json.dumps(payload)
            message = SimpleNamespace(content=text, tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def scripted(monkeypatch):
    """Install a `ScriptedLLM` in place of the real client."""

    def install(responses: list[Any]) -> ScriptedLLM:
        stub = ScriptedLLM(responses)
        monkeypatch.setattr(llm, "complete_structured", stub.complete_structured)
        monkeypatch.setattr(llm, "complete", stub.complete)
        client = stub.client()
        monkeypatch.setattr(llm, "get_client", lambda *_args, **_kwargs: client)
        return stub

    return install
