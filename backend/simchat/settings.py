"""Runtime configuration.

Credentials come from the environment (see `.env.example` at the repo root).
Nothing in this file may carry a real key — `ethel-test/test_ethel.py` hard-coded
one and that is exactly the mistake this module exists to avoid.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

#: Repository root — `backend/simchat/settings.py` is three levels down.
#: Anchored to this file rather than to `os.getcwd()`, because the backend and
#: the eval harness are launched from different directories.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Azure OpenAI ────────────────────────────────────────────────
    # Deployment names match Ethel's so that RQ2 numbers describe the
    # production system rather than a lookalike.
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = "https://cog-openai-ethel.openai.azure.com/"
    azure_openai_api_version: str = "2024-12-01-preview"

    reasoning_deployment: str = "Ethel_54"
    """Model used for chat answers and simulation generation."""

    intent_deployment: str = "Ethel_54"
    """Model used for intent classification. Ethel uses a smaller/faster model
    here; kept separate so RQ3 can be re-run against one without touching the
    generation path."""

    # ── Second model: gpt-6-astra ───────────────────────────────────
    # A separate Azure resource, added for the model comparison (RQ2, RQ3)
    # and the expert evaluation. Its key never appears here: it comes from
    # `AZURE_ASTRA_OPENAI_API_KEY` in the environment.
    azure_astra_openai_api_key: str = ""
    azure_astra_openai_endpoint: str = "https://aoai-ethel-mouhamadou.openai.azure.com/"
    azure_astra_openai_api_version: str = "2024-12-01-preview"
    astra_deployment: str = "gpt-6-astra"

    model_profile: Literal["ethel56", "astra"] = "astra"
    """Which model answers when nothing chooses one per request or per run.

    `astra` (gpt-6-astra) is the default: the application and the expert
    evaluation use it. `ethel56` is Ethel's deployment, which produced the
    original results and is chosen explicitly to reproduce them. See
    `agents.llm` for how the profile is switched."""

    # ── Generation strategy ─────────────────────────────────────────
    simgen_strategy: Literal["json", "js"] = "json"
    """`json` is the learner-facing default. `js` is the RQ2 comparison
    baseline and is never used for students."""

    max_repair_attempts: int = 2
    """Re-prompts allowed after a failed validation before falling back to a
    plain text answer."""

    structured_timeout_s: float = 180.0
    """How long one structured generation call may take before it is retried
    once. The slowest such call in the main run took 57 s; a call that has not
    answered after three times that is stuck, not thinking, and a fresh request
    answers in about 40 s. One stuck call once kept a user waiting 11 minutes,
    the client's default 10-minute timeout plus its retry."""
    javascript_timeout_s: float = 360.0
    """The same for a JavaScript document, which takes longer to write: up to
    304 s in the main run on gpt-6-astra."""

    fidelity_check: bool = True
    """Run `agents.simgen.fidelity` on the spec that passed validation.

    The validators are closed-loop — they judge a spec against the law it
    declares about itself — so nothing else in the pipeline compares the
    finished scene with the request that asked for it. Turn it off to measure
    the pipeline without it, or to save a model call per generation; a
    disabled check passes everything rather than failing closed."""

    fidelity_deployment: str = ""
    """Model for the fidelity judge. Empty falls back to `reasoning_deployment`.

    Separate because the judgement is a short classification, not a generation:
    it can run on a smaller deployment than the one writing specs, and keeping
    it nameable means the cost of the check can be reported on its own."""


    # ── Observability ───────────────────────────────────────────────
    trace_dir: str = "traces"
    """Every generation attempt is appended here as JSONL. This is the RQ2
    dataset; it accumulates from ordinary use at no extra cost.

    Read it through `trace_path`, never directly — a relative value here is
    anchored to the repository, not to the working directory."""

    enable_traces: bool = True

    @property
    def trace_path(self) -> Path:
        """Where traces are actually written.

        A relative `trace_dir` is resolved against the repository root rather
        than the process's working directory. Otherwise the RQ2 dataset forks
        in two without anyone noticing: uvicorn is started from `backend/` and
        writes `backend/traces/`, while `python -m eval.run_generation` is
        started from the repository root and writes `traces/`. Both look right
        from where they run, and the analysis silently sees half the data.

        An absolute `TRACE_DIR` is honoured as given.
        """
        configured = Path(self.trace_dir).expanduser()
        if configured.is_absolute():
            return configured
        return REPO_ROOT / configured

    # ── Access control ──────────────────────────────────────────────
    # Two shared keys rather than accounts: the audience is a handful of
    # people, and a login system would be more machinery than the thing it
    # protects. What the split buys is not really security — it is attribution.
    # Every trace records which key produced it, so `reviewer` sessions separate
    # from `author` dev traffic in the RQ2 dataset without anyone tagging
    # anything by hand.
    author_key: str = ""
    """The author's master key. Grants the trace endpoint and the admin page,
    where keys for everyone else are issued (`simchat.keys`)."""

    @property
    def auth_required(self) -> bool:
        """True once the author key is set (issued keys count too; see
        `simchat.auth.auth_required`).

        Unset means unauthenticated, which is what keeps `npm run dev` and the
        Playwright eval harness working exactly as before — neither knows about
        keys, and neither should have to. Set the keys in the deployed
        environment only.
        """
        return bool(self.author_key)

    # ── Server ──────────────────────────────────────────────────────
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    static_dir: str = ""
    """Built frontend to serve from the API process (`frontend/dist`).

    Empty in development, where Vite serves the frontend and proxies `/api`.
    Set in the container image, where one origin serves both — which is why
    `client.ts` can keep its relative `/api` base and no CORS entry is needed.
    """

    @property
    def static_path(self) -> Path | None:
        """The static directory if it is configured and really exists.

        Resolved like `trace_path`: a relative value is anchored to the
        repository, not to the working directory the server happens to start
        from.
        """
        if not self.static_dir:
            return None
        configured = Path(self.static_dir).expanduser()
        path = configured if configured.is_absolute() else REPO_ROOT / configured
        return path if path.is_dir() else None

    @property
    def configured(self) -> bool:
        return bool(self.azure_openai_api_key and self.azure_openai_endpoint)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
