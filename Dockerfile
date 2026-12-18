# One image, one origin: the built frontend is served by the API process.
#
# Two containers would mean CORS configuration, an API-base environment
# variable in the frontend, and a second thing to deploy — all to separate two
# halves of an application that are only ever used together. `client.ts` uses a
# relative `/api` base, so same-origin in production is also the smaller change.

# ── frontend build ───────────────────────────────────────────────────
FROM node:20-slim AS frontend

WORKDIR /build
# Manifests first, so a source-only change does not invalidate the npm layer.
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# Declared here rather than at the top of the stage on purpose: an ARG
# invalidates every layer after it, and above this line sits `npm ci`. A new
# version string should rebuild the bundle, not re-download three and rapier.
# The default keeps a plain `docker build` working and honest — it says `dev`
# rather than claiming a build number nothing assigned.
ARG VITE_APP_VERSION=dev
RUN VITE_APP_VERSION=$VITE_APP_VERSION npm run build

# ── runtime ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/ /app/backend/

# Editable, deliberately. A regular install would copy `simchat/**/*.py` into
# site-packages and leave `agents/simgen/prompts/*.md` and its `examples/*.json`
# behind — `pyproject.toml` declares no package-data — so the first generation
# request would die on a missing prompt file. Editable also keeps `REPO_ROOT`
# (three levels up from `settings.py`) pointing at `/app`, matching the repo
# layout the code assumes.
RUN pip install --no-cache-dir -e ./backend

COPY --from=frontend /build/dist /app/static

# All absolute: `static_path` and `trace_path` resolve a relative
# value against REPO_ROOT, and being explicit here means none of them depends on
# where the process happens to be started from. /mnt/traces is the mounted Azure
# Files share — without it the RQ2 dataset lives on the container filesystem and
# is discarded on every restart and every redeploy.
ENV STATIC_DIR=/app/static \
    TRACE_DIR=/mnt/traces

EXPOSE 8000

# No --reload, and one worker. One worker is not a throughput concession: trace
# writes are serialised by an in-process lock (`trace.py`), which does not span
# processes, and several workers appending to one JSONL file is how that file
# ends up with interleaved lines. Scale by replica only if the traces move to a
# per-replica file first.
CMD ["uvicorn", "simchat.__main__:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
