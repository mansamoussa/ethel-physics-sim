"""Application entry point.

    uvicorn simchat.__main__:app --reload --port 8000

In development this serves only the API; Vite serves the frontend on :5173 and
proxies `/api` here. In the container image it serves both, from one origin —
see `mount_frontend` below for why that is worth doing.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from simchat.routes.admin import router as admin_router
from simchat.routes.chat import public_router, router as chat_router
from simchat.routes.review import router as review_router
from simchat.routes.evaluation import router as evaluation_router
from simchat.routes.conversations import router as conversations_router
from simchat.settings import get_settings

# Rapier ships a `.wasm` binary, and a wasm file served as `application/octet-
# stream` is rejected by `WebAssembly.instantiateStreaming` — the simulation
# then fails to start with an error that says nothing about MIME types. Python's
# `mimetypes` table does not know the extension on every platform, so register
# it rather than depend on the host.
mimetypes.add_type("application/wasm", ".wasm")

app = FastAPI(
    title="simchat",
    version="0.1.0",
    description="AI-generated interactive physics simulations in a chat interface",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# three + rapier + drei is a multi-megabyte bundle, and `StaticFiles` does not
# compress. Without this the first load on a cold connection is slow enough to
# read as a broken page.
app.add_middleware(GZipMiddleware, minimum_size=1000)

app.include_router(chat_router, prefix="/api")
app.include_router(public_router, prefix="/api")
app.include_router(admin_router, prefix="/api")
app.include_router(review_router, prefix="/api")
app.include_router(evaluation_router, prefix="/api")
app.include_router(conversations_router, prefix="/api")


def mount_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built frontend from this process, with an SPA fallback.

    One origin for the app and the API is the point. `client.ts` uses a relative
    `/api` base and relies on the Vite proxy to stay same-origin in
    development; serving `dist/` from here preserves that in production, so no
    API-base environment variable and no CORS entry are needed.

    The fallback is not optional. `/gallery` and `/embed` are client-side routes
    with no file behind them, so a browser opening one directly — or reloading
    it — asks the server for a path that does not exist. `/embed` is the route
    the eval harness drives, so a 404 there breaks measurement, not just
    navigation.
    """
    index = dist / "index.html"

    # Guarded: `StaticFiles` raises at import time if the directory is missing,
    # which would turn a malformed build into a container that cannot start at
    # all rather than one serving a broken page. The catch-all below still
    # serves any file that is there.
    assets = dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> FileResponse:
        # Registered after the API routers, so a real API route matches first.
        # An *unknown* `/api/...` path would otherwise fall through to here and
        # be answered with the index page — a 200 full of HTML where the client
        # expects JSON is a far more confusing failure than a 404.
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="No such API route.")

        candidate = (dist / full_path).resolve()
        # `full_path` is attacker-controlled; `../` in it would otherwise walk
        # out of `dist` and serve any file the process can read.
        if full_path and candidate.is_file() and candidate.is_relative_to(dist.resolve()):
            return FileResponse(candidate)
        return FileResponse(index)


_static = get_settings().static_path
if _static is not None:
    mount_frontend(app, _static)


def main() -> None:
    import uvicorn

    uvicorn.run("simchat.__main__:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
