"""Shared-key access control for the deployed instance.

Two roles. `author` is the master key (`AUTHOR_KEY`), which also opens the trace
endpoint and the admin page. Everyone else holds a personal key issued from the
admin page (`simchat.keys`), with a name and a request limit. Both roles can
generate either way. A wrong, revoked or deleted key is refused with 401, and
the frontend then drops it and shows the login page.

Three things this module is deliberate about:

**The gate is on the API, not on the UI.** A login screen that only hides the
chat page leaves `POST /api/chat` open to anyone with `curl`, and that is the
endpoint that spends Azure OpenAI quota. The check is a router dependency, so
a new route is protected by default rather than by remembering.

**No keys configured means no gate.** Development and the Playwright eval
harness run exactly as they did before this module existed — neither knows
about keys, and requiring them to would be a tax on every local run for a
problem that only exists on a public URL.

**The role is data, not just a permission.** It rides along into the generation
trace, so `reviewer` sessions are separable from `author` dev traffic in the RQ2
dataset for free.
"""

from __future__ import annotations

import hmac
from typing import Literal, Optional

from fastapi import Depends, Header, HTTPException, Query

from simchat import keys
from simchat.settings import get_settings

Role = Literal["author", "reviewer"]

HEADER_NAME = "X-Access-Key"


def auth_required() -> bool:
    """True once any key exists: the author's or an issued one.

    None means unauthenticated, which is what keeps `npm run dev` and the
    Playwright eval harness working exactly as before."""
    return get_settings().auth_required or keys.any_active()


def resolve_role(key: str | None) -> Role | None:
    """Map a presented key to its role, or `None` if it is unknown or revoked.

    Compared with `hmac.compare_digest` rather than `==`: the difference is
    immaterial at this scale, but a string comparison that short-circuits on
    the first wrong byte is the kind of detail a thesis reviewer notices.
    """
    if not key:
        return None
    settings = get_settings()
    if settings.author_key and hmac.compare_digest(key, settings.author_key):
        return "author"
    entry = keys.find(key)
    if entry is not None and not entry.revoked:
        return "reviewer"
    return None


def resolve_rater(key: str | None) -> str | None:
    """The person behind a key, for attribution: `author`, or the name of an
    issued key. `None` for an unknown or revoked key."""
    if not key:
        return None
    settings = get_settings()
    if settings.author_key and hmac.compare_digest(key, settings.author_key):
        return "author"
    entry = keys.find(key)
    return entry.name if entry is not None and not entry.revoked else None


def current_role(
    x_access_key: Optional[str] = Header(default=None, alias=HEADER_NAME),
    key: Optional[str] = Query(
        default=None,
        description=(
            "Access key, for clients that cannot set headers — notably the "
            "Playwright harness loading /embed against a deployed URL. Prefer "
            "the header: a key in a query string ends up in server logs."
        ),
    ),
) -> Role | None:
    """The caller's role, or `None` when they have not presented a valid key.

    Never raises. Used by the endpoints that must answer to an anonymous caller
    (`/health`, `/session`); everything else goes through `require_access`.
    """
    if not auth_required():
        # Unauthenticated deployment (i.e. local development). Full access,
        # so the strategy toggle works on a laptop without ceremony.
        return "author"
    return resolve_role(x_access_key or key)


def current_rater(
    x_access_key: Optional[str] = Header(default=None, alias=HEADER_NAME),
    key: Optional[str] = Query(default=None),
) -> str | None:
    """Who is asking, for attribution: `author` or the issued key's name, or
    `None` without a valid key. Local development without keys is the author."""
    if not auth_required():
        return "author"
    return resolve_rater(x_access_key or key)


def current_key(
    x_access_key: Optional[str] = Header(default=None, alias=HEADER_NAME),
    key: Optional[str] = Query(default=None),
) -> "keys.AccessKey | None":
    """The issued key behind the request, if any; `None` for the author and for
    local development. Used to count requests against the key's limit."""
    presented = x_access_key or key
    if not presented or not auth_required():
        return None
    settings = get_settings()
    if settings.author_key and hmac.compare_digest(presented, settings.author_key):
        return None
    entry = keys.find(presented)
    return entry if entry is not None and not entry.revoked else None


def require_access(role: Role | None = Depends(current_role)) -> Role:
    """Router-level dependency: any valid key."""
    if role is None:
        raise HTTPException(
            status_code=401,
            detail="An access key is required. Ask the author for one.",
            headers={"WWW-Authenticate": HEADER_NAME},
        )
    return role


def require_author(role: Role = Depends(require_access)) -> Role:
    """Endpoint dependency: the author's key specifically."""
    if role != "author":
        raise HTTPException(
            status_code=403,
            detail="This requires the author key.",
        )
    return role
