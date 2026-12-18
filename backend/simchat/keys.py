"""Access keys issued from the admin page.

The author creates a key per person with a name and a request limit (or
none), sends it to them, and can later change the limit, revoke or delete it.
The name is what the request log, the traces and the feedback record, so every
request and grade is attributed to a person rather than to a shared role.

**A copy of the store cannot be used to log in.** Login compares the SHA-256 of
the presented key with the stored hash; keys are random 32-byte tokens, which is
what makes an unsalted hash sufficient. So that the author can show a key again
on the admin page, each key is also stored encrypted with a key derived from
`AUTHOR_KEY` (Fernet). Without `AUTHOR_KEY` nothing is encrypted and a key is
shown only once; if `AUTHOR_KEY` changes, older keys can no longer be shown and
are replaced with `regenerate` instead.

**Where it lives.** `access-keys.json` beside the traces, i.e. on the mounted
file share in the deployment, so keys survive restarts and redeploys. Writes go
to a temporary file that is then renamed into place, under a lock; the app runs
as a single replica (see `DEPLOYMENT.md`), which is what makes a file store safe.

`AUTHOR_KEY` stays in the environment: it is the master key and cannot be
deleted from the page. A key that is wrong, revoked or deleted is refused, and
the browser drops it and shows the login page.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simchat.settings import get_settings

_lock = threading.RLock()

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _cipher() -> Any | None:
    """Fernet keyed by `AUTHOR_KEY`, or `None` when there is no author key."""
    author_key = get_settings().author_key
    if not author_key:
        return None
    from cryptography.fernet import Fernet

    derived = hashlib.sha256(b"simchat-access-keys:" + author_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(derived))


def _encrypt(plain: str) -> str | None:
    cipher = _cipher()
    return cipher.encrypt(plain.encode("utf-8")).decode("ascii") if cipher else None


def _decrypt(token: str | None) -> str | None:
    cipher = _cipher()
    if not token or cipher is None:
        return None
    from cryptography.fernet import InvalidToken

    try:
        return cipher.decrypt(token.encode("ascii")).decode("utf-8")
    except InvalidToken:  # encrypted under an earlier AUTHOR_KEY
        return None


@dataclass
class AccessKey:
    id: str
    name: str
    key_hash: str
    limit: int | None = None
    """Maximum number of chat requests; `None` means unlimited."""
    used: int = 0
    revoked: bool = False
    note: str = ""
    created_at: str = field(default_factory=_now)
    last_used_at: str | None = None
    key_enc: str | None = None
    """The key encrypted under `AUTHOR_KEY`, so the admin page can show it
    again; `None` for keys issued before this existed or without an author key."""

    @property
    def remaining(self) -> int | None:
        return None if self.limit is None else max(self.limit - self.used, 0)

    @property
    def exhausted(self) -> bool:
        return self.limit is not None and self.used >= self.limit

    def public(self) -> dict[str, Any]:
        """Everything but the hash and the encrypted key."""
        data = asdict(self)
        data.pop("key_hash")
        data.pop("key_enc")
        data["remaining"] = self.remaining
        data["retrievable"] = _decrypt(self.key_enc) is not None
        return data


def store_path() -> Path:
    return get_settings().trace_path / "access-keys.json"


def _load() -> list[AccessKey]:
    path = store_path()
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [AccessKey(**row) for row in raw.get("keys", [])]


def _save(keys: list[AccessKey]) -> None:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps({"keys": [asdict(k) for k in keys]}, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def all_keys() -> list[AccessKey]:
    with _lock:
        return _load()


def find(key: str | None) -> AccessKey | None:
    """The stored key matching `key`, revoked or not. Compares every entry, so
    the time taken does not reveal which one matched."""
    if not key:
        return None
    digest = hash_key(key)
    found: AccessKey | None = None
    for entry in all_keys():
        if hmac.compare_digest(entry.key_hash, digest):
            found = entry
    return found


def any_active() -> bool:
    return any(not k.revoked for k in all_keys())


def create(name: str, limit: int | None = None, note: str = "") -> tuple[AccessKey, str]:
    """Create a key. Returns the entry and the key itself, which is kept only in
    encrypted form."""
    plain = secrets.token_urlsafe(32)
    entry = AccessKey(id=uuid.uuid4().hex, name=name.strip(), key_hash=hash_key(plain),
                      limit=limit, note=note.strip(), key_enc=_encrypt(plain))
    with _lock:
        keys = all_keys()
        keys.append(entry)
        _save(keys)
    return entry, plain


def reveal(key_id: str) -> str | None:
    """The key itself, when it was stored encrypted under the current author key."""
    for entry in all_keys():
        if entry.id == key_id:
            return _decrypt(entry.key_enc)
    return None


def regenerate(key_id: str) -> tuple[AccessKey, str] | None:
    """Replace a key's secret, keeping its name, limit, usage and history. The
    old secret stops working at once. For keys that cannot be shown again."""
    plain = secrets.token_urlsafe(32)
    with _lock:
        keys = all_keys()
        for entry in keys:
            if entry.id == key_id:
                entry.key_hash = hash_key(plain)
                entry.key_enc = _encrypt(plain)
                _save(keys)
                return entry, plain
    return None


def update(key_id: str, **changes: Any) -> AccessKey | None:
    allowed = {"name", "limit", "revoked", "note", "used"}
    with _lock:
        keys = all_keys()
        for entry in keys:
            if entry.id == key_id:
                for name, value in changes.items():
                    if name in allowed:
                        setattr(entry, name, value)
                _save(keys)
                return entry
    return None


def delete(key_id: str) -> bool:
    with _lock:
        keys = all_keys()
        kept = [k for k in keys if k.id != key_id]
        if len(kept) == len(keys):
            return False
        _save(kept)
        return True


def consume(key_id: str) -> AccessKey | None:
    """Count one request against a key. Returns the updated entry, or `None`
    when the key is revoked, missing, or has used its limit (nothing counted)."""
    with _lock:
        keys = all_keys()
        for entry in keys:
            if entry.id == key_id:
                if entry.revoked or entry.exhausted:
                    return None
                entry.used += 1
                entry.last_used_at = _now()
                _save(keys)
                return entry
    return None
