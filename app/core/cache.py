"""
Tiny Redis wrapper used for caching deterministic LLM outputs (embeddings, etc.).

Design goals
------------
* **Fail-open**: if Redis is unreachable, every operation returns a cache miss
  silently so the request still succeeds (just slower). The service must NEVER
  crash because the cache layer is down.
* **Lazy connect**: we don't try to talk to Redis until the first cache call,
  so the FastAPI process boots even when Redis hasn't started yet.
* **Pluggable**: a single `cache` singleton is imported by other modules; the
  underlying client can be swapped (e.g. fakeredis in tests) without changes
  upstream.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Optional

try:
    import redis  # type: ignore
    from redis.exceptions import RedisError  # type: ignore
except ImportError:  # pragma: no cover - redis is a hard dep, but keep safe
    redis = None  # type: ignore
    RedisError = Exception  # type: ignore

log = logging.getLogger("cache")


class RedisCache:
    """Thin sync Redis wrapper. Methods never raise on connectivity issues."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        db: Optional[int] = None,
        password: Optional[str] = None,
    ) -> None:
        self._host = host or os.getenv("REDIS_HOST", "localhost")
        self._port = int(port or os.getenv("REDIS_PORT", "6379"))
        self._db = int(db or os.getenv("REDIS_DB", "0"))
        self._password = password if password is not None else os.getenv("REDIS_PASSWORD") or None
        self._client = None  # lazy
        self._unavailable_logged = False

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    @property
    def client(self):
        """Return a Redis client, or None if redis lib missing."""
        if redis is None:
            return None
        if self._client is None:
            self._client = redis.Redis(
                host=self._host,
                port=self._port,
                db=self._db,
                password=self._password,
                socket_connect_timeout=2,
                socket_timeout=2,
                decode_responses=True,
                health_check_interval=30,
            )
        return self._client

    def _on_error(self, op: str, err: Exception) -> None:
        # Log loudly the first time, then quietly to avoid log spam.
        msg = f"Redis {op} failed at {self._host}:{self._port} -> {err}"
        if not self._unavailable_logged:
            log.warning(msg + " (further errors will be debug-logged)")
            self._unavailable_logged = True
        else:
            log.debug(msg)

    # ------------------------------------------------------------------
    # Generic KV operations (always fail-open)
    # ------------------------------------------------------------------
    def get_json(self, key: str) -> Optional[Any]:
        c = self.client
        if c is None:
            return None
        try:
            raw = c.get(key)
        except RedisError as err:
            self._on_error("GET", err)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            log.warning("Cache hit but value is not valid JSON for key=%s", key)
            return None

    def set_json(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> bool:
        c = self.client
        if c is None:
            return False
        try:
            payload = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as err:
            log.warning("Cache SET skipped, value not JSON-serialisable: %s", err)
            return False
        try:
            if ttl_seconds and ttl_seconds > 0:
                return bool(c.set(key, payload, ex=ttl_seconds))
            return bool(c.set(key, payload))
        except RedisError as err:
            self._on_error("SET", err)
            return False

    def delete(self, key: str) -> bool:
        c = self.client
        if c is None:
            return False
        try:
            return bool(c.delete(key))
        except RedisError as err:
            self._on_error("DEL", err)
            return False

    def ping(self) -> bool:
        """Return True if Redis is reachable, False otherwise. Used by /health."""
        c = self.client
        if c is None:
            return False
        try:
            return bool(c.ping())
        except RedisError as err:
            self._on_error("PING", err)
            return False


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def make_hash_key(prefix: str, *parts: str) -> str:
    """
    Build a deterministic cache key from arbitrary string parts.
    Example: make_hash_key("emb", "gemini-embedding-001", "retrieval_document", text)
              -> "emb:9b0f...e8d2"
    """
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x1f")  # unit separator – avoids accidental collisions
    return f"{prefix}:{h.hexdigest()}"


# Process-wide singleton; created on import so other modules can `from app.core.cache import cache`.
cache = RedisCache()
