"""
Single source of truth for text -> embedding calls.

ALL embedding calls (whether triggered by the /generate-embedding endpoint or
internally by services like ResumeScreener) MUST go through `embed_text()`.

Why?
- It is the only place that talks to `genai.embed_content(...)`.
- It transparently caches results in Redis (key = sha256 of model+task+text)
  so demos and reruns don't repeatedly burn Gemini quota.
- On cache miss it falls through to Gemini and stores the result with TTL.
- On Redis failure it falls through to Gemini silently (fail-open).

Cost benefit
------------
For a recruitment demo where the same CVs / JDs are re-tested dozens of
times during dev + presentation, this cuts ~80-95% of embedding calls.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

import google.generativeai as genai
from dotenv import load_dotenv

from app.core.cache import cache, make_hash_key

load_dotenv(override=True)

log = logging.getLogger("embedding_service")

# Defaults are aligned with what the rest of the codebase already uses.
DEFAULT_MODEL = "models/gemini-embedding-001"
DEFAULT_TASK_TYPE = "retrieval_document"
# Hard cap for tokens to avoid Gemini errors; mirrors the limit used by the
# /generate-embedding endpoint previously.
MAX_INPUT_CHARS = 5000
# 30 days by default; configurable via env.
DEFAULT_TTL_SECONDS = int(os.getenv("EMBEDDING_CACHE_TTL_SECONDS", str(30 * 24 * 3600)))

_GEMINI_CONFIGURED = False


def _ensure_gemini_configured() -> None:
    """Configure the Gemini client once per process."""
    global _GEMINI_CONFIGURED
    if _GEMINI_CONFIGURED:
        return
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Set it in the FastAPI env before calling embed_text()."
        )
    genai.configure(api_key=api_key)
    _GEMINI_CONFIGURED = True


def _truncate(text: str) -> str:
    if len(text) > MAX_INPUT_CHARS:
        return text[:MAX_INPUT_CHARS]
    return text


def embed_text(
    text: str,
    *,
    model: str = DEFAULT_MODEL,
    task_type: str = DEFAULT_TASK_TYPE,
    ttl_seconds: Optional[int] = None,
    use_cache: bool = True,
) -> List[float]:
    """
    Return the embedding vector for `text`.

    Lookup order:
        1. Redis (if enabled and reachable)
        2. Gemini API -> store back to Redis on success

    Raises ValueError for empty input or missing API key.
    """
    if not text or not text.strip():
        raise ValueError("embed_text() called with empty input")

    text = _truncate(text.strip())
    ttl = ttl_seconds if ttl_seconds is not None else DEFAULT_TTL_SECONDS

    cache_key = make_hash_key("emb", model, task_type, text) if use_cache else None

    # 1. Try cache
    if cache_key is not None:
        cached = cache.get_json(cache_key)
        if isinstance(cached, list) and cached:
            log.debug("Embedding cache HIT key=%s len=%d", cache_key, len(cached))
            return cached

    # 2. Cache miss -> Gemini
    _ensure_gemini_configured()
    try:
        result = genai.embed_content(model=model, content=text, task_type=task_type)
    except Exception as err:  # noqa: BLE001 - we re-raise as a stable error
        log.error("Gemini embed_content failed: %s", err)
        raise

    embedding = result.get("embedding") if isinstance(result, dict) else None
    if not embedding:
        raise ValueError("Gemini returned an empty embedding")

    # Cast to plain Python floats to ensure JSON-serialisable for Redis.
    embedding = [float(x) for x in embedding]

    # 3. Store back into cache (best-effort)
    if cache_key is not None:
        stored = cache.set_json(cache_key, embedding, ttl_seconds=ttl)
        log.debug(
            "Embedding cache MISS key=%s len=%d stored=%s ttl=%ds",
            cache_key,
            len(embedding),
            stored,
            ttl,
        )

    return embedding
