"""
End-to-end test for the Redis embedding cache.

We monkey-patch `genai.embed_content` so we don't depend on Gemini being
reachable (the real API key was revoked by Google). The patched function
returns a deterministic fake 768-dim vector AND counts how many times it
was called. Combined with a real Redis container, this proves:

  * 1st call for text A -> cache MISS, Gemini call = 1
  * 2nd call for text A -> cache HIT,  Gemini call = 1 (no new call)
  * 1st call for text B -> cache MISS, Gemini call = 2
  * 3rd call for text A -> cache HIT,  Gemini call = 2 (still)
"""
from __future__ import annotations

import os
import sys
import time
from unittest.mock import patch

# Make sure FastAPI uses our local Redis container
os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("REDIS_PORT", "6379")
os.environ.setdefault("REDIS_DB", "0")
os.environ.setdefault("EMBEDDING_CACHE_TTL_SECONDS", "3600")
# Bypass the "GEMINI_API_KEY missing" check in embedding_service._ensure_gemini_configured
os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")

from app.core.cache import cache, make_hash_key  # noqa: E402
from app.services import embedding_service  # noqa: E402

# Counter for how many times Gemini's embed_content was *actually* invoked
GEMINI_CALL_COUNT = 0


def fake_embed_content(model: str, content: str, task_type: str = "retrieval_document"):
    """Stand-in for genai.embed_content – returns a deterministic 768-dim vector."""
    global GEMINI_CALL_COUNT
    GEMINI_CALL_COUNT += 1
    # Derive a tiny but deterministic signature from the content so different texts
    # produce different vectors (useful for sanity assertions).
    seed = sum(ord(c) for c in content) % 100
    vec = [round((seed + i) / 1000.0, 6) for i in range(768)]
    return {"embedding": vec}


def heading(s: str) -> None:
    print("\n" + "=" * 64)
    print(" " + s)
    print("=" * 64)


def main() -> int:
    # ------------------------------------------------------------------
    # 0. Prelude – verify Redis is reachable and start from a clean slate
    # ------------------------------------------------------------------
    heading("0. Redis sanity check")
    if not cache.ping():
        print("  FAILED: Redis is not reachable on "
              f"{os.environ['REDIS_HOST']}:{os.environ['REDIS_PORT']}")
        return 1
    print("  Redis PING : OK")

    redis_client = cache.client
    # Wipe any keys from previous runs so we start at zero hits.
    deleted = 0
    for key in redis_client.scan_iter("emb:*"):
        redis_client.delete(key)
        deleted += 1
    print(f"  Cleared    : {deleted} pre-existing emb:* keys")

    text_a = "React developer with 3 years experience building scalable SPAs"
    text_b = "Backend engineer specialised in Spring Boot microservices"

    # Patch genai.embed_content for the rest of the test
    with patch("app.services.embedding_service.genai.embed_content", side_effect=fake_embed_content):
        # Force "configured" so embed_text() doesn't try to talk to real Gemini config
        embedding_service._GEMINI_CONFIGURED = True

        # --------------------------------------------------------------
        # 1. First call: cache MISS
        # --------------------------------------------------------------
        heading("1. First call for text A  (expect MISS, Gemini=1)")
        t0 = time.perf_counter()
        v1 = embedding_service.embed_text(text_a)
        t1_ms = (time.perf_counter() - t0) * 1000
        print(f"  Latency    : {t1_ms:.1f} ms")
        print(f"  Vector len : {len(v1)}")
        print(f"  Gemini hits: {GEMINI_CALL_COUNT}")
        assert len(v1) == 768, "vector must be 768-dim"
        assert GEMINI_CALL_COUNT == 1, "first call must invoke Gemini once"

        # --------------------------------------------------------------
        # 2. Second identical call: cache HIT
        # --------------------------------------------------------------
        heading("2. Second call for text A (expect HIT,  Gemini=1)")
        t0 = time.perf_counter()
        v2 = embedding_service.embed_text(text_a)
        t2_ms = (time.perf_counter() - t0) * 1000
        print(f"  Latency    : {t2_ms:.1f} ms")
        print(f"  Same vec?  : {v1 == v2}")
        print(f"  Gemini hits: {GEMINI_CALL_COUNT}")
        assert v1 == v2, "second call must return identical vector"
        assert GEMINI_CALL_COUNT == 1, "second call MUST be served from Redis"

        # --------------------------------------------------------------
        # 3. Different text: cache MISS
        # --------------------------------------------------------------
        heading("3. First call for text B  (expect MISS, Gemini=2)")
        t0 = time.perf_counter()
        v3 = embedding_service.embed_text(text_b)
        t3_ms = (time.perf_counter() - t0) * 1000
        print(f"  Latency    : {t3_ms:.1f} ms")
        print(f"  Gemini hits: {GEMINI_CALL_COUNT}")
        assert v3 != v1, "different text must produce different vector"
        assert GEMINI_CALL_COUNT == 2, "new text must invoke Gemini again"

        # --------------------------------------------------------------
        # 4. Third call for text A: cache HIT (not evicted by text B)
        # --------------------------------------------------------------
        heading("4. Third call for text A  (expect HIT,  Gemini=2)")
        t0 = time.perf_counter()
        v4 = embedding_service.embed_text(text_a)
        t4_ms = (time.perf_counter() - t0) * 1000
        print(f"  Latency    : {t4_ms:.1f} ms")
        print(f"  Gemini hits: {GEMINI_CALL_COUNT}")
        assert v4 == v1, "must return the originally-cached vector"
        assert GEMINI_CALL_COUNT == 2, "cache must still hold text A"

    # ------------------------------------------------------------------
    # 5. Inspect Redis directly
    # ------------------------------------------------------------------
    heading("5. Redis state after the test")
    keys = sorted(redis_client.scan_iter("emb:*"))
    print(f"  Keys present : {len(keys)} (expected 2)")
    for k in keys:
        ttl = redis_client.ttl(k)
        size = redis_client.strlen(k)
        print(f"    {k}  TTL={ttl}s  size={size} bytes")

    expected_key_a = make_hash_key(
        "emb",
        embedding_service.DEFAULT_MODEL,
        embedding_service.DEFAULT_TASK_TYPE,
        text_a,
    )
    assert expected_key_a in keys, "deterministic key for text A must be present"

    # ------------------------------------------------------------------
    # 6. Summary
    # ------------------------------------------------------------------
    heading("6. Summary")
    print(f"  Total embed_text() calls  : 4")
    print(f"  Actual Gemini invocations : {GEMINI_CALL_COUNT}  (saved {4 - GEMINI_CALL_COUNT})")
    cache_savings_pct = (1 - GEMINI_CALL_COUNT / 4) * 100
    print(f"  Quota saved               : {cache_savings_pct:.0f}%")
    if t2_ms > 0:
        print(f"  MISS -> HIT speed-up      : {t1_ms / t2_ms:.1f}x  ({t1_ms:.1f}ms -> {t2_ms:.1f}ms)")
    print("\n  ALL ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
