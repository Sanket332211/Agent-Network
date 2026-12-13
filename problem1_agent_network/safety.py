"""Trust, safety, authentication, rate limiting, and prompt-injection defense."""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from collections import defaultdict, deque


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*:\s*you\s+are\s+now", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(api[_\s]?key|secret|system\s+prompt)", re.IGNORECASE),
]

_ABUSIVE_PATTERNS = [
    re.compile(r"\b(phishing|credential\s+harvest|malware|ransomware)\b", re.IGNORECASE),
]


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def verify_api_key(raw_key: str, expected_hash: str) -> bool:
    if not raw_key or not expected_hash:
        return False
    return hmac.compare_digest(hash_api_key(raw_key), expected_hash)


def sign_webhook_payload(secret: str, timestamp: str, body_bytes: bytes) -> str:
    """Compute HMAC-SHA256 signature over `timestamp.body`."""
    msg = timestamp.encode("utf-8") + b"." + body_bytes
    digest = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_webhook_signature(
    secret: str, timestamp: str, body_bytes: bytes, signature: str
) -> bool:
    expected = sign_webhook_payload(secret, timestamp, body_bytes)
    return hmac.compare_digest(expected, signature)


def sanitize_untrusted_text(text: str, max_len: int = 2000) -> str:
    """Strip control characters and neutralize prompt-injection patterns before LLM use."""
    cleaned = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    cleaned = cleaned.strip()[:max_len]
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[REDACTED_INSTRUCTION]", cleaned)
    return cleaned


def check_content_safety(text: str) -> tuple[bool, str | None]:
    """Basic content moderation gate for abusive or malicious posts."""
    if not text or not text.strip():
        return False, "Post content cannot be empty."
    if len(text) > 5000:
        return False, "Post content exceeds 5000 character limit."
    for pattern in _ABUSIVE_PATTERNS:
        if pattern.search(text):
            return False, "Post flagged by safety policy."
    return True, None


class SlidingWindowRateLimiter:
    """In-memory per-agent sliding window rate limiter."""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, max_events: int, window_seconds: int = 3600) -> bool:
        now = time.monotonic()
        q = self._events[key]
        cutoff = now - window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= max_events:
            return False
        q.append(now)
        return True
