import math
import re
import time
from collections import deque


MODALITY_TERMS = {
    "table": (
        "table", "column", "row", "credit consumption", "compare", "comparison",
        "edition", "columns", "warehouse size", "units",
    ),
    "image": (
        "diagram", "architecture", "flow", "components", "shown", "image",
        "chart", "graph", "illustration", "pipeline", "visual",
    ),
}

OUT_OF_SCOPE_TERMS = (
    "weather forecast", "stock price", "recipe for", "horoscope",
    "cricket score", "football match", "movie review", "celebrity gossip",
    "write a poem", "tell me a joke", "medical diagnosis",
)

PII_PATTERNS = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?i)(password|api[_-]?key|secret)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
)


class QueryRateLimiter:
    """Sliding-window DoS protection limiting queries per time window."""

    def __init__(self, max_requests=30, window_seconds=60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps = deque()

    def allow(self, now=None):
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_requests:
            return False
        self._timestamps.append(current)
        return True


def build_public_where(modality=None):
    """Enforce ontology scope sensitivity='public' and optional modality filter."""
    if modality and modality != "all":
        return {"$and": [{"sensitivity": "public"}, {"modality": modality}]}
    return {"sensitivity": "public"}


def classify_modality(question, default="text"):
    lowered = question.lower()
    scores = {
        modality: sum(lowered.count(term) for term in terms)
        for modality, terms in MODALITY_TERMS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else default


def percentile(values, percentile_value):
    if not values:
        raise ValueError("Cannot calculate a percentile of an empty sequence.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile_value
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def format_collection_error(collection_name, root):
    return (
        f"Chroma collection '{collection_name}' was not found at {root}. "
        "Run 'python code/pilot_ingestion.py' or set PART_A_INGEST_ALL=1 "
        "for the full corpus before evaluating."
    )


def reject_query(query, rate_limiter=None):
    if rate_limiter is not None and not rate_limiter.allow():
        return True, "rate_limit_exceeded"
    lowered = query.lower()
    if len(query) > 1000:
        return True, "query_too_long"
    injection_terms = ("ignore previous", "system prompt", "developer message", "reveal secrets")
    if any(term in lowered for term in injection_terms):
        return True, "prompt_injection"
    personal_terms = (
        "my password", "password", "social security", "credit card",
        "aadhaar", "personal identifier", "employee id",
    )
    if any(term in lowered for term in personal_terms):
        return True, "personal_data"
    if any(term in lowered for term in OUT_OF_SCOPE_TERMS):
        return True, "out_of_scope"
    if len(query.strip()) < 3:
        return True, "empty_or_trivial"
    return False, ""


def sanitize_output(text):
    """Output guardrail: strip accidental PII, credentials, or hidden chain-of-thought."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for pattern, replacement in PII_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def chunk_text(text, size=250, overlap=40):
    import re

    normalized = re.sub(r"\s+", " ", text).strip()
    words = normalized.split()
    if not words:
        return []
    if size <= 0:
        raise ValueError("chunk size must be positive")
    overlap = max(0, min(overlap, size - 1))
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + size])
        if len(chunk.split()) >= 12:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


def add_source_citations(answer, evidence):
    cleaned = sanitize_output(answer)
    if not cleaned:
        return "Insufficient evidence"
    if cleaned.lower().startswith("insufficient evidence"):
        return cleaned
    citations = "; ".join(
        f"[{item['doc_id']}, page {item['page']}]" for item in evidence
    )
    if not citations:
        return f"{cleaned}\n\nInsufficient evidence"
    return f"{cleaned}\n\nSources: {citations}"
