"""Token counting utilities with tiktoken fallback."""

from __future__ import annotations

import re
from functools import lru_cache

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


@lru_cache(maxsize=8)
def _get_encoding(model: str = "gpt-4o-mini"):
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens using tiktoken if available, otherwise a word/punctuation heuristic."""
    if not text:
        return 0
    enc = _get_encoding(model)
    if enc is not None:
        return len(enc.encode(text))
    # Heuristic fallback: ~0.75 words per token, counting punctuation separately
    parts = re.findall(r"\w+|[^\w\s]", text)
    return max(1, int(len(parts) * 1.15))
