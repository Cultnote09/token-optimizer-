"""Deterministic prompt & context compressor + optional LLM enhance pass."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

try:  # imported as a package from the project root
    from token_enhancer_mvp.tokenizer import count_tokens
except ImportError:  # run from inside token_enhancer_mvp/
    from tokenizer import count_tokens

# Filler phrases and polite boilerplate that add tokens without semantic value
BOILERPLATE_PATTERNS = [
    r"(?i)\bplease\s+note\s+that\b[:,]?\s*",
    r"(?i)\bi\s+would\s+really\s+appreciate\s+it\s+if\s+you\s+could\b\s*",
    r"(?i)\bcould\s+you\s+please\b\s*",
    r"(?i)\bcan\s+you\s+please\b\s*",
    r"(?i)\bi\s+want\s+you\s+to\b\s*",
    r"(?i)\bthank\s+you\s+(?:so\s+much\s+)?in\s+advance[.!]?\s*",
    r"(?i)\bthanks\s+in\s+advance[.!]?\s*",
    r"(?i)[,\s]*\bthanks[!.]?\s*$",
    r"(?i)[,\s]*\bthank\s+you[!.]?\s*$",
    r"(?i)\bas\s+an\s+ai\s+(?:language\s+)?model,?\s*",
    r"(?i)\bin\s+order\s+to\b",
    r"(?i)\bdue\s+to\s+the\s+fact\s+that\b",
    r"(?i)\bat\s+this\s+point\s+in\s+time\b",
    r"(?i)\bfor\s+all\s+intents\s+and\s+purposes\b",
    r"(?i)\bneedless\s+to\s+say,?\s*",
    r"(?i)\bit\s+is\s+important\s+to\s+note\s+that\b[:,]?\s*",
    r"(?i)\bkindly\s+",
    r"(?i)\band\s+also\b",
    r"(?i)\b(?:basically|actually|literally|really|super)\s+",
]

# Patterns for protected spans that must be preserved verbatim
FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
SQL_BLOCK_RE = re.compile(
    r"(?im)^(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|WITH|CREATE\s+TABLE|ALTER\s+TABLE)\b[\s\S]*?(?:;|$)"
)
JSON_BLOCK_RE = re.compile(r"(?s)(?:\{[^{}]*\}|\[[^\[\]]*\])")


@dataclass
class CompressionConfig:
    top_k_chunks: int = 8
    recent_turns: int = 4
    history_token_budget: int = 1200
    model: str = "gpt-4o-mini"


@dataclass
class CompressionResult:
    original_prompt: str
    compressed_prompt: str
    tokens_before: int
    tokens_after: int
    optimizer_tokens: int = 0
    net_token_delta: int = 0
    savings_pct: float = 0.0
    notes: list[str] = field(default_factory=list)
    used_llm: bool = False


def _protect_spans(text: str) -> tuple[str, dict[str, str]]:
    """Replace code blocks, inline code, SQL, and JSON with placeholders."""
    protected: dict[str, str] = {}
    counter = 0

    def _stash(match: re.Match[str]) -> str:
        nonlocal counter
        key = f"__PROTECTED_{counter}__"
        counter += 1
        protected[key] = match.group(0)
        return key

    text = FENCED_CODE_RE.sub(_stash, text)
    text = INLINE_CODE_RE.sub(_stash, text)
    text = SQL_BLOCK_RE.sub(_stash, text)
    text = JSON_BLOCK_RE.sub(_stash, text)
    return text, protected


def _restore_spans(text: str, protected: dict[str, str]) -> str:
    """Restore protected placeholders verbatim."""
    for key, val in protected.items():
        text = text.replace(key, val)
    return text


def _strip_boilerplate_and_repeats(text: str) -> tuple[str, list[str]]:
    """Strip filler phrasing, repeated lines, and excessive whitespace."""
    notes: list[str] = []
    protected_text, spans = _protect_spans(text)

    for pattern in BOILERPLATE_PATTERNS:
        if pattern == r"(?i)\bin\s+order\s+to\b":
            protected_text = re.sub(pattern, "to", protected_text)
        elif pattern == r"(?i)\bdue\s+to\s+the\s+fact\s+that\b":
            protected_text = re.sub(pattern, "because", protected_text)
        elif pattern == r"(?i)\band\s+also\b":
            protected_text = re.sub(pattern, "and", protected_text)
        else:
            protected_text = re.sub(pattern, "", protected_text)

    # Deduplicate consecutive or identical non-empty lines (preserving order)
    seen_lines: set[str] = set()
    deduped_lines: list[str] = []
    removed_repeats = 0
    for line in protected_text.splitlines():
        stripped = line.strip()
        if not stripped:
            if deduped_lines and deduped_lines[-1] != "":
                deduped_lines.append("")
            continue
        norm = re.sub(r"\s+", " ", stripped).lower()
        if norm in seen_lines and not stripped.startswith("__PROTECTED_"):
            removed_repeats += 1
            continue
        seen_lines.add(norm)
        deduped_lines.append(line.rstrip())

    if removed_repeats:
        notes.append(f"Removed {removed_repeats} repeated line(s)")

    cleaned = "\n".join(deduped_lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    restored = _restore_spans(cleaned, spans)
    # Removing a leading filler phrase can leave punctuation at the start.
    restored = re.sub(r"^[\s,;:]+(?=\S)", "", restored)
    return restored, notes


def deduplicate_and_cap_chunks(
    chunks: list[str], top_k: int = 8
) -> tuple[list[str], list[str]]:
    """Deduplicate overlapping RAG chunks using token Jaccard similarity and cap to top_k."""
    notes: list[str] = []
    unique_chunks: list[str] = []
    token_sets: list[set[str]] = []

    non_empty = [chunk for chunk in chunks if chunk.strip()]

    for chunk in non_empty:
        c = chunk.strip()
        words = set(re.findall(r"\w+", c.lower()))
        is_dup = False
        for existing_words in token_sets:
            if not words or not existing_words:
                continue
            jaccard = len(words & existing_words) / len(words | existing_words)
            if jaccard >= 0.75:
                is_dup = True
                break
        if not is_dup:
            unique_chunks.append(c)
            token_sets.append(words)

    dropped_dups = len(non_empty) - len(unique_chunks)
    if dropped_dups > 0:
        notes.append(f"Deduplicated {dropped_dups} overlapping RAG chunk(s)")

    if len(unique_chunks) > top_k:
        capped = len(unique_chunks) - top_k
        unique_chunks = unique_chunks[:top_k]
        notes.append(f"Capped RAG chunks to top {top_k} (dropped {capped})")

    return unique_chunks, notes


def window_history(
    history: list[dict[str, str]],
    recent_turns: int = 4,
    token_budget: int = 1200,
    model: str = "gpt-4o-mini",
) -> tuple[list[dict[str, str]], list[str]]:
    """Keep recent N turns verbatim; flag/summarize older turns if past token budget."""
    if not history:
        return [], []

    notes: list[str] = []
    total_tokens = sum(count_tokens(m.get("content", ""), model) for m in history)
    if len(history) <= recent_turns and total_tokens <= token_budget:
        return history, notes

    recent = history[-recent_turns:] if recent_turns > 0 else []
    older = history[: max(0, len(history) - len(recent))]

    if not older:
        return recent, notes

    # Summarize older turns only when the summary is actually shorter than them.
    older_topics = []
    for turn in older:
        role = turn.get("role", "user")
        content = turn.get("content", "").strip().replace("\n", " ")
        snippet = content[:80] + ("..." if len(content) > 80 else "")
        older_topics.append(f"{role}: {snippet}")
    detailed = (
        f"[Earlier history ({len(older)} turn(s) condensed): "
        + " | ".join(older_topics[:5])
        + (" ..." if len(older_topics) > 5 else "")
        + "]"
    )
    compact = f"[Earlier history: {len(older)} earlier turn(s) condensed]"
    older_tokens = sum(count_tokens(m.get("content", ""), model) for m in older)
    summary = detailed if count_tokens(detailed, model) < older_tokens else compact
    if count_tokens(summary, model) >= older_tokens:
        # Condensing would not save tokens, so keep the turns unchanged.
        return history, notes

    summary_msg = {"role": "system", "content": summary}
    notes.append(f"Windowed {len(older)} older turn(s); kept {len(recent)} recent turn(s) verbatim")
    return [summary_msg] + recent, notes


def compress_deterministic(
    prompt: str,
    rag_chunks: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
    config: CompressionConfig | None = None,
) -> CompressionResult:
    """Run zero-LLM-cost deterministic compression."""
    cfg = config or CompressionConfig()
    rag_chunks = rag_chunks or []
    history = history or []

    # Build raw combined input for accurate "before" token count
    raw_parts = [prompt]
    if rag_chunks:
        raw_parts.append("Context:\n" + "\n---\n".join(rag_chunks))
    if history:
        raw_parts.append(
            "History:\n" + "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history)
        )
    raw_combined = "\n\n".join(p for p in raw_parts if p.strip())
    tokens_before = count_tokens(raw_combined, cfg.model)

    notes: list[str] = []
    cleaned_prompt, p_notes = _strip_boilerplate_and_repeats(prompt)
    notes.extend(p_notes)

    out_parts = [cleaned_prompt]

    if rag_chunks:
        deduped_chunks, c_notes = deduplicate_and_cap_chunks(rag_chunks, cfg.top_k_chunks)
        notes.extend(c_notes)
        cleaned_chunks = []
        for ch in deduped_chunks:
            c_clean, _ = _strip_boilerplate_and_repeats(ch)
            cleaned_chunks.append(c_clean)
        if cleaned_chunks:
            out_parts.append("Context:\n" + "\n---\n".join(cleaned_chunks))

    if history:
        win_hist, h_notes = window_history(
            history, cfg.recent_turns, cfg.history_token_budget, cfg.model
        )
        notes.extend(h_notes)
        if win_hist:
            out_parts.append(
                "History:\n" + "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in win_hist)
            )

    compressed = "\n\n".join(p for p in out_parts if p.strip())
    tokens_after = count_tokens(compressed, cfg.model)
    net_delta = tokens_after - tokens_before
    savings_pct = ((tokens_before - tokens_after) / tokens_before * 100.0) if tokens_before > 0 else 0.0

    return CompressionResult(
        original_prompt=raw_combined,
        compressed_prompt=compressed,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        optimizer_tokens=0,
        net_token_delta=net_delta,
        savings_pct=round(savings_pct, 2),
        notes=notes,
        used_llm=False,
    )


def missing_protected_spans(original: str, compressed: str) -> list[str]:
    """Return code snippets from the original text that are absent from the rewrite."""
    spans: list[str] = []
    for pattern in (FENCED_CODE_RE, INLINE_CODE_RE, SQL_BLOCK_RE):
        spans.extend(match.group(0) for match in pattern.finditer(original))
    return [span for span in spans if span not in compressed]


def _fallback(det_result: CompressionResult, note: str) -> CompressionResult:
    return CompressionResult(
        original_prompt=det_result.original_prompt,
        compressed_prompt=det_result.compressed_prompt,
        tokens_before=det_result.tokens_before,
        tokens_after=det_result.tokens_after,
        optimizer_tokens=0,
        net_token_delta=det_result.net_token_delta,
        savings_pct=det_result.savings_pct,
        notes=det_result.notes + [note],
        used_llm=False,
    )


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def llm_config(default_model: str | None = None) -> dict[str, str] | None:
    """Pick the key, endpoint, and model for the optional LLM rewrite.

    OPENAI_API_KEY (or LLM_API_KEY) uses the OpenAI-compatible endpoint.
    GEMINI_API_KEY uses Google's OpenAI-compatible endpoint.
    LLM_BASE_URL and LLM_MODEL override the default endpoint and model.
    """
    base_override = os.getenv("LLM_BASE_URL")
    model_override = os.getenv("LLM_MODEL")
    openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    if openai_key:
        return {
            "provider": "OpenAI",
            "api_key": openai_key,
            "base_url": (base_override or "https://api.openai.com/v1").rstrip("/"),
            "model": model_override or default_model or "gpt-4o-mini",
        }
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        return {
            "provider": "Gemini",
            "api_key": gemini_key,
            "base_url": (
                base_override
                or "https://generativelanguage.googleapis.com/v1beta/openai"
            ).rstrip("/"),
            "model": model_override or "gemini-3.5-flash-lite",
        }
    return None


def _post_chat(base_url: str, api_key: str, body: dict[str, Any]) -> dict[str, Any]:
    """POST to /chat/completions.

    Retry once without response_format on a 400, and retry temporary 503 errors.
    """

    def _send(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    payload = body
    relaxed_tried = False
    for attempt in range(3):
        try:
            return _send(payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and "response_format" in payload and not relaxed_tried:
                payload = {key: value for key, value in payload.items() if key != "response_format"}
                relaxed_tried = True
                continue
            if exc.code == 503 and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                detail = ""
            raise OSError(f"HTTP {exc.code} {detail}".strip()) from exc
    raise OSError("retry loop ended without a result")


def enhance_with_llm(
    det_result: CompressionResult,
    model: str = "gpt-4o-mini",
    mode_instruction: str | None = None,
) -> CompressionResult:
    """Optional user-triggered LLM rewrite returning strict JSON: {"compressed": "...", "notes": "..."}."""
    cfg = llm_config()
    if cfg is None:
        return _fallback(
            det_result,
            "LLM Enhance skipped: add GEMINI_API_KEY or OPENAI_API_KEY to .env",
        )
    api_key = cfg["api_key"]
    base_url = cfg["base_url"]

    system_prompt = (
        "You are a token-aware prompt compressor. Rewrite the user's prompt to be as concise as possible "
        "while preserving ALL constraints, code blocks, SQL, JSON, IDs, numbers, and intent. "
        + (f"{mode_instruction.strip()} " if mode_instruction else "")
        + 'Return strictly valid JSON: {"compressed": "...", "notes": "..."}.'
    )
    # Send the original prompt so the LLM can rewrite it from scratch.
    # The result is still compared with the deterministic output before use.
    user_payload = det_result.original_prompt
    optimizer_input_tokens = count_tokens(system_prompt + "\n" + user_payload, model)

    body: dict[str, Any] = {
        "model": cfg["model"],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
    }

    try:
        data = _post_chat(base_url, api_key, body)
        raw_content = data["choices"][0]["message"]["content"]
        parsed = json.loads(_strip_code_fence(raw_content))
        if not isinstance(parsed, dict):
            raise ValueError("LLM reply was not a JSON object")
        compressed = parsed.get("compressed", det_result.compressed_prompt)
        if not isinstance(compressed, str) or not compressed.strip():
            raise ValueError("LLM reply had no compressed prompt")
        compressed = compressed.strip()
        llm_notes = parsed.get("notes", "")
        if not isinstance(llm_notes, str):
            llm_notes = ""
        usage = data.get("usage", {})
        optimizer_tokens = usage.get("total_tokens") or (
            optimizer_input_tokens + count_tokens(raw_content, model)
        )
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        return _fallback(det_result, f"LLM Enhance failed ({exc}); using deterministic output")

    # Never accept a rewrite that drops code, inline code, or SQL.
    missing = missing_protected_spans(det_result.original_prompt, compressed)
    if missing:
        return _fallback(
            det_result,
            f"LLM rewrite dropped {len(missing)} protected code span(s); using deterministic output",
        )

    tokens_after = count_tokens(compressed, model)
    if tokens_after >= det_result.tokens_after:
        return _fallback(
            det_result,
            "LLM rewrite was not shorter than the deterministic output; using deterministic output",
        )
    net_delta = (tokens_after + optimizer_tokens) - det_result.tokens_before
    net_saved = det_result.tokens_before - tokens_after - optimizer_tokens
    savings_pct = (
        (net_saved / det_result.tokens_before * 100.0)
        if det_result.tokens_before > 0
        else 0.0
    )
    notes = list(det_result.notes)
    if llm_notes:
        notes.append(f"LLM: {llm_notes}")

    return CompressionResult(
        original_prompt=det_result.original_prompt,
        compressed_prompt=compressed,
        tokens_before=det_result.tokens_before,
        tokens_after=tokens_after,
        optimizer_tokens=optimizer_tokens,
        net_token_delta=net_delta,
        savings_pct=round(savings_pct, 2),
        notes=notes,
        used_llm=True,
    )
