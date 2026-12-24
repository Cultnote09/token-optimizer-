"""Timed chat call to the configured LLM provider (Gemini or OpenAI-compatible).

The key stays on the server: this module reads it from the environment loaded
from .env. Usage numbers come from the provider's response when present and are
labeled provider_reported. A missing usage block is never filled with a guess.
Latency is measured around the HTTP call in milliseconds.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.project_paths import load_environment
from token_enhancer_mvp.compressor import llm_config

NO_KEY_MESSAGE = (
    "No LLM key is configured. Add GEMINI_API_KEY or OPENAI_API_KEY to .env and restart the server."
)


@dataclass
class ChatResult:
    content: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: int | None = None
    error: str | None = None
    provider: str = ""
    model: str = ""
    usage_source: str = "unavailable"


def llm_configured() -> bool:
    load_environment()
    return llm_config() is not None


def configured_model() -> dict[str, str] | None:
    """Provider, model, and base URL without the key."""

    load_environment()
    cfg = llm_config()
    if cfg is None:
        return None
    return {"provider": cfg["provider"], "model": cfg["model"], "base_url": cfg["base_url"]}


def _int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def chat_completion(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    timeout: int = 60,
) -> ChatResult:
    """POST /chat/completions once, with two retries for HTTP 503 only."""

    load_environment()
    cfg = llm_config()
    if cfg is None:
        return ChatResult(error=NO_KEY_MESSAGE)
    use_model = model or cfg["model"]
    body: dict[str, object] = {
        "model": use_model,
        "temperature": float(temperature),
        "messages": messages,
    }
    if max_tokens:
        body["max_tokens"] = int(max_tokens)
    url = f"{cfg['base_url']}/chat/completions"
    last_error = "The provider request failed."
    for attempt in range(3):
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg['api_key']}",
            },
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            latency_ms = int((time.perf_counter() - start) * 1000)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("The provider reply had no text content.")
            usage = data.get("usage") or {}
            prompt_tokens = _int_or_none(usage.get("prompt_tokens"))
            completion_tokens = _int_or_none(usage.get("completion_tokens"))
            total_tokens = _int_or_none(usage.get("total_tokens"))
            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens
            return ChatResult(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                provider=cfg["provider"],
                model=use_model,
                usage_source="provider_reported" if prompt_tokens is not None else "unavailable",
            )
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                detail = ""
            last_error = f"HTTP {exc.code} {detail}".strip()
            if exc.code == 503 and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = str(exc)
            break
    return ChatResult(error=last_error, provider=cfg["provider"], model=use_model)
