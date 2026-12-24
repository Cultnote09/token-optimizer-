"""Deterministic prompt rewriter, wired into the Prompt Analyzer.

It wraps the rules in ``token_enhancer_mvp.compressor``, recounts the original
and the rewritten prompt with this project's own tokenizer, and checks that
code, inline code, SQL, URLs, IDs, numbers, and constraint lines survive.
Savings stay estimates: the app never runs the rewritten request, so
``completion_evaluated`` is always false and ``savings_are_actual`` stays false.
"""

from __future__ import annotations

import re
from decimal import Decimal

from src.project_paths import load_environment
from src.schemas import OptimizationRequest, OptimizationResult
from src.tokenizer_service import TokenizerService
from token_enhancer_mvp.compressor import (
    CompressionConfig,
    compress_deterministic,
    enhance_with_llm,
    llm_config,
    missing_protected_spans,
)

_URL = re.compile(r"https?://\S+")
_ID_OR_NUMBER = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d+(?:[.,:]\d+)*)\b")
_CONSTRAINT_LINE = re.compile(r"(?m)^\s*(?:[-*]|\d+[.)])\s+\S.*$")


def llm_available() -> bool:
    """True when GEMINI_API_KEY or an OpenAI-compatible key is set."""

    load_environment()
    return llm_config() is not None


def llm_provider() -> str | None:
    """Name of the provider the configured key will call, or None."""

    load_environment()
    cfg = llm_config()
    return None if cfg is None else cfg["provider"]


def missing_requirements(original: str, candidate: str) -> list[str]:
    """List protected items from the original prompt that the rewrite lost."""

    items: list[str] = list(missing_protected_spans(original, candidate))
    for pattern in (_URL, _ID_OR_NUMBER, _CONSTRAINT_LINE):
        for match in pattern.finditer(original):
            item = match.group(0).strip()
            if item and item not in candidate:
                items.append(item)
    return items


class RuleBasedPromptOptimizer:
    """Rewrite a prompt with deterministic rules, then recount both versions."""

    def __init__(self, tokenizer: TokenizerService) -> None:
        self._tokenizer = tokenizer

    def optimize(
        self, request: OptimizationRequest, use_llm: bool = False
    ) -> OptimizationResult:
        original = request.original_prompt
        model_id = request.model_id

        compressed = compress_deterministic(
            prompt=original,
            config=CompressionConfig(model=model_id),
        )
        notes = list(compressed.notes)
        candidate = compressed.compressed_prompt
        used_llm = False

        if use_llm and original.strip():
            enhanced = enhance_with_llm(compressed, model="gpt-4o-mini")
            candidate = enhanced.compressed_prompt
            notes = list(enhanced.notes)
            used_llm = enhanced.used_llm

        if not original.strip():
            return OptimizationResult(
                status="estimated_only",
                original_prompt=original,
                optimized_prompt=original,
                message="The prompt is empty, so there is nothing to enhance.",
            )

        missing = missing_requirements(original, candidate)
        requirements_validated = not missing
        tokens_before = self._count(original, model_id)
        tokens_after = self._count(candidate, model_id)

        gross: Decimal | None = None
        if tokens_before is not None and tokens_after is not None:
            gross = Decimal(tokens_before - tokens_after)

        if candidate.strip() == original.strip():
            message = "No filler phrases or repeated lines were found. The prompt is unchanged."
        else:
            message = f"Enhanced prompt ready ({'LLM rewrite' if used_llm else 'rule-based rewrite'})."

        if tokens_before is None or tokens_after is None:
            message += " This model has no local tokenizer here, so the token saving is unknown."
        elif gross is not None:
            pct = (gross / Decimal(tokens_before) * 100) if tokens_before > 0 else Decimal(0)
            message += f" Estimated saving: {gross} token(s) ({pct:.1f}%)."

        if not requirements_validated:
            message += (
                f" Review needed: {len(missing)} protected item(s) are not in the rewrite, "
                "so check the text before you use it."
            )

        message += " Savings are estimates, not actual savings."

        return OptimizationResult(
            status="estimated_only",
            original_prompt=original,
            optimized_prompt=candidate,
            original_input_tokens=tokens_before,
            optimized_input_tokens=tokens_after,
            estimated_gross_savings=gross,
            optimization_call_cost=None,
            net_savings_after_optimizer_cost=None,
            requirements_validated=requirements_validated,
            savings_are_actual=False,
            message=message,
            notes=notes,
            missing_requirements=missing,
        )

    def _count(self, text: str, model_id: str) -> int | None:
        result = self._tokenizer.count_text(text, model_id)
        if not result.success:
            return None
        return result.token_count
