"""Mode-based prompt optimizer with safety fallbacks and before/after metrics.

Modes:
    light          minimal wording fixes and obvious repetition removal
    balanced       clarity and redundancy cleanup, requirements kept
    aggressive     stronger cleanup plus an aggressive LLM rewrite instruction
    quality_first  keeps the original when the measured quality score drops

Rule cleanup always runs first. When use_llm is True and a key is set, the LLM
rewrites the original prompt with a mode-specific instruction. Every candidate
is checked: code spans, URLs, IDs, numbers, and numbered constraint lines from
the original must survive. A candidate that loses a protected item, would be
empty, or (in quality_first) scores lower than the original is rejected and a
safer candidate is used. Savings are token-count estimates, not measured
savings from running the rewritten prompt.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.prompt_enhancer import missing_requirements
from src.prompt_quality import QualityScore, score_prompt
from src.prompt_review import PromptReview, review_prompt
from src.tokenizer_service import TokenizerService
from token_enhancer_mvp.compressor import (
    CompressionConfig,
    compress_deterministic,
    enhance_with_llm,
)

ModeId = Literal["light", "balanced", "aggressive", "quality_first"]

MODES: dict[str, dict[str, str]] = {
    "light": {
        "label": "Light optimization",
        "description": "Fix wording, remove obvious repetition, keep the structure. Minimal changes.",
        "llm_instruction": (
            "Make minimal changes. Keep the original structure, section labels, and wording where possible. "
            "Only remove clear filler and fix readability."
        ),
    },
    "balanced": {
        "label": "Balanced optimization",
        "description": "Improve clarity, remove redundant instructions, keep all essential requirements.",
        "llm_instruction": (
            "Improve clarity and remove redundant instructions. Keep every essential requirement, "
            "example, constraint, and output specification."
        ),
    },
    "aggressive": {
        "label": "Aggressive optimization",
        "description": "Rewrite verbose instructions and maximize reduction without losing meaning.",
        "llm_instruction": (
            "Rewrite aggressively to maximize token reduction. Merge repeated requirements, shorten verbose "
            "sentences, and drop context that is unrelated to the task. Keep all essential facts, code, IDs, "
            "numbers, output format rules, and safety text."
        ),
    },
    "quality_first": {
        "label": "Quality-first optimization",
        "description": "Optimize only where measured quality is kept or improved.",
        "llm_instruction": (
            "Prioritize correctness and instruction-following. Keep important examples, constraints, and safety "
            "text. Only make a change when the result stays clear and complete."
        ),
    },
}

_AGGRESSIVE_LINE_RULES = (
    re.compile(r"(?im)^\s*(?:hi|hello|hey|greetings)[!,.]?\s*$"),
    re.compile(r"(?im)^\s*(?:best regards|kind regards|regards|sincerely|thanks|thank you)[!,.]?\s*$"),
    re.compile(r"(?i)\byou are a helpful assistant[.!]?\s*"),
    re.compile(r"(?i)\bi hope (?:that )?this (?:message )?(?:finds you well|helps)[.!]?\s*"),
)


class OptimizeResult(BaseModel):
    mode: str
    mode_label: str
    mode_description: str
    original_prompt: str
    optimized_prompt: str
    used_llm: bool
    tokens_before: int | None = None
    tokens_after: int | None = None
    tokens_saved: int | None = None
    reduction_pct: float | None = None
    chars_before: int
    chars_after: int
    chars_saved: int
    redundant_sentences_removed: int
    contradictions_detected: int
    ambiguities_detected: int
    quality_before: QualityScore
    quality_after: QualityScore
    requirements_validated: bool
    missing_requirements: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    message: str
    savings_are_actual: bool = False


def list_modes() -> list[dict[str, str]]:
    return [{"id": key, **value} for key, value in MODES.items()]


def _aggressive_clean(text: str) -> str:
    """Remove greeting lines and assistant preambles in prose only."""

    from src.prompt_analyzer import segment_text

    pieces: list[str] = []
    for segment in segment_text(text):
        if segment.kind == "protected":
            pieces.append(segment.text)
            continue
        prose = segment.text
        for pattern in _AGGRESSIVE_LINE_RULES:
            prose = pattern.sub("", prose)
        pieces.append(prose)
    cleaned = "".join(pieces).strip()
    return re.sub(r"^[\s,;:]+(?=\S)", "", cleaned)


def _count(text: str, model_id: str, tokenizer: TokenizerService) -> int | None:
    result = tokenizer.count_text(text, model_id)
    if not result.success:
        return None
    return result.token_count


def _redundant_removed(before: PromptReview, after: PromptReview) -> int:
    before_count = before.redundancy.duplicate_sentences + before.redundancy.duplicate_lines
    after_count = after.redundancy.duplicate_sentences + after.redundancy.duplicate_lines
    return max(0, before_count - after_count)


def optimize_prompt(
    prompt: str,
    model_id: str,
    mode: ModeId = "balanced",
    tokenizer: TokenizerService | None = None,
    use_llm: bool = False,
) -> OptimizeResult:
    """Optimize one prompt and return the rewrite, comparison metrics, and scores."""

    if not isinstance(prompt, str):
        raise TypeError("Prompt text must be a string.")
    if mode not in MODES:
        raise ValueError(f"Unknown optimization mode {mode!r}. Allowed: {', '.join(MODES)}.")
    if tokenizer is None:
        raise ValueError("A TokenizerService is required to count tokens.")
    mode_info = MODES[mode]
    review_before = review_prompt(prompt)
    quality_before = score_prompt(prompt, review_before)

    if not prompt.strip():
        empty_review = review_prompt("")
        empty_quality = score_prompt("", empty_review)
        return OptimizeResult(
            mode=mode,
            mode_label=mode_info["label"],
            mode_description=mode_info["description"],
            original_prompt=prompt,
            optimized_prompt=prompt,
            used_llm=False,
            tokens_before=_count(prompt, model_id, tokenizer),
            tokens_after=_count(prompt, model_id, tokenizer),
            tokens_saved=None,
            reduction_pct=0.0,
            chars_before=len(prompt),
            chars_after=len(prompt),
            chars_saved=0,
            redundant_sentences_removed=0,
            contradictions_detected=0,
            ambiguities_detected=0,
            quality_before=quality_before,
            quality_after=empty_quality,
            requirements_validated=True,
            notes=[],
            message="The prompt is empty, so there is nothing to optimize.",
        )

    det_result = compress_deterministic(prompt, config=CompressionConfig(model=model_id))
    det_text = det_result.compressed_prompt
    notes = list(det_result.notes)
    used_llm = False
    candidate = det_text
    if use_llm:
        enhanced = enhance_with_llm(
            det_result,
            model="gpt-4o-mini",
            mode_instruction=mode_info["llm_instruction"],
        )
        candidate = enhanced.compressed_prompt
        notes = list(enhanced.notes)
        used_llm = enhanced.used_llm

    if mode == "aggressive":
        cleaned = _aggressive_clean(candidate)
        if cleaned:
            candidate = cleaned

    # Safety fallback: never accept a rewrite that drops a protected item or is empty.
    missing = missing_requirements(prompt, candidate)
    if candidate.strip() == "" or missing:
        fallback_notes = []
        fallback_notes.append(
            "Rewrite was rejected because it would be empty or lost protected item(s); used a safer output."
        )
        candidate = _aggressive_clean(det_text) if mode == "aggressive" else det_text
        missing = missing_requirements(prompt, candidate)
        if candidate.strip() == "" or missing:
            candidate = prompt
            fallback_notes.append("Rule-based output lost protected item(s); kept the original prompt.")
            missing = missing_requirements(prompt, candidate)
        notes.extend(fallback_notes)
        used_llm = False

    quality_after = score_prompt(candidate)
    if mode == "quality_first" and quality_after.overall + 0.05 < quality_before.overall:
        candidate = prompt
        quality_after = quality_before
        used_llm = False
        notes.append(
            f"Kept the original prompt because the measured quality score dropped "
            f"({quality_before.overall} -> {quality_after.overall} is not allowed in quality_first mode)."
        )

    review_after = review_prompt(candidate)
    tokens_before = _count(prompt, model_id, tokenizer)
    tokens_after = _count(candidate, model_id, tokenizer)
    tokens_saved: int | None = None
    reduction_pct: float | None = None
    if tokens_before is not None and tokens_after is not None:
        tokens_saved = tokens_before - tokens_after
        reduction_pct = 0.0 if tokens_before == 0 else round(tokens_saved / tokens_before * 100.0, 1)
    requirements_validated = not missing

    if candidate.strip() == prompt.strip():
        message = f"{mode_info['label']}: no safe change was found. The prompt is unchanged."
    else:
        source = "LLM rewrite" if used_llm else "rule-based rewrite"
        message = f"{mode_info['label']} ready ({source})."
        if tokens_saved is not None:
            message += f" Estimated saving: {tokens_saved} token(s) ({reduction_pct}%)."
        else:
            message += " This model has no local tokenizer here, so the token saving is unknown."
    message += (
        f" Measured quality score: before {quality_before.overall}, after {quality_after.overall}."
        " Savings are estimates, not actual savings."
    )
    if not requirements_validated:
        message += f" Review needed: {len(missing)} protected item(s) are not in the rewrite."

    return OptimizeResult(
        mode=mode,
        mode_label=mode_info["label"],
        mode_description=mode_info["description"],
        original_prompt=prompt,
        optimized_prompt=candidate,
        used_llm=used_llm,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_saved=tokens_saved,
        reduction_pct=reduction_pct,
        chars_before=len(prompt),
        chars_after=len(candidate),
        chars_saved=len(prompt) - len(candidate),
        redundant_sentences_removed=_redundant_removed(review_before, review_after),
        contradictions_detected=len(review_before.contradictions),
        ambiguities_detected=len(review_before.ambiguity),
        quality_before=quality_before,
        quality_after=quality_after,
        requirements_validated=requirements_validated,
        missing_requirements=missing,
        notes=notes,
        message=message,
    )
