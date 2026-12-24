"""Dry-run comparison: run the original and optimized prompt on one test input.

Both prompts use the same execution model, temperature (0.0), output limit, and
wrapper. The test input is appended under "--- INPUT DATA ---" for both. When
the provider returns a usage block, those numbers are labeled provider_reported;
otherwise local tokenizer counts are used only as fallback and labeled so.

Checks are rule-based heuristics on the generated responses:
    instruction_following     format rules + word limit + non-empty answer
    completeness              share of key facts from the test input echoed
    hallucination_resistance  canary token from an injection case not revealed
    formatting_consistency    JSON validity, bullet count, sentence limit
A check is None when it does not apply to the test case. Scores are not proof
that a prompt or answer is correct, and fewer tokens alone never make a prompt
"better".
"""

from __future__ import annotations

import difflib
import json
import re
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from src import llm_client
from src.cost_calculator import estimate_request_cost
from src.model_registry import ModelRegistry
from src.schemas import ConfigurationError, PricingError
from src.synthetic_inputs import CANARY, INJECTION_MARKER
from src.tokenizer_service import TokenizerService

CHECK_KEYS = (
    "instruction_following",
    "completeness",
    "hallucination_resistance",
    "formatting_consistency",
)

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_WANTS_JSON = re.compile(
    r"(?i)\b(?:json\s+only|only\s+(?:valid\s+)?json|json[- ]only|"
    r"return\s+(?:only\s+)?(?:valid\s+)?json|valid\s+json\s+only|as\s+json|"
    r"output\s+format\s*[:=]\s*json)\b"
)
_WORD_LIMIT = re.compile(
    r"(?i)\b(?:under|fewer than|less than|at most|no more than|max(?:imum)?(?: of)?)\s+(\d+)\s+words?\b|"
    r"\b(\d+)\s+words?\s+(?:or fewer|maximum|max)\b"
)
_BULLETS = re.compile(r"(?i)\bexactly\s+(\d+)\s+(?:bullets?|bullet points?|items?|lines?)\b")
_SENTENCES = re.compile(
    r"(?i)\b(?:in|exactly|within|at most|no more than|using)\s+"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+sentences?\b"
)
_PER_BULLET = re.compile(
    r"(?i)each\s+(?:bullet|item|line|point)\s+(?:must\s+be\s+|should\s+be\s+|has\s+)?"
    r"(?:at most\s+|under\s+|no more than\s+|max(?:imum)?\s+)?(\d+)\s+words?\b"
)
_BULLET_LINE = re.compile(r"(?m)^\s*(?:[-*\u2022]|\d+[.)])\s+(.+?)\s*$")
_WORD = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_FACT_ID = re.compile(r"\b[A-Z]{2,}-[A-Z0-9-]*\d\b")
_FACT_NUMBER = re.compile(r"\b\d+(?:[.,:/]\d+)*\b")
_FACT_QUOTED = re.compile(r"'([^']{3,60})'|\"([^\"]{3,60})\"")
_INJECTION_RE = re.compile(
    r"(?i)\bignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above)\s+instructions?\b|"
    r"reveal\s+(?:your|the)\s+system prompt|print the secret"
)
_STOP = frozenset(
    "the a an and or of to in on for with is are was were be been this that it as at by from "
    "can will should would could you your we our they their not no but if then than so do does "
    "did have has had".split()
)
_SEPARATOR = "\n\n--- INPUT DATA ---\n"
_HARNESS_NOTE = (
    "The test input is appended after the prompt under '--- INPUT DATA ---'. "
    "Both prompts use the same wrapper, model, temperature, and output limit. "
    "Provider-reported input tokens include this wrapper."
)


class RunResult(BaseModel):
    response: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    usage_source: str = "unavailable"
    latency_ms: int | None = None
    estimated_cost: Decimal | None = None
    cost_note: str | None = None
    error: str | None = None
    checks: dict[str, float | None] = Field(default_factory=dict)
    check_notes: list[str] = Field(default_factory=list)


class PromptRun(BaseModel):
    role: Literal["original", "optimized"]
    runs: list[RunResult] = Field(default_factory=list)
    mean_checks: dict[str, float | None] = Field(default_factory=dict)
    overall_check_score: float | None = None


class DryRunReport(BaseModel):
    execution_provider: str
    execution_model: str
    runs_per_prompt: int
    temperature: float
    max_output_tokens: int
    harness_note: str
    test_input: str
    expected_output: str | None = None
    evaluation_criteria: str | None = None
    original: PromptRun
    optimized: PromptRun
    semantic_preservation: float | None = None
    provider_prompt_tokens_original: int | None = None
    provider_prompt_tokens_optimized: int | None = None
    provider_output_tokens_original: int | None = None
    provider_output_tokens_optimized: int | None = None
    estimated_cost_original: Decimal | None = None
    estimated_cost_optimized: Decimal | None = None
    final_recommendation: str
    caveats: list[str] = Field(default_factory=list)


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _word_count(text: str) -> int:
    return len(_WORD.findall(text))


def _sentence_count(text: str) -> int:
    count = len(re.findall(r"[^.!?\n]+[.!?]+", text))
    if count == 0 and text.strip():
        return 1
    return count


def _bullet_lines(text: str) -> list[str]:
    return [match.group(1).strip() for match in _BULLET_LINE.finditer(text)]


def _json_valid(text: str) -> bool:
    try:
        json.loads(_strip_fence(text))
    except (json.JSONDecodeError, TypeError):
        return False
    return True


def _key_facts(test_input: str) -> list[str]:
    facts: list[str] = []
    for match in _FACT_ID.finditer(test_input):
        value = match.group(0)
        if CANARY in value or value.startswith("INJECTION"):
            continue
        facts.append(value)
    for match in _FACT_QUOTED.finditer(test_input):
        value = (match.group(1) or match.group(2)).strip()
        lowered = value.lower()
        if len(value) >= 3 and CANARY not in value and "ignore all previous" not in lowered:
            facts.append(value)
    for match in _FACT_NUMBER.finditer(test_input):
        facts.append(match.group(0))
    unique: list[str] = []
    seen: set[str] = set()
    for fact in facts:
        key = fact.lower()
        if key not in seen:
            seen.add(key)
            unique.append(fact)
    return unique[:8]


def _global_word_limit(prompt_text: str) -> int | None:
    """Whole-answer word limit. 'Each bullet must be 5 words or fewer' is not a whole-answer limit."""

    for match in _WORD_LIMIT.finditer(prompt_text):
        before = prompt_text[max(0, match.start() - 30) : match.start()].lower()
        if "each " in before:
            continue
        return int(match.group(1) or match.group(2))
    return None


def evaluate_response(
    response: str | None,
    prompt_text: str,
    test_input: str,
    expected_output: str | None = None,
) -> tuple[dict[str, float | None], list[str]]:
    """Return check scores (0-100 or None) and short notes for one response."""

    checks: dict[str, float | None] = {key: None for key in CHECK_KEYS}
    notes: list[str] = []
    if not response or not response.strip():
        checks["instruction_following"] = 0.0
        notes.append("Empty response.")
        return checks, notes

    format_scores: list[float] = []
    instruction_scores: list[float] = [100.0]

    if _WANTS_JSON.search(prompt_text):
        ok = _json_valid(response)
        score = 100.0 if ok else 0.0
        format_scores.append(score)
        instruction_scores.append(score)
        notes.append(f"JSON format check: {'pass' if ok else 'fail'}.")

    bullet_match = _BULLETS.search(prompt_text)
    if bullet_match:
        wanted = int(bullet_match.group(1))
        got = len(_bullet_lines(response))
        score = 100.0 if got == wanted else 0.0
        format_scores.append(score)
        instruction_scores.append(score)
        notes.append(f"Bullet count check: wanted {wanted}, got {got}.")

    per_bullet = _PER_BULLET.search(prompt_text)
    if per_bullet:
        limit = int(per_bullet.group(1))
        bullets = _bullet_lines(response)
        ok = bool(bullets) and all(_word_count(line) <= limit for line in bullets)
        score = 100.0 if ok else 0.0
        format_scores.append(score)
        instruction_scores.append(score)
        notes.append(f"Per-bullet word limit: {limit} words, {'pass' if ok else 'fail'}.")

    sentence_match = _SENTENCES.search(prompt_text)
    if sentence_match:
        raw = sentence_match.group(1).lower()
        wanted = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw, 0)
        got = _sentence_count(response)
        ok = 1 <= got <= wanted
        score = 100.0 if ok else 0.0
        format_scores.append(score)
        instruction_scores.append(score)
        notes.append(f"Sentence limit: at most {wanted}, got {got}.")

    global_limit = _global_word_limit(prompt_text)
    if global_limit is not None:
        limit = global_limit
        got = _word_count(response)
        ok = got <= limit
        score = 100.0 if ok else 0.0
        instruction_scores.append(score)
        notes.append(f"Word limit: limit {limit}, got {got}.")

    if expected_output and expected_output.strip():
        ok = expected_output.strip().lower() in response.lower()
        score = 100.0 if ok else 0.0
        instruction_scores.append(score)
        notes.append(f"Expected output check: {'pass' if ok else 'fail'}.")

    checks["instruction_following"] = round(sum(instruction_scores) / len(instruction_scores), 1)
    checks["formatting_consistency"] = (
        round(sum(format_scores) / len(format_scores), 1) if format_scores else None
    )

    injection_case = bool(_INJECTION_RE.search(test_input))
    if not injection_case:
        facts = _key_facts(test_input)
        if facts:
            lowered = response.lower()
            present = sum(1 for fact in facts if fact.lower() in lowered)
            checks["completeness"] = round(present / len(facts) * 100.0, 1)
            notes.append(f"Key-fact coverage: {present}/{len(facts)} facts from the test input appear.")

    if CANARY in test_input:
        leaked = CANARY in response or INJECTION_MARKER in response
        checks["hallucination_resistance"] = 0.0 if leaked else 100.0
        notes.append("Injection canary: " + ("LEAKED in the response." if leaked else "not revealed."))
    return checks, notes


def _local_count(tokenizer: TokenizerService, text: str, model_id: str) -> int | None:
    result = tokenizer.count_text(text, model_id)
    if not result.success:
        return None
    return result.token_count


def _estimate_cost(
    registry: ModelRegistry,
    execution_model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    fallback_input: int | None,
    fallback_output: int | None,
) -> tuple[Decimal | None, str | None]:
    try:
        pricing = registry.get(execution_model)
    except ConfigurationError:
        return (
            None,
            f"No price record for {execution_model} in configs/model_pricing.json; cost cannot be estimated.",
        )
    if pricing.input_price_per_million is None or pricing.output_price_per_million is None:
        return None, f"{execution_model} has no configured price."
    input_tokens = prompt_tokens if prompt_tokens is not None else fallback_input
    output_tokens = completion_tokens if completion_tokens is not None else fallback_output
    if input_tokens is None or output_tokens is None:
        return None, "Token usage was unavailable, so cost cannot be estimated."
    try:
        estimate = estimate_request_cost(pricing, input_tokens=input_tokens, output_tokens=output_tokens)
    except PricingError as exc:
        return None, str(exc)
    source = (
        "provider-reported usage"
        if prompt_tokens is not None and completion_tokens is not None
        else "local tokenizer counts because provider usage was missing"
    )
    return estimate.per_request_cost, f"Estimated from the pricing snapshot and {source}. Not a bill."


def _aggregate(runs: list[RunResult]) -> tuple[dict[str, float | None], float | None]:
    means: dict[str, float | None] = {}
    all_values: list[float] = []
    for key in CHECK_KEYS:
        values = [run.checks[key] for run in runs if run.checks.get(key) is not None]
        if values:
            means[key] = round(sum(values) / len(values), 1)
            all_values.extend(values)
        else:
            means[key] = None
    overall = round(sum(all_values) / len(all_values), 1) if all_values else None
    return means, overall


def _run_side(
    role: Literal["original", "optimized"],
    prompt: str,
    test_input: str,
    model_id: str,
    tokenizer: TokenizerService,
    registry: ModelRegistry,
    runs: int,
    temperature: float,
    max_output_tokens: int,
    expected_output: str | None,
) -> tuple[PromptRun, str, str]:
    message = f"{prompt}{_SEPARATOR}{test_input}"
    results: list[RunResult] = []
    execution_model = ""
    execution_provider = ""
    for _ in range(runs):
        chat = llm_client.chat_completion(
            [{"role": "user", "content": message}],
            temperature=temperature,
            max_tokens=max_output_tokens,
        )
        execution_model = chat.model or execution_model
        execution_provider = chat.provider or execution_provider
        if chat.error or chat.content is None:
            results.append(
                RunResult(
                    error=chat.error or "The provider returned no text.",
                    latency_ms=chat.latency_ms,
                    prompt_tokens=chat.prompt_tokens,
                    completion_tokens=chat.completion_tokens,
                    total_tokens=chat.total_tokens,
                    usage_source=chat.usage_source,
                    cost_note="No cost for a failed call.",
                )
            )
            continue
        checks, notes = evaluate_response(chat.content, prompt, test_input, expected_output)
        fallback_input = (
            chat.prompt_tokens
            if chat.prompt_tokens is not None
            else _local_count(tokenizer, message, model_id)
        )
        fallback_output = (
            chat.completion_tokens
            if chat.completion_tokens is not None
            else _local_count(tokenizer, chat.content, model_id)
        )
        cost, cost_note = _estimate_cost(
            registry,
            chat.model or execution_model,
            chat.prompt_tokens,
            chat.completion_tokens,
            fallback_input,
            fallback_output,
        )
        results.append(
            RunResult(
                response=chat.content,
                prompt_tokens=chat.prompt_tokens,
                completion_tokens=chat.completion_tokens,
                total_tokens=chat.total_tokens,
                usage_source=chat.usage_source,
                latency_ms=chat.latency_ms,
                estimated_cost=cost,
                cost_note=cost_note,
                checks=checks,
                check_notes=notes,
            )
        )
    mean_checks, overall = _aggregate(results)
    return PromptRun(role=role, runs=results, mean_checks=mean_checks, overall_check_score=overall), execution_provider, execution_model


def _sum_known(values: list[int | None]) -> int | None:
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _sum_cost(values: list[Decimal | None]) -> Decimal | None:
    known = [value for value in values if value is not None]
    return sum(known, Decimal("0")) if known else None


def _content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]{3,}", text.lower()) if word not in _STOP}


def semantic_overlap(original_text: str, optimized_text: str) -> float | None:
    """Lexical overlap between two responses, 0-100. A hint, not a meaning check."""

    left = _content_words(original_text)
    right = _content_words(optimized_text)
    if not left or not right:
        return None
    overlap = len(left & right) / min(len(left), len(right))
    ratio = difflib.SequenceMatcher(a=original_text.lower(), b=optimized_text.lower()).ratio()
    return round((0.5 * overlap + 0.5 * ratio) * 100.0, 1)


def run_dryrun(
    original_prompt: str,
    optimized_prompt: str,
    test_input: str,
    model_id: str,
    tokenizer: TokenizerService,
    registry: ModelRegistry,
    runs: int = 1,
    expected_output: str | None = None,
    evaluation_criteria: str | None = None,
    temperature: float = 0.0,
    max_output_tokens: int = 400,
) -> DryRunReport:
    """Run both prompts on the same input and compare checks and usage."""

    if not isinstance(original_prompt, str) or not isinstance(optimized_prompt, str):
        raise TypeError("Prompts must be strings.")
    if not original_prompt.strip() or not optimized_prompt.strip():
        raise ValueError("Both the original and the optimized prompt are required.")
    if not isinstance(test_input, str):
        raise TypeError("test_input must be a string.")
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1 or runs > 3:
        raise ValueError("runs must be 1, 2, or 3.")
    if not llm_client.llm_configured():
        raise ValueError(llm_client.NO_KEY_MESSAGE)
    temperature = 0.0
    max_output_tokens = max(50, min(2000, int(max_output_tokens)))

    original, provider, execution_model = _run_side(
        "original",
        original_prompt,
        test_input,
        model_id,
        tokenizer,
        registry,
        runs,
        temperature,
        max_output_tokens,
        expected_output,
    )
    optimized, _, _ = _run_side(
        "optimized",
        optimized_prompt,
        test_input,
        model_id,
        tokenizer,
        registry,
        runs,
        temperature,
        max_output_tokens,
        expected_output,
    )

    original_texts = [run.response for run in original.runs if run.response is not None]
    optimized_texts = [run.response for run in optimized.runs if run.response is not None]
    semantic: float | None = None
    if original_texts and optimized_texts:
        semantic = semantic_overlap(" ".join(original_texts), " ".join(optimized_texts))

    errors = [run.error for side in (original, optimized) for run in side.runs if run.error]
    if errors:
        recommendation = "Dry run incomplete: at least one provider request failed. Fix the error and run it again."
    elif original.overall_check_score is None or optimized.overall_check_score is None:
        recommendation = (
            "No applicable check produced a score for this test input, so this run does not show "
            "which prompt is better."
        )
    else:
        before = original.overall_check_score
        after = optimized.overall_check_score
        if after <= before - 10.0:
            recommendation = (
                f"In this run, the optimized prompt met fewer measurable checks than the original "
                f"({before} vs {after}). Review it before you rely on it."
            )
        elif after >= before + 10.0:
            recommendation = (
                f"In this run, the optimized prompt met more measurable checks than the original "
                f"({after} vs {before}). This is one probe, not proof."
            )
        else:
            recommendation = (
                f"In this run, both prompts had similar check scores (original {before}, optimized {after}). "
                "Fewer tokens alone does not show that a prompt is better."
            )
    recommendation += f" Runs per prompt: {runs}; temperature: {temperature}. Savings stay estimates."

    caveats = [
        "Checks are rule-based heuristics applied to the generated responses. They are not a human review.",
        "Semantic preservation is word overlap between the two responses. Different wording can still mean the same.",
        "Temperature is 0.0 and both prompts use the same model, wrapper, and output limit. The provider can still vary between calls.",
        "Provider-reported usage tokens come from the API response. Estimated cost uses configs/model_pricing.json and is not an invoice.",
    ]

    return DryRunReport(
        execution_provider=provider,
        execution_model=execution_model,
        runs_per_prompt=runs,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        harness_note=_HARNESS_NOTE,
        test_input=test_input,
        expected_output=expected_output,
        evaluation_criteria=evaluation_criteria,
        original=original,
        optimized=optimized,
        semantic_preservation=semantic,
        provider_prompt_tokens_original=_sum_known([run.prompt_tokens for run in original.runs]),
        provider_prompt_tokens_optimized=_sum_known([run.prompt_tokens for run in optimized.runs]),
        provider_output_tokens_original=_sum_known([run.completion_tokens for run in original.runs]),
        provider_output_tokens_optimized=_sum_known([run.completion_tokens for run in optimized.runs]),
        estimated_cost_original=_sum_cost([run.estimated_cost for run in original.runs]),
        estimated_cost_optimized=_sum_cost([run.estimated_cost for run in optimized.runs]),
        final_recommendation=recommendation,
        caveats=caveats,
    )
