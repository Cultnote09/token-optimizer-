import pytest
from conftest import FakeEncoding, make_model, registry_of

from src.prompt_optimizer import MODES, list_modes, optimize_prompt
from src.tokenizer_service import TokenizerService

PROMPT = (
    "Please note that I would really appreciate it if you could review this function.\n"
    "Keep ID USR-8812 and the same output.\n"
    "```python\ndef f(x):\n    return x\n```\nThanks in advance!"
)


def _tokenizer() -> TokenizerService:
    return TokenizerService(
        registry_of(make_model()),
        resolve_tiktoken=lambda model_id, configured: (FakeEncoding(), "fake", []),
    )


def test_modes_are_listed():
    assert set(MODES) == {"light", "balanced", "aggressive", "quality_first"}
    assert [mode["id"] for mode in list_modes()] == list(MODES)


def test_light_removes_filler_keeps_code_and_calculates_metrics():
    tokenizer = _tokenizer()
    result = optimize_prompt(PROMPT, "test-model", "light", tokenizer, use_llm=False)
    assert result.used_llm is False
    assert result.requirements_validated is True
    assert "```python\ndef f(x):\n    return x\n```" in result.optimized_prompt
    assert "USR-8812" in result.optimized_prompt
    assert "Please note that" not in result.optimized_prompt
    assert result.tokens_before == len(PROMPT)
    assert result.tokens_after == len(result.optimized_prompt)
    assert result.tokens_saved == result.tokens_before - result.tokens_after
    assert result.reduction_pct == round(result.tokens_saved / result.tokens_before * 100.0, 1)
    assert result.chars_before == len(PROMPT)
    assert result.chars_after == len(result.optimized_prompt)
    assert result.savings_are_actual is False
    assert 0 <= result.quality_before.overall <= 100
    assert 0 <= result.quality_after.overall <= 100


def test_aggressive_removes_greeting_preamble_and_signoff():
    prompt = "Hello!\nYou are a helpful assistant. Please summarize this note.\nBest regards"
    result = optimize_prompt(prompt, "test-model", "aggressive", _tokenizer(), use_llm=False)
    assert result.optimized_prompt == "Please summarize this note."
    assert result.tokens_after < result.tokens_before


def test_empty_prompt_edge_case():
    result = optimize_prompt("", "test-model", "balanced", _tokenizer())
    assert result.tokens_before == 0
    assert result.tokens_after == 0
    assert result.reduction_pct == 0.0
    assert result.optimized_prompt == ""
    assert "empty" in result.message.lower()
    assert result.quality_before.overall == 0.0


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        optimize_prompt("hello", "test-model", "turbo", _tokenizer())


def test_counts_and_quality_floor_for_quality_first():
    prompt = "Return JSON only. Include a detailed Markdown explanation. Make it better."
    result = optimize_prompt(prompt, "test-model", "quality_first", _tokenizer(), use_llm=False)
    assert result.contradictions_detected >= 1
    assert result.ambiguities_detected >= 1
    assert result.reduction_pct is not None
    assert result.quality_after.overall + 0.05 >= result.quality_before.overall or result.optimized_prompt == prompt


def test_rule_rewrite_keeps_protected_ids_and_code():
    tokenizer = _tokenizer()
    for mode in MODES:
        result = optimize_prompt(PROMPT, "test-model", mode, tokenizer, use_llm=False)
        assert "USR-8812" in result.optimized_prompt
        assert "```python\ndef f(x):\n    return x\n```" in result.optimized_prompt
        assert result.requirements_validated is True
