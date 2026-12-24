from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.schemas import (
    ChatMessage,
    CountScope,
    MeasurementMethod,
    TokenCountResult,
    TokenizerBackend,
)
from src.tokenizer_service import (
    TokenizerService,
    apply_message_overhead,
    documented_chat_overhead,
    resolve_tiktoken_encoding,
)
from tests.conftest import ByteEncoding, FakeEncoding, make_model, registry_of


def _service(model, encoding=None, resolve=None, hf_factory=None, gemini_factory=None):
    encoding = encoding or FakeEncoding()

    def default_resolve(model_id, configured):
        return encoding, encoding.name, []

    return TokenizerService(
        registry_of(model),
        resolve_tiktoken=resolve or default_resolve,
        hf_factory=hf_factory,
        gemini_factory=gemini_factory,
    )


def test_empty_prompt_is_zero_tokens():
    service = _service(make_model())
    result = service.count_text("", "test-model")
    assert result.success is True
    assert result.token_count == 0
    assert result.measurement_method == MeasurementMethod.EXACT_LOCAL
    assert result.count_scope == CountScope.PLAIN_TEXT
    assert result.is_provider_reported is False


def test_unicode_punctuation_and_code_are_counted_not_rejected():
    service = _service(make_model())
    samples = [
        "Hello, world!",
        "你好 — café",
        "def f(x):\n    return x[0] if x else None  # 你好",
        "¿Qué? ... 'quotes'",
    ]
    for sample in samples:
        result = service.count_text(sample, "test-model")
        assert result.success is True
        assert result.token_count == len(sample)
        assert result.token_count > 0


def test_long_text_is_counted():
    service = _service(make_model())
    text = "a" * 20000
    result = service.count_text(text, "test-model")
    assert result.token_count == 20000


def test_non_string_is_not_a_token_count():
    service = _service(make_model())
    result = service.count_text(None, "test-model")
    assert result.success is False
    assert result.token_count is None
    assert "not a token count" in result.error_message.lower()
    assert "character" in result.assurance_label.lower()


def test_unknown_model_does_not_invent_a_count():
    service = _service(make_model())
    result = service.count_text("hello", "missing-model")
    assert result.success is False
    assert result.token_count is None
    assert result.measurement_method == MeasurementMethod.UNAVAILABLE


def test_tokenizer_is_cached():
    calls = {"n": 0}
    encoding = FakeEncoding()

    def resolve(model_id, configured):
        calls["n"] += 1
        return encoding, encoding.name, []

    service = _service(make_model(), resolve=resolve)
    service.count_text("a", "test-model")
    service.count_text("b", "test-model")
    assert calls["n"] == 1


def test_loader_failure_is_a_result_not_a_crash():
    def resolve(model_id, configured):
        raise RuntimeError("offline")

    service = _service(make_model(), resolve=resolve)
    result = service.count_text("hello", "test-model")
    assert result.success is False
    assert result.token_count is None
    assert "offline" in result.error_message
    assert "not a token count" in result.error_message.lower()


def test_unavailable_backend_does_not_substitute_word_counts():
    model = make_model(
        model_id="no-tokenizer",
        tokenizer_backend=TokenizerBackend.UNAVAILABLE,
        tokenizer_encoding=None,
        notes="No local tokenizer is configured.",
    )
    service = _service(model)
    result = service.count_text("one two three", "no-tokenizer")
    assert result.token_count is None
    assert result.token_count != 3
    assert "not a token count" in result.error_message.lower()


def test_chat_overhead_is_separate_from_plain_text():
    model = make_model(model_id="gpt-4o", tokenizer_encoding="o200k_base")
    service = _service(model)
    plain = service.count_text("hi", "gpt-4o")
    chat = service.count_chat_request([ChatMessage(role="user", content="hi")], "gpt-4o")
    assert plain.token_count == 2
    assert plain.count_scope == CountScope.PLAIN_TEXT
    assert chat.count_scope == CountScope.API_REQUEST
    assert chat.measurement_method == MeasurementMethod.DOCUMENTED_REQUEST_ESTIMATE
    assert chat.token_count == 12
    assert chat.overhead_tokens == 6
    assert chat.is_provider_reported is False
    assert "cookbook" in " ".join(chat.warnings).lower()


def test_model_without_published_overhead_stays_plain_text():
    model = make_model(model_id="gpt-4.1", tokenizer_encoding="o200k_base")
    service = _service(model)
    result = service.count_chat_request(
        [ChatMessage(role="user", content="hi")],
        "gpt-4.1",
    )
    assert documented_chat_overhead("gpt-4.1") is None
    assert result.count_scope == CountScope.PLAIN_TEXT
    assert result.measurement_method == MeasurementMethod.EXACT_LOCAL
    assert result.overhead_tokens == 0
    assert "not an API request count" in " ".join(result.warnings)
    assert result.token_count == len("user") + len("hi")


def test_overhead_rules_do_not_treat_gpt_41_as_gpt_4():
    assert documented_chat_overhead("gpt-4.1") is None
    assert documented_chat_overhead("gpt-5") is None
    assert documented_chat_overhead("gpt-4") is not None
    assert documented_chat_overhead("gpt-4o") is not None
    assert documented_chat_overhead("gpt-4o-mini").assumed_snapshot == "gpt-4o-mini-2024-07-18"
    assert documented_chat_overhead("gpt-4o").assumed_snapshot == "gpt-4o-2024-08-06"


def test_apply_overhead_adds_name_constant():
    rule = documented_chat_overhead("gpt-4o-2024-08-06")
    messages = [ChatMessage(role="user", content="hi", name="ada")]
    total = apply_message_overhead(messages, lambda text: [0] * len(text), rule)
    assert total == 3 + len("user") + len("hi") + len("ada") + 1 + 3


def test_resolve_tiktoken_falls_back_and_warns_on_mismatch():
    class Named:
        def __init__(self, name):
            self.name = name

    def for_model(model_id):
        raise KeyError(model_id)

    encoding, name, warnings = resolve_tiktoken_encoding(
        "future-model",
        "o200k_base",
        for_model,
        lambda encoding_name: Named(encoding_name),
    )
    assert name == "o200k_base"
    assert encoding.name == "o200k_base"
    assert any("no built-in mapping" in warning for warning in warnings)

    def mapped(model_id):
        return Named("o200k_base")

    _, selected, warnings = resolve_tiktoken_encoding("gpt-4o", "cl100k_base", mapped, lambda name: Named(name))
    assert selected == "o200k_base"
    assert any("cl100k_base" in warning for warning in warnings)


def test_local_result_cannot_claim_to_be_provider_reported():
    with pytest.raises(ValidationError):
        TokenCountResult(
            model_id="gpt-4o",
            success=True,
            token_count=1,
            tokenizer_backend=TokenizerBackend.TIKTOKEN,
            measurement_method=MeasurementMethod.EXACT_LOCAL,
            count_scope=CountScope.PLAIN_TEXT,
            is_provider_reported=True,
        )


def test_gemini_missing_package_is_unavailable():
    model = make_model(
        model_id="gemini-test",
        tokenizer_backend=TokenizerBackend.GOOGLE_GENAI_LOCAL,
        tokenizer_encoding=None,
        provider="google",
    )

    def factory(model_id):
        raise ImportError("optional extra missing")

    service = _service(model, gemini_factory=factory)
    result = service.count_text("hello", "gemini-test")
    assert result.token_count is None
    assert result.measurement_method == MeasurementMethod.EXPERIMENTAL_LOCAL or (
        result.measurement_method == MeasurementMethod.UNAVAILABLE
    )
    assert "not a token count" in result.error_message.lower()


def test_gemini_factory_count_is_labeled_experimental():
    model = make_model(
        model_id="gemini-test",
        tokenizer_backend=TokenizerBackend.GOOGLE_GENAI_LOCAL,
        tokenizer_encoding=None,
        provider="google",
    )

    class Counter:
        def count_tokens(self, text):
            return type("Result", (), {"total_tokens": 11})()

    service = _service(model, gemini_factory=lambda model_id: Counter())
    first = service.count_text("hello", "gemini-test")
    second = service.count_text("hello", "gemini-test")
    assert first.token_count == 11
    assert second.token_count == 11
    assert first.measurement_method == MeasurementMethod.EXPERIMENTAL_LOCAL
    assert first.is_provider_reported is False


def test_huggingface_chat_template_is_not_a_bill():
    model = make_model(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        tokenizer_backend=TokenizerBackend.TRANSFORMERS,
        tokenizer_encoding="Qwen/Qwen2.5-0.5B-Instruct",
        pricing_status="unpriced",
        input_price_per_million=None,
        output_price_per_million=None,
        cached_input_price_per_million=None,
        cache_write_price_per_million=None,
        pricing_source_url=None,
        date_last_verified=None,
        price_tier="not_configured",
    )

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [1] * len(text)

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            assert tokenize is True
            assert add_generation_prompt is False
            return [1, 2, 3, 4]

    calls = {"n": 0}

    def factory(repo_id):
        calls["n"] += 1
        return FakeTok()

    service = _service(model, hf_factory=factory)
    result = service.count_chat_request([{"role": "user", "content": "hi"}], model.model_id)
    service.count_text("hi", model.model_id)
    assert result.token_count == 4
    assert result.measurement_method == MeasurementMethod.LOCAL_CHAT_TEMPLATE
    assert result.is_provider_reported is False
    assert calls["n"] == 1


def test_different_encodings_do_not_share_a_count():
    char_model = make_model(model_id="chars", tokenizer_encoding="chars")
    byte_model = make_model(model_id="bytes", tokenizer_encoding="bytes")

    def resolve(model_id, configured):
        if model_id == "bytes":
            encoding = ByteEncoding()
            return encoding, encoding.name, []
        encoding = FakeEncoding()
        return encoding, encoding.name, []

    service = TokenizerService(registry_of(char_model, byte_model), resolve_tiktoken=resolve)
    text = "你好"
    assert service.count_text(text, "chars").token_count == 2
    assert service.count_text(text, "bytes").token_count == len(text.encode("utf-8"))
    assert service.count_text(text, "chars").token_count != service.count_text(text, "bytes").token_count


def test_real_tiktoken_empty_unicode_and_distinct_encodings():
    pytest.importorskip("tiktoken")
    from src.model_registry import ModelRegistry

    registry = ModelRegistry.load()
    service = TokenizerService(registry)
    empty = service.count_text("", "gpt-4o-mini")
    assert empty.token_count == 0
    assert empty.tokenizer_id == "o200k_base"
    assert empty.is_provider_reported is False
    mixed = service.count_text("Hello, 世界! 🎉 def f(x): return x", "gpt-4o-mini")
    assert mixed.success is True
    assert mixed.token_count > 0
    other = service.count_text("Hello, 世界! 🎉 def f(x): return x", "gpt-4-0613")
    assert other.tokenizer_id == "cl100k_base"
    assert other.success is True


def test_shipped_prices_stay_decimal_strings_in_logic():
    assert Decimal("0.10") / Decimal("1000000") == Decimal("0.0000001")
