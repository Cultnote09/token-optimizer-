"""Shared fixtures. Tokenizers here are fakes, so the unit tests do not download models."""

from decimal import Decimal

from src.model_registry import ModelRegistry
from src.schemas import ModelPricing, PricingStatus, TokenizerBackend


class FakeEncoding:
    """One token per Unicode character. This is a test double, not a model tokenizer."""

    def __init__(self, name: str = "fake") -> None:
        self.name = name

    def encode(self, text: str, **kwargs):
        if text == "":
            return []
        return list(range(len(text)))


class ByteEncoding(FakeEncoding):
    """One token per UTF-8 byte, so non-ASCII text diverges from FakeEncoding."""

    def encode(self, text: str, **kwargs):
        if text == "":
            return []
        return list(range(len(text.encode("utf-8"))))


def make_model(**overrides) -> ModelPricing:
    payload = dict(
        provider="test",
        model_id="test-model",
        display_name="Test model",
        currency="USD",
        input_price_per_million=Decimal("2"),
        output_price_per_million=Decimal("4"),
        cached_input_price_per_million=Decimal("0.5"),
        cache_write_price_per_million=Decimal("2.5"),
        pricing_source_url="https://example.com/pricing",
        date_last_verified="2026-10-11",
        pricing_status=PricingStatus.SNAPSHOT,
        price_tier="test",
        tokenizer_backend=TokenizerBackend.TIKTOKEN,
        tokenizer_encoding="fake",
        notes="Fixture pricing. Not a provider bill.",
    )
    payload.update(overrides)
    return ModelPricing(**payload)


def registry_of(*models: ModelPricing) -> ModelRegistry:
    return ModelRegistry.from_models(list(models))
