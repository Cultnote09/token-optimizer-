from datetime import date
from decimal import Decimal

import pytest

from src.cost_calculator import estimate_request_cost, explain_cost, format_money, parse_price
from src.model_comparison import compare_models, same_count_price_table
from src.model_registry import ModelRegistry, is_pricing_stale, registry_to_json_dict, replace_rates
from src.project_paths import DEFAULT_PRICING_PATH
from src.schemas import ConfigurationError, PricingError, PricingStatus, TokenizerBackend
from src.tokenizer_service import TokenizerService
from tests.conftest import ByteEncoding, FakeEncoding, make_model, registry_of


def test_basic_formula_splits_input_and_output():
    pricing = make_model(input_price_per_million=Decimal("2"), output_price_per_million=Decimal("4"))
    estimate = estimate_request_cost(pricing, input_tokens=1_000_000, output_tokens=1_000_000)
    assert estimate.input_cost == Decimal("2")
    assert estimate.output_cost == Decimal("4")
    assert estimate.per_request_cost == Decimal("6")
    assert estimate.cost_kind == "estimated"
    assert estimate.is_provider_reported is False


def test_one_token_keeps_decimal_precision():
    pricing = make_model(
        input_price_per_million=Decimal("0.10"),
        output_price_per_million=Decimal("0"),
        cached_input_price_per_million=Decimal("0"),
    )
    estimate = estimate_request_cost(pricing, input_tokens=1, output_tokens=0)
    assert estimate.total_cost == Decimal("0.0000001")
    assert isinstance(estimate.total_cost, Decimal)
    assert format_money(estimate.total_cost) == "0.0000001"


def test_zero_tokens_are_zero_cost():
    estimate = estimate_request_cost(make_model(), input_tokens=0, output_tokens=0)
    assert estimate.per_request_cost == Decimal("0")
    assert estimate.input_cost == Decimal("0")
    assert estimate.output_cost == Decimal("0")
    assert "because expected output tokens is 0" in explain_cost(estimate)


def test_cached_and_write_tokens_are_not_double_counted():
    pricing = make_model(
        input_price_per_million=Decimal("3"),
        cached_input_price_per_million=Decimal("0.30"),
        cache_write_price_per_million=Decimal("3.75"),
        output_price_per_million=Decimal("0"),
    )
    estimate = estimate_request_cost(
        pricing,
        input_tokens=1000,
        output_tokens=0,
        cached_input_tokens=200,
        cache_write_tokens=300,
    )
    assert estimate.uncached_input_tokens == 500
    assert estimate.uncached_input_cost == Decimal("500") * Decimal("3") / Decimal("1000000")
    assert estimate.cached_input_cost == Decimal("200") * Decimal("0.30") / Decimal("1000000")
    assert estimate.cache_write_cost == Decimal("300") * Decimal("3.75") / Decimal("1000000")
    assert estimate.input_cost == (
        estimate.uncached_input_cost + estimate.cached_input_cost + estimate.cache_write_cost
    )
    double_counted = (Decimal("1000") * Decimal("3") + Decimal("200") * Decimal("0.30")) / Decimal("1000000")
    assert estimate.input_cost != double_counted


def test_cached_tokens_cannot_exceed_input_tokens():
    with pytest.raises(PricingError):
        estimate_request_cost(make_model(), input_tokens=10, cached_input_tokens=11)
    with pytest.raises(PricingError):
        estimate_request_cost(make_model(), input_tokens=10, cached_input_tokens=6, cache_write_tokens=5)


def test_missing_cached_price_is_an_error_when_cached_tokens_are_used():
    pricing = make_model(cached_input_price_per_million=None)
    with pytest.raises(PricingError):
        estimate_request_cost(pricing, input_tokens=10, cached_input_tokens=2)


def test_rejects_bools_and_negative_counts():
    pricing = make_model()
    with pytest.raises(PricingError):
        estimate_request_cost(pricing, True, 0)
    with pytest.raises(PricingError):
        estimate_request_cost(pricing, -1, 0)
    with pytest.raises(PricingError):
        estimate_request_cost(pricing, 1, 0, requests_per_day=-3)


def test_volume_uses_the_monthly_count_the_user_supplied():
    pricing = make_model(input_price_per_million=Decimal("2"), output_price_per_million=Decimal("0"))
    estimate = estimate_request_cost(
        pricing,
        input_tokens=1_000_000,
        output_tokens=0,
        requests_per_day=2,
        requests_per_month=10,
    )
    assert estimate.per_request_cost == Decimal("2")
    assert estimate.daily_cost == Decimal("4")
    assert estimate.monthly_cost == Decimal("20")
    assert estimate.monthly_cost != estimate.daily_cost * 30
    explanation = explain_cost(estimate)
    assert "does not assume 30 days" in explanation
    assert "estimate" in explanation.lower()


def test_zero_request_volume_is_not_described_as_a_free_model():
    estimate = estimate_request_cost(make_model(), input_tokens=10, requests_per_day=0)
    assert estimate.daily_cost == Decimal("0")
    assert any("not because the model is free" in note for note in estimate.notes)


def test_unpriced_model_is_not_treated_as_free():
    pricing = make_model(
        pricing_status=PricingStatus.UNPRICED,
        input_price_per_million=None,
        output_price_per_million=None,
        cached_input_price_per_million=None,
        cache_write_price_per_million=None,
        pricing_source_url=None,
        date_last_verified=None,
        price_tier="not_configured",
    )
    with pytest.raises(PricingError):
        estimate_request_cost(pricing, input_tokens=10)


def test_user_rates_are_labeled_and_do_not_mutate_the_snapshot():
    snapshot = make_model()
    edited = replace_rates(
        snapshot,
        Decimal("9"),
        Decimal("11"),
        None,
        None,
        entered_on=date(2026, 10, 11),
    )
    assert snapshot.input_price_per_million == Decimal("2")
    assert edited.pricing_status == PricingStatus.USER_PROVIDED
    estimate = estimate_request_cost(edited, input_tokens=1_000_000)
    assert estimate.rate_label == "user-provided"
    assert estimate.input_cost == Decimal("9")
    assert "user-provided" in explain_cost(estimate)


def test_parse_price_rejects_invalid_money():
    assert parse_price("0.075") == Decimal("0.075")
    assert parse_price("1e-3") == Decimal("0.001")
    for bad in ("", "0.1.2", "NaN", "Infinity", "-1", "1,000", "$0.10"):
        with pytest.raises(PricingError):
            parse_price(bad)


def test_pricing_file_rejects_floats_missing_files_and_duplicates(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigurationError):
        ModelRegistry.load(missing)

    floated = tmp_path / "float.json"
    floated.write_text(
        """
        {
          "schema_version": 1,
          "disclaimer": "This disclaimer is long enough to pass the minimum length check.",
          "verified_on": "2026-10-11",
          "models": [{
            "provider": "test",
            "model_id": "m",
            "display_name": "M",
            "currency": "USD",
            "input_price_per_million": 0.15,
            "output_price_per_million": "1",
            "pricing_status": "snapshot",
            "price_tier": "standard",
            "tokenizer_backend": "unavailable",
            "notes": "bad float"
          }]
        }
        """,
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="JSON float"):
        ModelRegistry.load(floated)

    duplicate = tmp_path / "dup.json"
    duplicate.write_text(
        """
        {
          "schema_version": 1,
          "disclaimer": "This disclaimer is long enough to pass the minimum length check.",
          "verified_on": "2026-10-11",
          "models": [
            {
              "provider": "test", "model_id": "same", "display_name": "A", "currency": "USD",
              "input_price_per_million": "1", "output_price_per_million": "2",
              "pricing_source_url": "https://example.com/a", "date_last_verified": "2026-10-11",
              "pricing_status": "snapshot", "price_tier": "standard",
              "tokenizer_backend": "unavailable", "notes": "first"
            },
            {
              "provider": "test", "model_id": "same", "display_name": "B", "currency": "USD",
              "input_price_per_million": "1", "output_price_per_million": "2",
              "pricing_source_url": "https://example.com/a", "date_last_verified": "2026-10-11",
              "pricing_status": "snapshot", "price_tier": "standard",
              "tokenizer_backend": "unavailable", "notes": "second"
            }
          ]
        }
        """,
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Duplicate"):
        ModelRegistry.load(duplicate)


def test_snapshot_requires_source_and_date():
    with pytest.raises(Exception):
        make_model(pricing_source_url=None, date_last_verified=None)


def test_shipped_catalog_loads_and_round_trips_as_strings():
    registry = ModelRegistry.load(DEFAULT_PRICING_PATH)
    assert "not an invoice" in registry.disclaimer
    assert registry.verified_on == "2026-10-11"
    mini = registry.get("gpt-4o-mini")
    assert mini.input_price_per_million == Decimal("0.15")
    assert mini.output_price_per_million == Decimal("0.60")
    assert mini.cached_input_price_per_million == Decimal("0.075")
    assert mini.pricing_source_url.startswith("https://")
    claude = registry.get("claude-sonnet-4-6")
    assert claude.tokenizer_backend == TokenizerBackend.UNAVAILABLE
    payload = registry_to_json_dict(registry)
    assert payload["models"][0]["input_price_per_million"].__class__ is str
    reloaded = ModelRegistry.from_models(
        [make_model()],
    )
    encoded = registry_to_json_dict(reloaded)
    assert encoded["models"][0]["input_price_per_million"] == "2"


def test_stale_pricing_reminder_is_not_a_claim_that_the_price_changed():
    assert is_pricing_stale("2020-01-01", today=date(2026, 10, 11)) is True
    assert is_pricing_stale("2026-10-11", today=date(2026, 10, 11)) is False
    assert is_pricing_stale(None, today=date(2026, 10, 11)) is False


def test_model_comparison_keeps_separate_token_counts():
    char_model = make_model(
        model_id="chars",
        input_price_per_million=Decimal("2"),
        output_price_per_million=Decimal("0"),
        currency="USD",
    )
    byte_model = make_model(
        model_id="bytes",
        input_price_per_million=Decimal("8"),
        output_price_per_million=Decimal("0"),
        currency="EUR",
        tokenizer_encoding="bytes",
    )

    def resolve(model_id, configured):
        encoding = ByteEncoding() if model_id == "bytes" else FakeEncoding()
        return encoding, encoding.name, []

    registry = registry_of(char_model, byte_model)
    service = TokenizerService(registry, resolve_tiktoken=resolve)
    report = compare_models("你好", ["chars", "bytes"], registry, service, expected_output_tokens=0)
    counts = {row.model_id: row.token_count for row in report.rows}
    assert counts["chars"] == 2
    assert counts["bytes"] == len("你好".encode("utf-8"))
    assert counts["chars"] != counts["bytes"]
    costs = {row.model_id: row.per_request_cost for row in report.rows}
    assert costs["chars"] == Decimal(2) * Decimal("2") / Decimal("1000000")
    assert costs["bytes"] == Decimal(counts["bytes"]) * Decimal("8") / Decimal("1000000")
    assert any("Currencies differ" in warning for warning in report.warnings)
    assert any("Token counts differ" in warning for warning in report.warnings)
    assert any("same expected output token count" in warning for warning in report.warnings)


def test_comparison_does_not_price_an_unavailable_tokenizer_from_another_model():
    priced = make_model(model_id="priced")
    unavailable = make_model(
        model_id="no-local",
        tokenizer_backend=TokenizerBackend.UNAVAILABLE,
        tokenizer_encoding=None,
        notes="No local tokenizer.",
    )
    registry = registry_of(priced, unavailable)
    service = TokenizerService(registry, resolve_tiktoken=lambda model_id, configured: (FakeEncoding(), "fake", []))
    report = compare_models("hello", ["priced", "no-local"], registry, service)
    by_id = {row.model_id: row for row in report.rows}
    assert by_id["priced"].token_count == 5
    assert by_id["no-local"].token_count is None
    assert by_id["no-local"].per_request_cost is None
    assert by_id["no-local"].token_count != by_id["priced"].token_count


def test_same_count_table_tells_the_caller_it_did_not_retokenize():
    registry = registry_of(make_model(model_id="a"), make_model(model_id="b", input_price_per_million=Decimal("4")))
    rows = same_count_price_table(1_000_000, 0, registry, model_ids=["a", "b"])
    assert rows[0]["per_request_cost"] == Decimal("2")
    assert rows[1]["per_request_cost"] == Decimal("4")
    assert all("does not re-tokenize" in row["note"] for row in rows)


def test_currency_format_keeps_cents_and_tiny_fractions():
    assert format_money(Decimal("2.5")) == "2.50"
    assert format_money(Decimal("0")) == "0.00"
    assert format_money(Decimal("0.000000075")) == "0.000000075"
