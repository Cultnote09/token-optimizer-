"""Compare models on one piece of text.

Each model is tokenized with its own tokenizer. A token count measured for
model A is never copied onto model B. Output length is the caller's assumption
and is applied uniformly, which the report says explicitly.
"""

from __future__ import annotations

from src.cost_calculator import estimate_request_cost
from src.model_registry import STALE_AFTER_DAYS, ModelRegistry, is_pricing_stale
from src.schemas import (
    ComparisonReport,
    ComparisonRow,
    MeasurementMethod,
    PricingError,
    PricingStatus,
)
from src.tokenizer_service import TokenizerService


def compare_models(
    text: str,
    model_ids: list[str],
    registry: ModelRegistry,
    tokenizer: TokenizerService,
    expected_output_tokens: int = 0,
    requests_per_month: int | None = None,
    manual_input_tokens: dict[str, int] | None = None,
    today=None,
) -> ComparisonReport:
    if not model_ids:
        raise ValueError("Select at least one model to compare.")
    manual_input_tokens = manual_input_tokens or {}
    rows: list[ComparisonRow] = []
    warnings = [
        "The same expected output token count was applied to every model. Real completions can differ in length.",
        "A local token count is not provider-reported usage.",
    ]
    for model_id in model_ids:
        rows.append(
            _one_row(
                text,
                model_id,
                registry,
                tokenizer,
                expected_output_tokens,
                requests_per_month,
                manual_input_tokens.get(model_id),
                today,
            )
        )
    currencies = {row.currency for row in rows if row.per_request_cost is not None}
    if len(currencies) > 1:
        warnings.append(
            "Currencies differ (" + ", ".join(sorted(currencies)) + "). Totals are not converted or added together."
        )
    counts = [row.token_count for row in rows if row.token_count is not None]
    if len(counts) >= 2:
        if len(set(counts)) == 1:
            warnings.append(
                "These token counts match for this text. Do not assume they match for every text."
            )
        else:
            warnings.append(
                "Token counts differ across the selected models. Price-only comparisons that reuse one count would be misleading here."
            )
    missing = [row.model_id for row in rows if row.token_count is None]
    if missing:
        warnings.append(
            "No local token count for: " + ", ".join(missing) + ". Their request cost was left blank."
        )
    return ComparisonReport(rows=rows, warnings=warnings)


def _one_row(
    text: str,
    model_id: str,
    registry: ModelRegistry,
    tokenizer: TokenizerService,
    expected_output_tokens: int,
    requests_per_month: int | None,
    manual_count: int | None,
    today,
) -> ComparisonRow:
    try:
        pricing = registry.get(model_id)
    except Exception as exc:
        return ComparisonRow(
            model_id=model_id,
            display_name=model_id,
            provider="unknown",
            currency="USD",
            token_count=None,
            measurement_method=MeasurementMethod.UNAVAILABLE,
            assurance_label="Not a token count. Character length and word length were not used as substitutes.",
            input_price_per_million=None,
            output_price_per_million=None,
            pricing_status=PricingStatus.UNPRICED,
            date_last_verified=None,
            pricing_is_stale=False,
            per_request_cost=None,
            monthly_cost=None,
            warnings=[str(exc)],
        )

    row_warnings: list[str] = []
    if pricing.pricing_status == PricingStatus.SNAPSHOT:
        row_warnings.append(
            f"Price is a snapshot recorded {pricing.date_last_verified}, not a live feed. Source: {pricing.pricing_source_url}"
        )
    if pricing.pricing_status == PricingStatus.UNPRICED:
        row_warnings.append("No price is configured. Enter a user-provided rate before reading a cost.")
    stale = is_pricing_stale(pricing.date_last_verified, today=today)
    if stale:
        row_warnings.append(
            f"The recorded check date {pricing.date_last_verified} is older than the {STALE_AFTER_DAYS}-day reminder. Re-read the provider page."
        )

    if manual_count is not None:
        token_count = manual_count
        method = MeasurementMethod.USER_SUPPLIED_COUNT
        assurance = "User-supplied token count. This app did not measure it."
        row_warnings.append("Input tokens for this row were typed by the user, not measured by this model's tokenizer.")
    else:
        counted = tokenizer.count_text(text, model_id)
        token_count = counted.token_count
        method = counted.measurement_method
        assurance = counted.assurance_label
        row_warnings.extend(counted.warnings)
        if counted.error_message:
            row_warnings.append(counted.error_message)

    per_request = None
    monthly = None
    if token_count is not None and pricing.pricing_status != PricingStatus.UNPRICED:
        try:
            estimate = estimate_request_cost(
                pricing,
                input_tokens=token_count,
                output_tokens=expected_output_tokens,
                requests_per_month=requests_per_month,
            )
            per_request = estimate.per_request_cost
            monthly = estimate.monthly_cost
        except PricingError as exc:
            row_warnings.append(str(exc))
    return ComparisonRow(
        model_id=pricing.model_id,
        display_name=pricing.display_name,
        provider=pricing.provider,
        currency=pricing.currency,
        token_count=token_count,
        measurement_method=method,
        assurance_label=assurance,
        input_price_per_million=pricing.input_price_per_million,
        output_price_per_million=pricing.output_price_per_million,
        pricing_status=pricing.pricing_status,
        date_last_verified=pricing.date_last_verified,
        pricing_is_stale=stale,
        per_request_cost=per_request,
        monthly_cost=monthly,
        warnings=row_warnings,
    )


def same_count_price_table(
    input_tokens: int,
    output_tokens: int,
    registry: ModelRegistry,
    requests_per_month: int | None = None,
    model_ids: list[str] | None = None,
) -> list[dict]:
    """Price one pair of token counts on many models.

    This is intentionally not a tokenizer comparison. Callers must say that
    the same counts were reused.
    """

    selected = registry.list_models() if model_ids is None else [registry.get(model_id) for model_id in model_ids]
    rows = []
    for pricing in selected:
        if pricing.input_price_per_million is None or pricing.output_price_per_million is None:
            rows.append(
                {
                    "model_id": pricing.model_id,
                    "display_name": pricing.display_name,
                    "provider": pricing.provider,
                    "currency": pricing.currency,
                    "per_request_cost": None,
                    "monthly_cost": None,
                    "rate_label": "unpriced",
                    "note": "No configured price.",
                }
            )
            continue
        estimate = estimate_request_cost(
            pricing,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            requests_per_month=requests_per_month,
        )
        rows.append(
            {
                "model_id": pricing.model_id,
                "display_name": pricing.display_name,
                "provider": pricing.provider,
                "currency": pricing.currency,
                "input_price_per_million": format(pricing.input_price_per_million, "f"),
                "output_price_per_million": format(pricing.output_price_per_million, "f"),
                "per_request_cost": estimate.per_request_cost,
                "monthly_cost": estimate.monthly_cost,
                "rate_label": estimate.rate_label,
                "note": "Same token counts used for every row. This does not re-tokenize the prompt.",
            }
        )
    return rows
