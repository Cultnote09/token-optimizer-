"""Estimate request cost from token counts and a pricing record.

The basic text-only formula, with cached and cache-write tokens kept as
separate parts of the input rather than added on top of it:

    uncached = input_tokens - cached_input_tokens - cache_write_tokens
    cost = (uncached * input_price
            + cached_input_tokens * cached_price
            + cache_write_tokens * cache_write_price
            + output_tokens * output_price) / 1_000_000

All three input buckets are parts of input_tokens. Using the full input count
at the uncached rate and then adding the cached count again would bill those
tokens twice.

Decimal is used because currency rates such as 0.15 and 0.075 are not exact
in binary floating point. The result is always an estimate. It is not the
amount on a provider invoice.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from src.schemas import CostEstimate, ModelPricing, PricingError, PricingStatus

MILLION = Decimal("1000000")


def parse_price(text: str) -> Decimal:
    """Parse a rate the user typed. Reject blanks, NaN, infinity, and negative numbers."""

    cleaned = text.strip().replace("_", "")
    if not cleaned or "," in cleaned:
        raise PricingError("Enter a price as a plain number such as 0.15, without currency symbols or commas.")
    try:
        value = Decimal(cleaned)
    except InvalidOperation as exc:
        raise PricingError(f"Could not read {text!r} as a price.") from exc
    if not value.is_finite() or value < 0:
        raise PricingError("A price must be a finite number greater than or equal to zero.")
    return value


def format_money(amount: Decimal) -> str:
    """Show a Decimal without binary float noise, keeping at least two currency places."""

    text = format(amount, "f")
    if "." in text:
        whole, fraction = text.split(".", 1)
        fraction = fraction.rstrip("0")
        if len(fraction) < 2:
            fraction = fraction.ljust(2, "0")
        return f"{whole}.{fraction}"
    return f"{text}.00"


def estimate_request_cost(
    pricing: ModelPricing,
    input_tokens: int,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    requests_per_day: int | None = None,
    requests_per_month: int | None = None,
) -> CostEstimate:
    """Estimate one request, plus daily and monthly totals if the user supplied volumes.

    requests_per_month is whatever the user typed. It is not computed as
    requests_per_day times 30.
    """

    input_tokens = _token_count("input_tokens", input_tokens)
    output_tokens = _token_count("output_tokens", output_tokens)
    cached_input_tokens = _token_count("cached_input_tokens", cached_input_tokens)
    cache_write_tokens = _token_count("cache_write_tokens", cache_write_tokens)
    requests_per_day = _optional_count("requests_per_day", requests_per_day)
    requests_per_month = _optional_count("requests_per_month", requests_per_month)

    if cached_input_tokens + cache_write_tokens > input_tokens:
        raise PricingError(
            "Cached input tokens and cache-write tokens are parts of the input token count. "
            f"Their sum ({cached_input_tokens + cache_write_tokens}) cannot exceed input_tokens ({input_tokens})."
        )
    if pricing.pricing_status == PricingStatus.UNPRICED or pricing.input_price_per_million is None:
        raise PricingError(
            f"{pricing.model_id} has no input price. Enter a rate manually or choose a priced model. "
            "A missing rate is not treated as zero."
        )
    if pricing.output_price_per_million is None:
        raise PricingError(f"{pricing.model_id} has no output price.")
    if cached_input_tokens > 0 and pricing.cached_input_price_per_million is None:
        raise PricingError(
            f"{pricing.model_id} has cached input tokens but no cached-input price. "
            "Enter that rate, or set cached tokens to 0."
        )
    if cache_write_tokens > 0 and pricing.cache_write_price_per_million is None:
        raise PricingError(
            f"{pricing.model_id} has cache-write tokens but no cache-write price. "
            "That rate is often different from the cached-read rate."
        )

    uncached_tokens = input_tokens - cached_input_tokens - cache_write_tokens
    uncached_cost = _line_cost(uncached_tokens, pricing.input_price_per_million)
    cached_cost = _line_cost(cached_input_tokens, pricing.cached_input_price_per_million or Decimal("0"))
    write_cost = _line_cost(cache_write_tokens, pricing.cache_write_price_per_million or Decimal("0"))
    output_cost = _line_cost(output_tokens, pricing.output_price_per_million)
    per_request = uncached_cost + cached_cost + write_cost + output_cost
    daily = None if requests_per_day is None else per_request * Decimal(requests_per_day)
    monthly = None if requests_per_month is None else per_request * Decimal(requests_per_month)

    notes = [
        "Estimated from the token counts and rates passed to this function. Not a provider invoice.",
        pricing.notes,
    ]
    if requests_per_day == 0:
        notes.append(
            "Daily cost is 0 because requests per day is 0, not because the model is free."
        )
    if requests_per_month == 0:
        notes.append(
            "Monthly cost is 0 because requests per month is 0, not because the model is free."
        )
    return CostEstimate(
        model_id=pricing.model_id,
        provider=pricing.provider,
        currency=pricing.currency,
        rate_label=_rate_label(pricing),
        pricing_status=pricing.pricing_status,
        pricing_source_url=pricing.pricing_source_url,
        date_last_verified=pricing.date_last_verified,
        price_tier=pricing.price_tier,
        input_price_per_million=pricing.input_price_per_million,
        output_price_per_million=pricing.output_price_per_million,
        cached_input_price_per_million=pricing.cached_input_price_per_million,
        cache_write_price_per_million=pricing.cache_write_price_per_million,
        input_tokens=input_tokens,
        uncached_input_tokens=uncached_tokens,
        cached_input_tokens=cached_input_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        uncached_input_cost=uncached_cost,
        cached_input_cost=cached_cost,
        cache_write_cost=write_cost,
        input_cost=uncached_cost + cached_cost + write_cost,
        output_cost=output_cost,
        per_request_cost=per_request,
        requests_per_day=requests_per_day,
        requests_per_month=requests_per_month,
        daily_cost=daily,
        monthly_cost=monthly,
        notes=notes,
    )


def explain_cost(estimate: CostEstimate) -> str:
    """One explanation shared by the dashboard and the copyable report."""

    lines = [
        "This is an estimate, not a provider-reported cost and not an invoice.",
        (
            f"Uncached input: {estimate.uncached_input_tokens} tokens x "
            f"{format_money(estimate.input_price_per_million)} {estimate.currency} per 1,000,000 "
            f"= {format_money(estimate.uncached_input_cost)} {estimate.currency}."
        ),
    ]
    if estimate.cached_input_tokens:
        cached_price = estimate.cached_input_price_per_million or Decimal("0")
        lines.append(
            f"Cached input: {estimate.cached_input_tokens} tokens x "
            f"{format_money(cached_price)} {estimate.currency} per 1,000,000 "
            f"= {format_money(estimate.cached_input_cost)} {estimate.currency}."
        )
    if estimate.cache_write_tokens:
        write_price = estimate.cache_write_price_per_million or Decimal("0")
        lines.append(
            f"Cache writes: {estimate.cache_write_tokens} tokens x "
            f"{format_money(write_price)} {estimate.currency} per 1,000,000 "
            f"= {format_money(estimate.cache_write_cost)} {estimate.currency}."
        )
    lines.append(
        f"Output: {estimate.output_tokens} tokens x "
        f"{format_money(estimate.output_price_per_million)} {estimate.currency} per 1,000,000 "
        f"= {format_money(estimate.output_cost)} {estimate.currency}."
    )
    lines.append(
        f"Estimated cost per request: {format_money(estimate.per_request_cost)} {estimate.currency}."
    )
    lines.append(f"Rates: {estimate.rate_label}.")
    if estimate.pricing_source_url:
        lines.append(
            f"Source: {estimate.pricing_source_url} (recorded check date {estimate.date_last_verified})."
        )
    if estimate.requests_per_day is None:
        lines.append("No daily volume was provided.")
    else:
        lines.append(
            f"Daily estimate: {format_money(estimate.daily_cost or Decimal('0'))} {estimate.currency} "
            f"for {estimate.requests_per_day} requests."
        )
    if estimate.requests_per_month is None:
        lines.append("No monthly volume was provided. The month is not assumed to be 30 times the daily count.")
    else:
        lines.append(
            f"Monthly estimate: {format_money(estimate.monthly_cost or Decimal('0'))} {estimate.currency} "
            f"for {estimate.requests_per_month} requests. "
            "This uses the monthly request count you supplied. It does not assume 30 days."
        )
    if estimate.output_tokens == 0:
        lines.append(
            "Output cost is 0 because expected output tokens is 0. "
            "The app cannot know the completion until the provider returns it."
        )
    return "\n".join(lines)


def _line_cost(tokens: int, price_per_million: Decimal) -> Decimal:
    return (Decimal(tokens) * price_per_million) / MILLION


def _rate_label(pricing: ModelPricing) -> str:
    if pricing.pricing_status == PricingStatus.USER_PROVIDED:
        return "user-provided"
    if pricing.pricing_status == PricingStatus.SNAPSHOT:
        return (
            f"config snapshot last recorded {pricing.date_last_verified} "
            f"(tier: {pricing.price_tier}; not a live price)"
        )
    return "unpriced"


def _token_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PricingError(f"{name} must be a non-negative integer.")
    if value < 0:
        raise PricingError(f"{name} cannot be negative.")
    return value


def _optional_count(name: str, value: object) -> int | None:
    if value is None:
        return None
    return _token_count(name, value)
