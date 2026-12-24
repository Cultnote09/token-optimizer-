from decimal import Decimal

import pandas as pd
import streamlit as st

from src.charts import bar_chart
from src.cost_calculator import estimate_request_cost, explain_cost, parse_price
from src.model_comparison import same_count_price_table
from src.model_registry import replace_rates
from src.schemas import PricingError, PricingStatus
from src.ui.common import get_services, page_header, select_model, show_model_provenance


def render_cost() -> None:
    page_header(
        "Cost Calculator",
        "Price token counts you type. Edited rates are labeled user-provided.",
    )
    registry, _tokenizer = get_services()
    model = select_model(registry, "cost_model")
    show_model_provenance(model)
    left, right = st.columns(2)
    with left:
        input_tokens = st.number_input("Input tokens", min_value=0, value=1000, step=1)
        output_tokens = st.number_input("Expected output tokens", min_value=0, value=0, step=1)
        cached_tokens = st.number_input("Cached input tokens", min_value=0, value=0, step=1)
        write_tokens = st.number_input("Cache-write tokens", min_value=0, value=0, step=1)
    with right:
        input_rate = st.text_input(
            "Input price per million tokens",
            _show_price(model.input_price_per_million),
            key=f"in_rate_{model.model_id}",
        )
        output_rate = st.text_input(
            "Output price per million tokens",
            _show_price(model.output_price_per_million),
            key=f"out_rate_{model.model_id}",
        )
        cached_rate = st.text_input(
            "Cached-input price per million (blank if unused)",
            _show_price(model.cached_input_price_per_million),
            key=f"cache_rate_{model.model_id}",
        )
        write_rate = st.text_input(
            "Cache-write price per million (blank if unused)",
            _show_price(model.cache_write_price_per_million),
            key=f"write_rate_{model.model_id}",
        )
    daily = st.number_input("Expected requests per day", min_value=0, value=0, step=1)
    monthly = st.number_input("Expected requests per month", min_value=0, value=0, step=1)
    st.caption("Monthly requests are the number in that box. The app does not multiply the daily count by 30.")
    providers = ["All providers", *registry.providers()]
    provider = st.selectbox("Compare prices for", providers)
    if st.button("Calculate estimate", type="primary"):
        st.session_state["cost_ran"] = True
    if st.session_state.get("cost_ran"):
        _calculate(
            registry,
            model,
            int(input_tokens),
            int(output_tokens),
            int(cached_tokens),
            int(write_tokens),
            input_rate,
            output_rate,
            cached_rate,
            write_rate,
            int(daily),
            int(monthly),
            None if provider == "All providers" else provider,
        )


def _calculate(
    registry,
    model,
    input_tokens,
    output_tokens,
    cached_tokens,
    write_tokens,
    input_rate,
    output_rate,
    cached_rate,
    write_rate,
    daily,
    monthly,
    provider,
) -> None:
    try:
        pricing = _pricing_for_request(model, input_rate, output_rate, cached_rate, write_rate)
        estimate = estimate_request_cost(
            pricing,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
            cache_write_tokens=write_tokens,
            requests_per_day=daily,
            requests_per_month=monthly,
        )
    except PricingError as exc:
        st.error(str(exc))
        return
    if pricing.pricing_status == PricingStatus.USER_PROVIDED:
        st.warning("The rates used below are user-provided. They replace the snapshot for this calculation only.")
    st.text(explain_cost(estimate))
    cols = st.columns(4)
    cols[0].metric("Input cost", f"{estimate.input_cost} {estimate.currency}")
    cols[1].metric("Output cost", f"{estimate.output_cost} {estimate.currency}")
    cols[2].metric("Cost per request", f"{estimate.per_request_cost} {estimate.currency}")
    cols[3].metric("Monthly estimate", "—" if estimate.monthly_cost is None else f"{estimate.monthly_cost} {estimate.currency}")
    st.subheader("Same token counts, other models")
    st.caption(
        "This table reuses the input and output counts you typed. "
        "It does not re-tokenize a prompt. Different models can split the same text into different counts. "
        "Use Model Comparison for that."
    )
    model_ids = [item.model_id for item in registry.list_models(provider)]
    rows = same_count_price_table(
        input_tokens,
        output_tokens,
        registry,
        requests_per_month=monthly,
        model_ids=model_ids,
    )
    table = pd.DataFrame(rows)
    for column in ("per_request_cost", "monthly_cost"):
        if column in table.columns:
            table[column] = table[column].map(lambda value: "" if value is None else format(value, "f"))
    st.dataframe(table, width="stretch")
    priced = [row for row in rows if row["per_request_cost"] is not None]
    if priced:
        figure = bar_chart(
            [row["model_id"] for row in priced],
            [float(row["per_request_cost"]) for row in priced],
            "Estimated request cost using the same token counts",
            f"Estimated {priced[0]['currency']} per request",
        )
        st.plotly_chart(figure, width="stretch")
        if len({row["currency"] for row in priced}) > 1:
            st.warning("Currencies differ. The chart does not convert them, so do not add the bars together.")


def _pricing_for_request(model, input_rate, output_rate, cached_rate, write_rate):
    parsed_input = parse_price(input_rate) if input_rate.strip() else None
    parsed_output = parse_price(output_rate) if output_rate.strip() else None
    parsed_cached = parse_price(cached_rate) if cached_rate.strip() else None
    parsed_write = parse_price(write_rate) if write_rate.strip() else None
    if parsed_input is None or parsed_output is None:
        raise PricingError("Enter both an input price and an output price. An empty rate is not treated as zero.")
    unchanged = (
        parsed_input == model.input_price_per_million
        and parsed_output == model.output_price_per_million
        and parsed_cached == model.cached_input_price_per_million
        and parsed_write == model.cache_write_price_per_million
    )
    if unchanged and model.pricing_status != PricingStatus.UNPRICED:
        return model
    return replace_rates(model, parsed_input, parsed_output, parsed_cached, parsed_write)


def _show_price(value: Decimal | None) -> str:
    if value is None:
        return ""
    return format(value, "f")
