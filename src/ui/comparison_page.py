import pandas as pd
import streamlit as st

from src.charts import bar_chart
from src.cost_calculator import format_money
from src.model_comparison import compare_models
from src.ui.common import get_services, page_header


def render_comparison() -> None:
    page_header(
        "Model Comparison",
        "Each model is tokenized on its own. A count from one model is not copied onto another.",
    )
    registry, tokenizer = get_services()
    text = st.text_area("Prompt to compare", height=220, placeholder="Paste one prompt.")
    models = registry.list_models()
    labels = {f"{model.display_name} ({model.model_id})": model.model_id for model in models}
    selected_labels = st.multiselect(
        "Models",
        list(labels),
        default=list(labels)[:3],
    )
    output_tokens = st.number_input("Expected output tokens for every model", min_value=0, value=0, step=1)
    monthly = st.number_input("Requests per month", min_value=0, value=0, step=1)
    if st.button("Compare", type="primary"):
        st.session_state["comparison_ran"] = True
    if not st.session_state.get("comparison_ran"):
        return
    if not text.strip():
        st.warning("Paste a prompt first. An empty comparison would only show zeros or blanks.")
        return
    if not selected_labels:
        st.warning("Select at least one model.")
        return
    report = compare_models(
        text,
        [labels[label] for label in selected_labels],
        registry,
        tokenizer,
        expected_output_tokens=int(output_tokens),
        requests_per_month=int(monthly),
    )
    for warning in report.warnings:
        st.warning(warning)
    records = []
    for row in report.rows:
        records.append(
            {
                "model": row.display_name,
                "model_id": row.model_id,
                "provider": row.provider,
                "input_tokens": row.token_count,
                "method": None if row.measurement_method is None else row.measurement_method.value,
                "input_price_per_million": ""
                if row.input_price_per_million is None
                else format(row.input_price_per_million, "f"),
                "output_price_per_million": ""
                if row.output_price_per_million is None
                else format(row.output_price_per_million, "f"),
                "estimated_request_cost": ""
                if row.per_request_cost is None
                else format_money(row.per_request_cost),
                "estimated_monthly_cost": ""
                if row.monthly_cost is None
                else format_money(row.monthly_cost),
                "currency": row.currency,
                "price_status": row.pricing_status.value,
                "price_checked": row.date_last_verified or "",
                "stale_reminder": row.pricing_is_stale,
                "assurance": row.assurance_label,
            }
        )
        for note in row.warnings:
            st.caption(f"{row.model_id}: {note}")
    st.dataframe(pd.DataFrame(records), width="stretch")
    counted = [row for row in report.rows if row.token_count is not None]
    if counted:
        st.plotly_chart(
            bar_chart(
                [row.model_id for row in counted],
                [row.token_count for row in counted],
                "Plain-text tokens by each model's tokenizer",
                "Tokens",
            ),
            width="stretch",
        )
    priced = [row for row in report.rows if row.per_request_cost is not None]
    if priced:
        st.plotly_chart(
            bar_chart(
                [row.model_id for row in priced],
                [float(row.per_request_cost) for row in priced],
                "Estimated request cost from each model's own token count",
                "Estimated cost",
            ),
            width="stretch",
        )
        if len({row.currency for row in priced}) > 1:
            st.warning("Currencies differ, so the cost bars are not one comparable unit.")
