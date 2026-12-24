"""Small dashboard helpers. Numbers still come from the calculation modules."""

from __future__ import annotations

from decimal import Decimal

import streamlit as st

from src.model_registry import ModelRegistry, is_pricing_stale
from src.project_paths import DEFAULT_PRICING_PATH, load_environment
from src.schemas import ModelPricing, PricingStatus
from src.tokenizer_service import TokenizerService, loading_side_effect_note

load_environment()


@st.cache_resource
def get_services() -> tuple[ModelRegistry, TokenizerService]:
    registry = ModelRegistry.load(DEFAULT_PRICING_PATH)
    return registry, TokenizerService(registry)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
        div[data-testid="stMetric"] {
            background: #f4f7f7;
            border: 1px solid #d5e0e0;
            border-radius: 8px;
            padding: 0.45rem 0.7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    inject_style()
    st.title(title)
    st.caption(subtitle)
    st.sidebar.markdown("**LLM Token Cost Analyzer**")
    st.sidebar.caption(
        "Every cost on this screen is an estimate. "
        "A local token count is not the usage field on a provider invoice."
    )


def select_model(registry: ModelRegistry, key: str) -> ModelPricing:
    models = registry.list_models()
    labels = [f"{model.display_name}  ·  {model.model_id}" for model in models]
    choice = st.selectbox("Model", labels, key=key)
    return models[labels.index(choice)]


def show_model_provenance(model: ModelPricing) -> None:
    if model.pricing_status == PricingStatus.UNPRICED:
        st.warning("This model has no configured price. Type a rate on the Cost Calculator page, or edit the pricing file.")
    elif model.pricing_status == PricingStatus.SNAPSHOT:
        st.info(
            f"Snapshot price recorded {model.date_last_verified} from {model.pricing_source_url}. "
            "This is not a live feed. Tier: "
            f"{model.price_tier}."
        )
    if model.date_last_verified and is_pricing_stale(model.date_last_verified):
        st.warning(
            f"The recorded check date {model.date_last_verified} is older than the reminder window. "
            "Re-read the provider page. The date being old does not by itself prove the price changed."
        )
    st.caption(loading_side_effect_note(model))
    with st.expander("Pricing notes"):
        st.write(model.notes)


def money_or_blank(amount: Decimal | None, currency: str) -> str:
    if amount is None:
        return "—"
    from src.cost_calculator import format_money

    return f"{format_money(amount)} {currency}"
