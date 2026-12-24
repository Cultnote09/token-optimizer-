import streamlit as st

from src.ui.common import page_header


def render_home() -> None:
    page_header(
        "LLM Token Cost Analyzer",
        "Measure a prompt with a real tokenizer, then estimate what that request might cost.",
    )
    st.markdown(
        """
        This app measures prompts and can also shorten them.
        The Prompt Analyzer removes filler phrases, repeated lines, and extra blank lines,
        then recounts both versions. An optional LLM rewrite runs only when you set a key in `.env`.
        Savings stay estimates until the enhanced prompt is tested.

        ### What an estimate is

        A provider bills the usage it reports after the call. This app does not make that call.
        The numbers here are computed locally from a tokenizer and a price snapshot in
        `configs/model_pricing.json`. If a tokenizer is missing, the app leaves the count blank.
        It does not turn character length into a fake token count.

        ### Pages

        - **Prompt Analyzer** — paste one prompt, count tokens, estimate one request, list findings.
        - **Cost Calculator** — type token counts and rates, including rates you supply yourself.
        - **Token Breakdown** — count sections you marked, and chart a dataset if you have already analyzed one.
        - **Model Comparison** — tokenize the same text with each selected model. Counts are not reused.
        - **Dataset Analysis** — upload a CSV or generate synthetic prompts, then export the results.

        ### Before you trust a price

        Open the model's source link and check the date on the snapshot.
        Long-context tiers, batch discounts, regional uplifts, images, and thinking tokens
        are only included when the pricing notes say so, and only if you put those tokens
        in the boxes yourself.
        """
    )
    st.subheader("How a request is priced")
    st.code(
        "uncached = input_tokens - cached_input_tokens - cache_write_tokens\n"
        "cost = (uncached * input_price\n"
        "        + cached_input_tokens * cached_price\n"
        "        + cache_write_tokens * cache_write_price\n"
        "        + output_tokens * output_price) / 1_000_000",
        language="text",
    )
    st.caption(
        "Cached tokens and cache-write tokens are parts of the input count. "
        "They are not added on top of it."
    )
