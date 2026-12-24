import pandas as pd
import streamlit as st

from src.charts import bar_chart, histogram, pie_chart
from src.project_paths import FIGURES_DIR
from src.prompt_decomposer import SECTION_ORDER, attribute_prompt
from src.ui.common import get_services, page_header, select_model, show_model_provenance


def render_breakdown() -> None:
    page_header(
        "Token Breakdown",
        "Section counts only exist where you mark the sections. An unmarked paste stays one block.",
    )
    registry, tokenizer = get_services()
    model = select_model(registry, "breakdown_model")
    show_model_provenance(model)
    mode = st.radio(
        "How is the prompt split?",
        ["One pasted prompt", "I will fill in sections"],
        horizontal=True,
    )
    sections = None
    text = None
    if mode == "One pasted prompt":
        text = st.text_area(
            "Prompt",
            height=240,
            placeholder="Optional headings: ## System instructions, ## User task, ## Conversation history, ## Retrieved context, ## Tool output, ## Examples",
        )
    else:
        st.caption("Leave a box blank to omit that section. Blank does not mean the app guessed it.")
        sections = {}
        for name in SECTION_ORDER:
            if name == "unstructured_text":
                continue
            value = st.text_area(name.replace("_", " "), key=f"section_{name}", height=80)
            if value.strip():
                sections[name] = value
    if st.button("Count sections", type="primary"):
        st.session_state["breakdown_ran"] = True
    if st.session_state.get("breakdown_ran"):
        try:
            attribution = attribute_prompt(
                text,
                model.model_id,
                tokenizer,
                sections if mode != "One pasted prompt" else None,
            )
        except (TypeError, ValueError) as exc:
            st.error(str(exc))
            return
        st.info(attribution.limitation)
        st.caption(f"Split mode: {attribution.mode}")
        table = pd.DataFrame(
            [
                {
                    "section": section.name,
                    "tokens": section.token_count,
                    "tokenizer": section.tokenizer_id,
                    "method": section.measurement_method.value,
                    "assurance": section.assurance_label,
                    "error": section.error_message or "",
                }
                for section in attribution.sections
            ]
        )
        st.dataframe(table, width="stretch")
        st.write(f"Arithmetic sum of section counts: {attribution.arithmetic_sum}")
        if attribution.whole_text_tokens is not None:
            st.write(f"Plain-text count of the whole paste: {attribution.whole_text_tokens}")
        counted = [section for section in attribution.sections if section.token_count]
        if counted:
            labels = [section.name for section in counted]
            values = [section.token_count for section in counted]
            bar = bar_chart(labels, values, "Tokens per supplied section", "Tokens")
            pie = pie_chart(labels, values, "Share of the section sum, not of a provider bill")
            st.plotly_chart(bar, width="stretch")
            st.plotly_chart(pie, width="stretch")
            if st.button("Save section chart HTML"):
                FIGURES_DIR.mkdir(parents=True, exist_ok=True)
                path = FIGURES_DIR / "section_tokens.html"
                bar.write_html(path)
                st.success(f"Saved {path}")
        else:
            st.caption("No positive section counts to chart.")
    _dataset_charts()


def _dataset_charts() -> None:
    frame = st.session_state.get("dataset_frame")
    if frame is None:
        st.subheader("Dataset charts")
        st.caption("Run Dataset Analysis first. Charts on this page are computed from that result, not from sample numbers.")
        return
    st.subheader(f"Dataset charts · {st.session_state.get('dataset_label', 'last run')}")
    measured = frame[frame["token_count"].notna()]
    if measured.empty:
        st.caption("The last run has no successful token counts.")
        return
    counts = [float(value) for value in measured["token_count"].tolist()]
    st.plotly_chart(
        histogram(counts, "Prompt-length distribution from the last run", "Token count for the selected tokenizer"),
        width="stretch",
    )
    if "category" in measured.columns and measured["category"].astype(str).str.strip().ne("").any():
        grouped = measured.groupby(measured["category"].astype(str))["token_count"].sum().sort_values(ascending=False)
        st.plotly_chart(
            bar_chart(list(grouped.index), [float(value) for value in grouped.tolist()], "Token sum by category", "Tokens"),
            width="stretch",
        )
    largest = measured.sort_values("token_count", ascending=False).head(10)
    st.markdown("**Largest prompts in this run**")
    st.dataframe(
        largest[["source_row", "prompt_preview", "token_count", "category"]],
        width="stretch",
    )
    if "redundancy_flag" in measured.columns:
        redundant = int(measured["redundancy_flag"].map(bool).sum())
        st.write(
            f"Prompts with at least one measurable redundancy finding: {redundant} of {len(measured)} counted rows."
        )
