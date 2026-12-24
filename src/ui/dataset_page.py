import pandas as pd
import streamlit as st

from src.batch_processor import ValidationError, process_dataframe, validate_csv_upload
from src.charts import bar_chart, histogram
from src.dataset_generator import DEFAULT_SEED, generate_dataset
from src.project_paths import FIGURES_DIR
from src.ui.common import get_services, money_or_blank, page_header, select_model, show_model_provenance


def render_dataset() -> None:
    page_header(
        "Dataset Analysis",
        "CSV uploads and synthetic prompts are processed locally. Prompts are not sent to a provider.",
    )
    registry, tokenizer = get_services()
    model = select_model(registry, "dataset_model")
    show_model_provenance(model)
    source = st.radio("Source", ["Upload a CSV", "Generate synthetic prompts"], horizontal=True)
    output_tokens = st.number_input("Expected output tokens for every row", min_value=0, value=0, step=1)
    if source == "Upload a CSV":
        upload = st.file_uploader("CSV file", type=["csv"])
        if upload is None:
            st.caption("Choose a UTF-8 CSV. The app will ask which column holds the prompt text.")
            return
        try:
            frame = validate_csv_upload(upload.getvalue(), upload.name)
        except ValidationError as exc:
            st.error(str(exc))
            return
        column = st.selectbox("Prompt column", list(frame.columns))
        output_column = st.selectbox(
            "Output-token column",
            ["(use the number above for every row)", *list(frame.columns)],
        )
        st.caption(f"{len(frame)} data rows. Files stay in this session.")
        if st.button("Analyze CSV", type="primary"):
            _run_frame(
                frame,
                column,
                None if output_column.startswith("(use") else output_column,
                model,
                registry,
                tokenizer,
                int(output_tokens),
                upload.name,
            )
        _show_stored()
        return
    count = st.slider("Synthetic prompts", min_value=8, max_value=3000, value=320, step=8)
    st.caption(
        f"Generated with seed {DEFAULT_SEED}. Every row is labeled synthetic. "
        "The generator does not invent costs; the chart uses the tokenizer and rate card."
    )
    if st.button("Analyze synthetic dataset", type="primary"):
        records = generate_dataset(int(count), seed=DEFAULT_SEED)
        frame = pd.DataFrame([record.model_dump() for record in records])
        _run_frame(frame, "text", None, model, registry, tokenizer, int(output_tokens), f"synthetic seed {DEFAULT_SEED}")
    _show_stored()


def _run_frame(frame, column, output_column, model, registry, tokenizer, output_tokens, label) -> None:
    try:
        with st.spinner("Counting locally..."):
            result = process_dataframe(
                frame,
                column,
                model.model_id,
                registry,
                tokenizer,
                output_tokens=output_tokens,
                output_tokens_column=output_column,
            )
    except ValidationError as exc:
        st.error(str(exc))
        return
    st.session_state["dataset_frame"] = result.frame
    st.session_state["dataset_label"] = label
    st.session_state["dataset_view"] = {
        "prompts_total": result.prompts_total,
        "prompts_failed": result.prompts_failed,
        "total_input_tokens": result.total_input_tokens,
        "total_estimated_cost": result.total_estimated_cost,
        "currency": result.currency or model.currency,
        "pricing_note": result.pricing_note,
        "high_token_note": result.high_token_note,
        "errors": result.errors,
        "csv": result.to_csv_bytes(),
    }


def _show_stored() -> None:
    view = st.session_state.get("dataset_view")
    frame = st.session_state.get("dataset_frame")
    if view is None or frame is None:
        return
    st.subheader(st.session_state.get("dataset_label", "Last run"))
    cols = st.columns(4)
    cols[0].metric("Rows", view["prompts_total"])
    cols[1].metric("Failed rows", view["prompts_failed"])
    cols[2].metric("Input tokens", view["total_input_tokens"])
    cols[3].metric(
        "Estimated input+output cost",
        money_or_blank(view["total_estimated_cost"], view["currency"]),
    )
    st.caption(view["pricing_note"])
    st.caption(view["high_token_note"])
    if view["errors"]:
        st.warning("Some rows failed. The rest were still processed.")
        st.dataframe(pd.DataFrame({"error": view["errors"][:20]}), width="stretch")
        if len(view["errors"]) > 20:
            st.caption(f"Showing 20 of {len(view['errors'])} row errors. The CSV contains every row.")
    measured = frame[frame["token_count"].notna()]
    if not measured.empty:
        length_chart = histogram(
            [float(value) for value in measured["token_count"].tolist()],
            "Token counts in this run",
            "Tokens",
        )
        st.plotly_chart(length_chart, width="stretch")
        if measured["category"].astype(str).str.strip().ne("").any():
            grouped = measured.groupby(measured["category"].astype(str))["token_count"].sum()
            st.plotly_chart(
                bar_chart(
                    list(grouped.index),
                    [float(value) for value in grouped.tolist()],
                    "Tokens by category",
                    "Tokens",
                ),
                width="stretch",
            )
        st.markdown("**Largest prompts**")
        st.dataframe(
            measured.sort_values("token_count", ascending=False).head(10)[
                ["source_row", "prompt_preview", "token_count", "redundancy_flag", "high_token_flag"]
            ],
            width="stretch",
        )
        redundant = int(measured["redundancy_flag"].map(bool).sum())
        st.write(f"Rows with measurable redundancy: {redundant}.")
    st.caption("The export contains prompt text. Do not publish it if the file was not synthetic.")
    st.download_button(
        "Download results CSV",
        data=view["csv"],
        file_name="token-analysis-results.csv",
        mime="text/csv",
    )
    if not measured.empty and st.button("Save histogram HTML"):
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = FIGURES_DIR / "prompt_length_histogram.html"
        histogram(
            [float(value) for value in measured["token_count"].tolist()],
            "Token counts in this run",
            "Tokens",
        ).write_html(path)
        st.success(f"Saved {path}")
