import streamlit as st

from src.cost_calculator import estimate_request_cost, explain_cost
from src.examples import EXAMPLES
from src.prompt_analyzer import analyze_prompt
from src.prompt_enhancer import RuleBasedPromptOptimizer, llm_available
from src.report import analysis_report
from src.schemas import OptimizationRequest, OptimizationResult, PricingError
from src.tokenizer_service import TokenizerService, documented_chat_overhead
from src.ui.common import get_services, money_or_blank, page_header, select_model, show_model_provenance


def render_analyzer() -> None:
    page_header(
        "Prompt Analyzer",
        "Plain-text token count, estimated request cost, and rule-based findings.",
    )
    registry, tokenizer = get_services()
    if "analyzer_example" not in st.session_state:
        st.session_state["analyzer_example"] = "(keep what I typed)"
    example_name = st.selectbox(
        "Load a synthetic example",
        ["(keep what I typed)", *EXAMPLES.keys()],
        key="analyzer_example_widget",
    )
    if example_name != st.session_state["analyzer_example"]:
        st.session_state["analyzer_example"] = example_name
        if example_name in EXAMPLES:
            st.session_state["analyzer_prompt"] = EXAMPLES[example_name]
            st.rerun()
    prompt = st.text_area(
        "Prompt",
        height=280,
        key="analyzer_prompt",
        placeholder="Paste a prompt. It stays on this machine.",
    )
    column_a, column_b = st.columns(2)
    with column_a:
        model = select_model(registry, "analyzer_model")
    with column_b:
        output_tokens = st.number_input("Expected output tokens (you supply this)", min_value=0, value=0, step=1)
    show_model_provenance(model)
    use_framing = False
    if documented_chat_overhead(model.model_id) is not None:
        use_framing = st.checkbox(
            "Also estimate OpenAI chat framing for one user message",
            help="Uses the public cookbook constants. This is still not the API usage field.",
        )
    if st.button("Count tokens", type="primary"):
        st.session_state["analyzer_ran"] = True
    if st.session_state.get("analyzer_ran"):
        _run(prompt, model, int(output_tokens), tokenizer, use_framing)


def _run(prompt: str, model, output_tokens: int, tokenizer: TokenizerService, use_framing: bool) -> None:
    counted = tokenizer.count_text(prompt or "", model.model_id)
    estimate = None
    if counted.success and counted.token_count is not None and model.input_price_per_million is not None:
        try:
            estimate = estimate_request_cost(
                model,
                input_tokens=counted.token_count,
                output_tokens=output_tokens,
            )
        except PricingError as exc:
            st.error(str(exc))
    elif counted.success and model.input_price_per_million is None:
        st.warning("Tokens were counted. Cost is blank because this model has no price.")
    if not counted.success:
        st.error(counted.error_message)
    analysis = analyze_prompt(prompt or "")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Input tokens", "—" if counted.token_count is None else counted.token_count)
    metric_cols[1].metric("Expected output tokens", output_tokens)
    metric_cols[2].metric(
        "Estimated input cost",
        money_or_blank(None if estimate is None else estimate.input_cost, model.currency),
    )
    metric_cols[3].metric(
        "Estimated request cost",
        money_or_blank(None if estimate is None else estimate.per_request_cost, model.currency),
    )
    st.markdown(f"**{counted.assurance_label}**")
    st.caption(
        f"Tokenizer: {counted.tokenizer_id or 'unavailable'} · "
        f"method: {counted.measurement_method.value} · scope: {counted.count_scope.value}"
    )
    for warning in counted.warnings:
        st.caption(warning)
    if estimate is not None:
        st.subheader("How this cost was calculated")
        st.text(explain_cost(estimate))
    if use_framing:
        framed = tokenizer.count_chat_request(
            [{"role": "user", "content": prompt or ""}],
            model.model_id,
        )
        st.subheader("Chat-framing estimate")
        st.write(
            f"{framed.token_count} tokens · {framed.measurement_method.value} · {framed.assurance_label}"
        )
        st.caption(
            "The whole box was treated as a single user message. A system prompt you did not paste is not included."
        )
        for warning in framed.warnings:
            st.caption(warning)
    st.subheader("Findings")
    st.write(analysis.summary)
    if analysis.location_note:
        st.caption(analysis.location_note)
    if not analysis.findings:
        st.caption("No findings.")
    for finding in analysis.findings:
        kind = "Measured" if finding.finding_kind.value == "measurable_redundancy" else "Suggestion"
        with st.expander(f"{kind} · {finding.issue_type} · {finding.severity.value}"):
            st.write(finding.explanation)
            st.write(f"Location: {finding.location or 'not pinned to a span'}")
            st.write(f"Suggested action: {finding.suggested_action}")
            st.write("Safe to automate: " + ("yes" if finding.safe_to_automate else "no"))
    if analysis.whitespace_suggestion and analysis.whitespace_suggestion.changed:
        st.subheader("Whitespace preview")
        st.caption(analysis.whitespace_suggestion.note + " This preview is not applied to the prompt box.")
        st.code(analysis.whitespace_suggestion.suggested_text, language="text")
    _render_enhancer(prompt or "", model, tokenizer, analysis)
    report = analysis_report(prompt or "", counted, estimate, analysis)
    st.subheader("Copy the analysis")
    st.text_area("Analysis report", report, height=220)
    st.download_button("Download report", data=report.encode("utf-8"), file_name="prompt-analysis.txt")


def _render_enhancer(prompt: str, model, tokenizer: TokenizerService, analysis) -> None:
    st.subheader("Enhance the prompt")
    st.caption(
        "Removes filler phrases, repeated lines, and extra blank lines. "
        "Code, inline code, SQL, and JSON are kept unchanged. "
        "Savings are estimates until the enhanced prompt is tested."
    )
    button_col, option_col = st.columns(2)
    with option_col:
        if llm_available():
            use_llm = st.checkbox(
                "Also use an LLM rewrite (sends the prompt to your API key's provider)",
                key="analyzer_use_llm",
            )
        else:
            use_llm = False
            st.caption("Set GEMINI_API_KEY or OPENAI_API_KEY in .env to unlock the optional LLM rewrite.")
    with button_col:
        clicked = st.button("Enhance prompt", type="primary", key="analyzer_enhance")
    if clicked:
        request = OptimizationRequest(
            original_prompt=prompt,
            model_id=model.model_id,
            findings=analysis.findings,
        )
        st.session_state["enhance_result"] = RuleBasedPromptOptimizer(tokenizer).optimize(
            request, use_llm=use_llm
        )
    result: OptimizationResult | None = st.session_state.get("enhance_result")
    if result is None:
        return
    st.info(result.message)
    if result.original_prompt != prompt:
        st.caption("The result below was made from the last prompt you enhanced. Click the button again to refresh it.")
    if result.optimized_prompt is None:
        return
    metric_cols = st.columns(3)
    metric_cols[0].metric(
        "Tokens before", "—" if result.original_input_tokens is None else result.original_input_tokens
    )
    metric_cols[1].metric(
        "Tokens after", "—" if result.optimized_input_tokens is None else result.optimized_input_tokens
    )
    saved = None
    if result.original_input_tokens is not None and result.optimized_input_tokens is not None:
        saved = result.original_input_tokens - result.optimized_input_tokens
    metric_cols[2].metric("Estimated tokens saved", "—" if saved is None else saved)
    for note in result.notes:
        st.caption(note)
    if result.requirements_validated:
        st.caption("Requirements check: passed. Code, IDs, numbers, and constraint lines are still present.")
    else:
        st.warning(
            "Requirements check: review needed. These items are not in the rewrite: "
            + ", ".join(result.missing_requirements[:10])
        )
    st.text_area(
        "Enhanced prompt",
        result.optimized_prompt,
        height=240,
        key="enhanced_prompt_box",
    )
    st.download_button(
        "Download enhanced prompt",
        data=result.optimized_prompt.encode("utf-8"),
        file_name="prompt-enhanced.txt",
        key="enhanced_download",
    )
    st.caption("These savings are estimated only. They are not actual savings.")
