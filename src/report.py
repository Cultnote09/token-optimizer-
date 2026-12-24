"""Plain-text reports that the dashboard can show and the user can copy."""

from __future__ import annotations

from src.cost_calculator import explain_cost
from src.schemas import AnalysisResult, CostEstimate, TokenCountResult


def analysis_report(
    prompt: str,
    counted: TokenCountResult,
    estimate: CostEstimate | None,
    analysis: AnalysisResult,
) -> str:
    lines = [
        "LLM Token Cost Analyzer",
        "This report is an estimate. It is not a provider invoice.",
        "",
        f"Model: {counted.model_id}",
        f"Tokenizer: {counted.tokenizer_id or 'unavailable'}",
        f"Method: {counted.measurement_method.value}",
        f"Scope: {counted.count_scope.value}",
        f"Assurance: {counted.assurance_label}",
    ]
    if counted.success:
        lines.append(f"Plain-text input tokens: {counted.token_count}")
    else:
        lines.append(f"Token count: unavailable. {counted.error_message}")
    if counted.warnings:
        lines.append("Tokenizer notes:")
        lines.extend(f"- {warning}" for warning in counted.warnings)
    lines.append("")
    if estimate is None:
        lines.append("Cost: not calculated. A priced model or a user-provided rate is required.")
    else:
        lines.append(explain_cost(estimate))
    lines.extend(["", "Prompt findings", analysis.summary])
    if analysis.location_note:
        lines.append(analysis.location_note)
    if not analysis.findings:
        lines.append("No findings.")
    for index, finding in enumerate(analysis.findings, start=1):
        lines.extend(
            [
                "",
                f"{index}. {finding.issue_type} ({finding.finding_kind.value}, {finding.severity.value})",
                finding.explanation,
                f"Location: {finding.location or 'not pinned to a span'}",
                f"Suggested action: {finding.suggested_action}",
                f"Safe to automate: {'yes' if finding.safe_to_automate else 'no'}",
            ]
        )
    if analysis.whitespace_suggestion and analysis.whitespace_suggestion.changed:
        lines.extend(
            [
                "",
                "Whitespace preview (not applied automatically):",
                analysis.whitespace_suggestion.note,
            ]
        )
    lines.extend(
        [
            "",
            "Prompt preview:",
            prompt[:500],
        ]
    )
    return "\n".join(lines)
