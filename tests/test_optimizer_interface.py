from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.optimizer_interface import (
    FuturePromptOptimizer,
    build_savings_summary,
    classify_savings,
    net_savings,
)
from src.schemas import OptimizationRequest, OptimizationResult


def test_placeholder_optimizer_does_not_report_savings():
    result = FuturePromptOptimizer().optimize(
        OptimizationRequest(original_prompt="Keep every requirement.", model_id="gpt-4o-mini")
    )
    assert result.status == "not_implemented"
    assert result.optimized_prompt is None
    assert result.estimated_gross_savings is None
    assert result.savings_are_actual is False
    assert "not implemented" in result.message.lower()


def test_actual_savings_require_evaluation():
    assert classify_savings(False, False) == "estimated_only"
    assert classify_savings(True, False) == "estimated_only"
    assert classify_savings(False, True) == "estimated_only"
    assert classify_savings(True, True) == "evaluated_actual"
    summary = build_savings_summary(Decimal("1.00"), Decimal("0.25"), False, True)
    assert summary["savings_are_actual"] is False
    assert summary["net_savings_after_optimizer_cost"] == Decimal("0.75")
    assert "not actual" in summary["note"]
    evaluated = build_savings_summary(Decimal("1.00"), Decimal("0.25"), True, True)
    assert evaluated["savings_are_actual"] is True
    assert net_savings(None, Decimal("1")) is None


def test_result_model_rejects_unearned_actual_savings():
    with pytest.raises(ValidationError):
        OptimizationResult(
            status="estimated_only",
            original_prompt="prompt",
            savings_are_actual=True,
            message="no",
        )
