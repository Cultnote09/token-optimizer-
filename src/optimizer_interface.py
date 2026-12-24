"""Contract for a future prompt optimizer.

The rewriter is intentionally not implemented. A later version can subclass or
replace FuturePromptOptimizer, then fill OptimizationResult. Savings stay
estimated until the optimized prompt has been re-counted and the original
requirements have been checked. The cost of the optimization call itself has
a field so it is not forgotten when that work exists.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Protocol

from src.schemas import OptimizationRequest, OptimizationResult


class PromptOptimizer(Protocol):
    def optimize(self, request: OptimizationRequest) -> OptimizationResult:
        """Return an optimized prompt, or an explicit not-implemented result."""


class FuturePromptOptimizer:
    """Placeholder. Calling it does not rewrite text and does not report savings."""

    def optimize(self, request: OptimizationRequest) -> OptimizationResult:
        return OptimizationResult(
            status="not_implemented",
            original_prompt=request.original_prompt,
            optimized_prompt=None,
            original_input_tokens=None,
            optimized_input_tokens=None,
            estimated_gross_savings=None,
            optimization_call_cost=None,
            net_savings_after_optimizer_cost=None,
            requirements_validated=False,
            savings_are_actual=False,
            message=(
                "Automatic rewriting is not implemented. "
                "The analyzer can list redundancy, but it does not produce a replacement prompt. "
                "When a rewriter exists, recount both prompts, subtract the optimizer call's own cost, "
                "and mark savings as actual only after the original requirements are checked."
            ),
        )


def classify_savings(requirements_validated: bool, completion_evaluated: bool) -> str:
    """Decide the label a future optimizer is allowed to show.

    Estimated savings are not actual savings. Actual requires both a completed
    evaluation of the optimized request and a check that the original
    requirements still hold.
    """

    if requirements_validated and completion_evaluated:
        return "evaluated_actual"
    return "estimated_only"


def net_savings(gross_savings: Decimal | None, optimization_call_cost: Decimal | None) -> Decimal | None:
    """Subtract the optimizer call from gross token savings. Missing inputs stay unknown."""

    if gross_savings is None or optimization_call_cost is None:
        return None
    return gross_savings - optimization_call_cost


def build_savings_summary(
    gross_savings: Decimal | None,
    optimization_call_cost: Decimal | None,
    requirements_validated: bool,
    completion_evaluated: bool,
) -> dict:
    """Package savings without upgrading an estimate into an actual result."""

    label = classify_savings(requirements_validated, completion_evaluated)
    return {
        "label": label,
        "savings_are_actual": label == "evaluated_actual",
        "gross_savings": gross_savings,
        "optimization_call_cost": optimization_call_cost,
        "net_savings_after_optimizer_cost": net_savings(gross_savings, optimization_call_cost),
        "note": (
            "Actual savings require an evaluated optimized request and a requirements check."
            if label == "evaluated_actual"
            else "These figures are estimated only. They are not actual savings."
        ),
    }
