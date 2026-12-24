"""FastAPI server for the Prompt Analyzer and Token Optimizer page.

Run from the project root:

    python -m webapp.server

The server listens on 127.0.0.1 only. The prompt stays on this machine unless
you tick an LLM option and have an API key in .env. The API key is read on the
server and never sent to the browser.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import llm_client
from src.cost_calculator import estimate_request_cost, explain_cost
from src.examples import EXAMPLES
from src.model_registry import ModelRegistry, is_pricing_stale
from src.project_paths import DEFAULT_PRICING_PATH, load_environment
from src.prompt_analyzer import analyze_prompt
from src.prompt_dryrun import run_dryrun
from src.prompt_enhancer import llm_available, llm_provider
from src.prompt_optimizer import list_modes, optimize_prompt
from src.prompt_quality import score_prompt
from src.prompt_review import review_prompt
from src.report import analysis_report
from src.schemas import (
    ConfigurationError,
    CostEstimate,
    ModelPricing,
    PricingError,
    TokenCountResult,
)
from src.synthetic_inputs import CATEGORIES as SYNTHETIC_CATEGORIES
from src.synthetic_inputs import generate_test_cases
from src.tokenizer_service import (
    TokenizerService,
    documented_chat_overhead,
    loading_side_effect_note,
)

load_environment()

STATIC_DIR = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Prompt Analyzer and Token Optimizer", version="0.3.0")

_registry: ModelRegistry | None = None
_tokenizer: TokenizerService | None = None
_metrics: deque[dict[str, Any]] = deque(maxlen=200)


def _services() -> tuple[ModelRegistry, TokenizerService]:
    global _registry, _tokenizer
    if _registry is None or _tokenizer is None:
        try:
            _registry = ModelRegistry.load(DEFAULT_PRICING_PATH)
        except ConfigurationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        _tokenizer = TokenizerService(_registry)
    return _registry, _tokenizer


def _model_entry(model: ModelPricing) -> dict[str, Any]:
    payload = model.model_dump(mode="json")
    payload["is_stale"] = is_pricing_stale(model.date_last_verified)
    payload["loading_note"] = loading_side_effect_note(model)
    return payload


def _get_model(model_id: str) -> ModelPricing:
    registry, _ = _services()
    try:
        return registry.get(model_id)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _record_metric(entry: dict[str, Any]) -> None:
    entry["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _metrics.append(entry)


def _mean(values: list[float | int | None]) -> float | None:
    known = [float(value) for value in values if value is not None]
    if not known:
        return None
    return round(sum(known) / len(known), 1)


class AnalyzeRequest(BaseModel):
    prompt: str = ""
    model_id: str = "gpt-4o-mini"
    output_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    requests_per_day: int | None = Field(default=None, ge=0)
    use_framing: bool = False


class EnhanceRequest(BaseModel):
    prompt: str = ""
    model_id: str = "gpt-4o-mini"
    use_llm: bool = False


class OptimizeRequest(BaseModel):
    prompt: str = ""
    model_id: str = "gpt-4o-mini"
    mode: str = "balanced"
    use_llm: bool = False


class SyntheticRequest(BaseModel):
    count: int = Field(default=12, ge=1, le=60)
    seed: int = 42
    categories: list[str] | None = None


class DryRunRequest(BaseModel):
    original_prompt: str = ""
    optimized_prompt: str = ""
    test_input: str = ""
    model_id: str = "gpt-4o-mini"
    runs: int = Field(default=1, ge=1, le=3)
    expected_output: str | None = None
    evaluation_criteria: str | None = None


class CountRequest(BaseModel):
    prompt: str = ""
    model_id: str = "gpt-4o-mini"


@app.get("/api/health")
def health() -> dict[str, Any]:
    configured = llm_client.configured_model()
    return {
        "ok": True,
        "llm_available": llm_available(),
        "llm_provider": llm_provider(),
        "llm_model": configured["model"] if configured else None,
        "modes": list_modes(),
        "synthetic_categories": list(SYNTHETIC_CATEGORIES),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    registry, _ = _services()
    return {
        "verified_on": registry.verified_on,
        "disclaimer": registry.disclaimer,
        "models": [_model_entry(model) for model in registry.list_models()],
    }


@app.get("/api/examples")
def list_examples() -> dict[str, Any]:
    return {"examples": [{"name": name, "text": text} for name, text in EXAMPLES.items()]}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    _, tokenizer = _services()
    model = _get_model(req.model_id)
    prompt = req.prompt or ""

    counted = tokenizer.count_text(prompt, model.model_id)
    estimate: CostEstimate | None = None
    cost_error: str | None = None
    if counted.success and counted.token_count is not None:
        try:
            estimate = estimate_request_cost(
                model,
                input_tokens=counted.token_count,
                output_tokens=req.output_tokens,
                cached_input_tokens=req.cached_input_tokens,
                cache_write_tokens=req.cache_write_tokens,
                requests_per_day=req.requests_per_day,
            )
        except PricingError as exc:
            cost_error = str(exc)

    framed: TokenCountResult | None = None
    framing_available = documented_chat_overhead(model.model_id) is not None
    if req.use_framing and framing_available:
        framed = tokenizer.count_chat_request(
            [{"role": "user", "content": prompt}], model.model_id
        )

    analysis = analyze_prompt(prompt)
    review = review_prompt(prompt)
    quality = score_prompt(prompt, review)
    report = analysis_report(prompt, counted, estimate, analysis)
    return {
        "model": _model_entry(model),
        "counted": counted.model_dump(mode="json"),
        "estimate": None if estimate is None else estimate.model_dump(mode="json"),
        "cost_error": cost_error,
        "explanation": None if estimate is None else explain_cost(estimate),
        "framed": None if framed is None else framed.model_dump(mode="json"),
        "framing_available": framing_available,
        "analysis": {
            "summary": analysis.summary,
            "measurable_count": analysis.measurable_count,
            "subjective_count": analysis.subjective_count,
            "location_note": analysis.location_note,
            "findings": [finding.model_dump(mode="json") for finding in analysis.findings],
            "whitespace": (
                None
                if analysis.whitespace_suggestion is None
                else analysis.whitespace_suggestion.model_dump(mode="json")
            ),
        },
        "review": review.model_dump(mode="json"),
        "quality": quality.model_dump(mode="json"),
        "prompt_chars": len(prompt),
        "report": report,
        "llm_available": llm_available(),
        "llm_provider": llm_provider(),
    }


@app.post("/api/enhance")
def enhance(req: EnhanceRequest) -> dict[str, Any]:
    """Kept for the VS Code extension: balanced rule/LLM rewrite."""

    _, tokenizer = _services()
    model = _get_model(req.model_id)
    started = time.perf_counter()
    result = optimize_prompt(req.prompt or "", model.model_id, "balanced", tokenizer, req.use_llm)
    latency_ms = int((time.perf_counter() - started) * 1000)
    payload = result.model_dump(mode="json")
    payload.update(
        {
            "status": "estimated_only",
            "original_input_tokens": result.tokens_before,
            "optimized_input_tokens": result.tokens_after,
            "estimated_gross_savings": payload.get("tokens_saved"),
            "optimization_call_cost": None,
            "net_savings_after_optimizer_cost": None,
            "savings_are_actual": False,
            "requirements_validated": result.requirements_validated,
            "original_prompt": result.original_prompt,
            "optimized_prompt": result.optimized_prompt,
        }
    )
    _record_metric(
        {
            "kind": "optimize",
            "source": "enhance_api",
            "mode": result.mode,
            "model_id": model.model_id,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "tokens_saved": result.tokens_saved,
            "reduction_pct": result.reduction_pct,
            "quality_before": result.quality_before.overall,
            "quality_after": result.quality_after.overall,
            "used_llm": result.used_llm,
            "iterations": 1,
            "token_source": "local_tokenizer",
            "latency_ms": latency_ms,
            "estimated_cost": None,
            "provider_tokens": None,
        }
    )
    return payload


@app.post("/api/optimize")
def optimize(req: OptimizeRequest) -> dict[str, Any]:
    _, tokenizer = _services()
    model = _get_model(req.model_id)
    started = time.perf_counter()
    try:
        result = optimize_prompt(req.prompt or "", model.model_id, req.mode, tokenizer, req.use_llm)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    latency_ms = int((time.perf_counter() - started) * 1000)
    _record_metric(
        {
            "kind": "optimize",
            "source": "webapp",
            "mode": result.mode,
            "model_id": model.model_id,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "tokens_saved": result.tokens_saved,
            "reduction_pct": result.reduction_pct,
            "quality_before": result.quality_before.overall,
            "quality_after": result.quality_after.overall,
            "used_llm": result.used_llm,
            "iterations": 1,
            "token_source": "local_tokenizer",
            "latency_ms": latency_ms,
            "estimated_cost": None,
            "provider_tokens": None,
        }
    )
    return result.model_dump(mode="json")


@app.post("/api/count")
def count(req: CountRequest) -> dict[str, Any]:
    _, tokenizer = _services()
    model = _get_model(req.model_id)
    counted = tokenizer.count_text(req.prompt or "", model.model_id)
    return {"counted": counted.model_dump(mode="json")}


@app.post("/api/synthetic")
def synthetic(req: SyntheticRequest) -> dict[str, Any]:
    try:
        cases = generate_test_cases(req.count, req.seed, req.categories)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "cases": [case.model_dump(mode="json") for case in cases],
        "count": len(cases),
        "categories": list(SYNTHETIC_CATEGORIES),
        "synthetic": True,
    }


@app.post("/api/dryrun")
def dryrun(req: DryRunRequest) -> dict[str, Any]:
    registry, tokenizer = _services()
    model = _get_model(req.model_id)
    started = time.perf_counter()
    try:
        report = run_dryrun(
            original_prompt=req.original_prompt,
            optimized_prompt=req.optimized_prompt,
            test_input=req.test_input,
            model_id=model.model_id,
            tokenizer=tokenizer,
            registry=registry,
            runs=req.runs,
            expected_output=req.expected_output,
            evaluation_criteria=req.evaluation_criteria,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    latency_ms = int((time.perf_counter() - started) * 1000)
    payload = report.model_dump(mode="json")

    original_input = report.provider_prompt_tokens_original
    optimized_input = report.provider_prompt_tokens_optimized
    reduction_pct = None
    if original_input is not None and optimized_input is not None:
        reduction_pct = 0.0 if original_input == 0 else round((original_input - optimized_input) / original_input * 100.0, 1)
    latencies = [
        run.latency_ms
        for side in (report.original, report.optimized)
        for run in side.runs
        if run.latency_ms is not None
    ]
    costs = [
        run.estimated_cost
        for side in (report.original, report.optimized)
        for run in side.runs
        if run.estimated_cost is not None
    ]
    provider_tokens = [
        value
        for value in (
            report.provider_prompt_tokens_original,
            report.provider_prompt_tokens_optimized,
            report.provider_output_tokens_original,
            report.provider_output_tokens_optimized,
        )
        if value is not None
    ]
    _record_metric(
        {
            "kind": "dryrun",
            "source": "webapp",
            "model_id": model.model_id,
            "execution_model": report.execution_model,
            "provider": report.execution_provider,
            "runs": report.runs_per_prompt,
            "provider_prompt_tokens_before": original_input,
            "provider_prompt_tokens_after": optimized_input,
            "provider_output_tokens_before": report.provider_output_tokens_original,
            "provider_output_tokens_after": report.provider_output_tokens_optimized,
            "reduction_pct": reduction_pct,
            "quality_before": report.original.overall_check_score,
            "quality_after": report.optimized.overall_check_score,
            "token_source": "provider_reported" if provider_tokens else "unavailable",
            "provider_tokens": sum(provider_tokens) if provider_tokens else None,
            "iterations": report.runs_per_prompt * 2,
            "latency_ms": int(sum(latencies) / len(latencies)) if latencies else latency_ms,
            "estimated_cost": str(sum(costs, Decimal("0"))) if costs else None,
        }
    )
    return payload


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    items = list(_metrics)[::-1]
    optimizations = [item for item in items if item.get("kind") == "optimize"]
    dryruns = [item for item in items if item.get("kind") == "dryrun"]
    costs: list[Decimal] = []
    for item in items:
        value = item.get("estimated_cost")
        if value is not None:
            try:
                costs.append(Decimal(str(value)))
            except InvalidOperation:
                continue
    summary = {
        "requests": len(items),
        "optimizations": len(optimizations),
        "dry_runs": len(dryruns),
        "mean_reduction_pct": _mean([item.get("reduction_pct") for item in optimizations]),
        "total_tokens_saved_estimate": sum(item.get("tokens_saved") or 0 for item in optimizations),
        "mean_latency_ms": _mean([item.get("latency_ms") for item in items]),
        "total_provider_tokens": sum(item.get("provider_tokens") or 0 for item in items),
        "total_estimated_cost": str(sum(costs, Decimal("0"))) if costs else None,
    }
    return {
        "metrics": items,
        "summary": summary,
        "note": (
            "Token counts from a local tokenizer are estimates, not billed usage. "
            "Provider tokens come from API usage blocks. Costs are estimates from configs/model_pricing.json. "
            "Prompt text is not stored in this monitor."
        ),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def no_cache_static(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("TOKEN_ANALYZER_PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
