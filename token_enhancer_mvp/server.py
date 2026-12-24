"""FastAPI backend + minimal web UI for the Token-Aware Prompt & Context Enhancer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

try:  # imported as a package from the project root
    from token_enhancer_mvp.compressor import (
        CompressionConfig,
        compress_deterministic,
        enhance_with_llm,
    )
except ImportError:  # run from inside token_enhancer_mvp/
    from compressor import CompressionConfig, compress_deterministic, enhance_with_llm

app = FastAPI(title="Token-Aware Prompt & Context Enhancer", version="0.1.0")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class HistoryTurn(BaseModel):
    role: str = "user"
    content: str


class CompressRequest(BaseModel):
    prompt: str
    rag_chunks: list[str] = Field(default_factory=list)
    history: list[HistoryTurn] = Field(default_factory=list)
    top_k_chunks: int = 8
    recent_turns: int = 4
    history_token_budget: int = 1200
    model: str = "gpt-4o-mini"
    use_llm_enhance: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/api/compress")
def api_compress(req: CompressRequest) -> dict[str, Any]:
    cfg = CompressionConfig(
        top_k_chunks=req.top_k_chunks,
        recent_turns=req.recent_turns,
        history_token_budget=req.history_token_budget,
        model=req.model,
    )
    history_dicts = [t.model_dump() for t in req.history]
    result = compress_deterministic(
        prompt=req.prompt,
        rag_chunks=req.rag_chunks,
        history=history_dicts,
        config=cfg,
    )
    if req.use_llm_enhance:
        result = enhance_with_llm(result, model=req.model)

    return {
        "original_prompt": result.original_prompt,
        "compressed_prompt": result.compressed_prompt,
        "tokens_before": result.tokens_before,
        "tokens_after": result.tokens_after,
        "optimizer_tokens": result.optimizer_tokens,
        "net_token_delta": result.net_token_delta,
        "savings_pct": result.savings_pct,
        "notes": result.notes,
        "used_llm": result.used_llm,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
