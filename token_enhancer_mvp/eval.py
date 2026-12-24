"""Evaluation script with 10 sample prompts verifying constraints & code preservation."""

from __future__ import annotations

try:  # imported as a package from the project root
    from token_enhancer_mvp.compressor import CompressionConfig, compress_deterministic
except ImportError:  # run from inside token_enhancer_mvp/
    from compressor import CompressionConfig, compress_deterministic

SAMPLES = [
    {
        "name": "1. Boilerplate + Python code block",
        "prompt": (
            "Could you please kindly review this function? I would really appreciate it if you could "
            "optimize it. Thank you so much in advance!\n\n"
            "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        ),
        "must_contain": ["def add(a: int, b: int) -> int:", "return a + b"],
    },
    {
        "name": "2. SQL query preservation",
        "prompt": (
            "Please note that we need this query fixed due to the fact that it is slow.\n"
            "SELECT id, user_id, total_amount FROM orders WHERE status = 'PAID' AND total_amount > 100;"
        ),
        "must_contain": ["SELECT id, user_id, total_amount FROM orders WHERE status = 'PAID' AND total_amount > 100;"],
    },
    {
        "name": "3. JSON payload preservation",
        "prompt": (
            "In order to test the webhook, kindly validate this payload:\n"
            '{"event_id": "evt_99481", "amount": 42.50, "currency": "USD"}'
        ),
        "must_contain": ['{"event_id": "evt_99481", "amount": 42.50, "currency": "USD"}'],
    },
    {
        "name": "4. Repeated lines removal",
        "prompt": (
            "Summarize the incident.\n"
            "Keep it under 3 bullets.\n"
            "Keep it under 3 bullets.\n"
            "ID: INC-2026-0042"
        ),
        "must_contain": ["Keep it under 3 bullets.", "ID: INC-2026-0042"],
    },
    {
        "name": "5. RAG chunk deduplication",
        "prompt": "Answer using the context.",
        "rag_chunks": [
            "FastAPI is a modern web framework for building APIs with Python 3.8+.",
            "FastAPI is a modern web framework for building APIs with Python 3.8+!",
            "Pydantic v2 provides fast data validation.",
        ],
        "must_contain": ["FastAPI is a modern web framework", "Pydantic v2 provides fast data validation."],
    },
    {
        "name": "6. RAG top-k capping",
        "prompt": "Pick the best option.",
        "rag_chunks": [f"Option {i}: unique detail {i * 17}" for i in range(12)],
        "must_contain": ["Option 0: unique detail 0", "Option 7: unique detail 119"],
    },
    {
        "name": "7. History windowing",
        "prompt": "What was the final decision?",
        "history": [{"role": "user", "content": f"Turn {i} discussion"} for i in range(8)],
        "must_contain": ["Turn 7 discussion", "Earlier history"],
    },
    {
        "name": "8. Inline code & numbers",
        "prompt": "At this point in time, check `max_retries=5` and timeout `300ms`.",
        "must_contain": ["`max_retries=5`", "`300ms`"],
    },
    {
        "name": "9. Multi-constraint prompt",
        "prompt": (
            "It is important to note that you must:\n"
            "1. Return JSON only\n"
            "2. Max 150 tokens\n"
            "3. Never fabricate IDs like USR-8812"
        ),
        "must_contain": ["1. Return JSON only", "2. Max 150 tokens", "USR-8812"],
    },
    {
        "name": "10. Empty/minimal filler",
        "prompt": "Explain CAP theorem in 2 sentences. Thanks in advance!",
        "must_contain": ["Explain CAP theorem in 2 sentences."],
    },
]


def run_eval() -> None:
    cfg = CompressionConfig(top_k_chunks=8, recent_turns=4, history_token_budget=100)
    passed = 0
    for sample in SAMPLES:
        res = compress_deterministic(
            prompt=sample["prompt"],
            rag_chunks=sample.get("rag_chunks", []),
            history=sample.get("history", []),
            config=cfg,
        )
        missing = [m for m in sample["must_contain"] if m not in res.compressed_prompt]
        status = "PASS" if not missing else f"FAIL (missing: {missing})"
        if not missing:
            passed += 1
        print(
            f"[{status}] {sample['name']} | "
            f"before={res.tokens_before} -> after={res.tokens_after} "
            f"({res.savings_pct}% saved)"
        )

    print(f"\nSummary: {passed}/{len(SAMPLES)} passed.")
    if passed != len(SAMPLES):
        raise SystemExit(1)


if __name__ == "__main__":
    run_eval()
