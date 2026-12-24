"""Small command line for counts, estimates, and the synthetic dataset.

    python -m src.cli count --model gpt-4o-mini --text "Hello"
    python -m src.cli cost --model gpt-4o-mini --input-tokens 1000 --output-tokens 200
    python -m src.cli generate --count 3000 --csv
"""

from __future__ import annotations

import argparse

from src.cost_calculator import estimate_request_cost, explain_cost, format_money
from src.dataset_generator import main as generate_main
from src.model_registry import ModelRegistry
from src.project_paths import DEFAULT_PRICING_PATH
from src.tokenizer_service import TokenizerService


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Estimate local token counts and API costs.")
    parser.add_argument("--pricing", default=str(DEFAULT_PRICING_PATH))
    sub = parser.add_subparsers(dest="command", required=True)

    count = sub.add_parser("count", help="Count tokens in a plain-text prompt.")
    count.add_argument("--model", required=True)
    count.add_argument("--text", required=True)

    cost = sub.add_parser("cost", help="Estimate cost from token counts you supply.")
    cost.add_argument("--model", required=True)
    cost.add_argument("--input-tokens", type=int, required=True)
    cost.add_argument("--output-tokens", type=int, default=0)
    cost.add_argument("--cached-input-tokens", type=int, default=0)
    cost.add_argument("--cache-write-tokens", type=int, default=0)
    cost.add_argument("--requests-per-day", type=int)
    cost.add_argument("--requests-per-month", type=int)

    generate = sub.add_parser("generate", help="Write the synthetic prompt dataset.")
    generate.add_argument("--count", type=int, default=3000)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--output")
    generate.add_argument("--csv", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "generate":
        forwarded = ["--count", str(args.count), "--seed", str(args.seed)]
        if args.output:
            forwarded.extend(["--output", args.output])
        if args.csv:
            forwarded.append("--csv")
        generate_main(forwarded)
        return

    registry = ModelRegistry.load(args.pricing)
    if args.command == "count":
        result = TokenizerService(registry).count_text(args.text, args.model)
        print(f"model: {result.model_id}")
        print(f"success: {result.success}")
        print(f"token_count: {result.token_count}")
        print(f"tokenizer: {result.tokenizer_id}")
        print(f"method: {result.measurement_method.value}")
        print(f"scope: {result.count_scope.value}")
        print(f"provider_reported: {result.is_provider_reported}")
        print(result.assurance_label)
        for warning in result.warnings:
            print(f"warning: {warning}")
        if result.error_message:
            print(f"error: {result.error_message}")
        return

    pricing = registry.get(args.model)
    estimate = estimate_request_cost(
        pricing,
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        cached_input_tokens=args.cached_input_tokens,
        cache_write_tokens=args.cache_write_tokens,
        requests_per_day=args.requests_per_day,
        requests_per_month=args.requests_per_month,
    )
    print(explain_cost(estimate))
    print(f"total_estimated_{estimate.currency}: {format_money(estimate.per_request_cost)}")


if __name__ == "__main__":
    main()
