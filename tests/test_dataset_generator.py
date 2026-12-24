import time
from decimal import Decimal

from src.cost_calculator import estimate_request_cost
from src.dataset_generator import (
    CATEGORIES,
    DEFAULT_SEED,
    GENERATOR_VERSION,
    REPEATED_INSTRUCTION,
    generate_dataset,
    write_dataset,
)
from src.prompt_analyzer import analyze_prompt
from src.schemas import FindingKind
from tests.conftest import FakeEncoding, make_model


def test_dataset_is_reproducible_labeled_and_covers_categories(tmp_path):
    first = generate_dataset(3000, seed=DEFAULT_SEED)
    second = generate_dataset(3000, seed=DEFAULT_SEED)
    other = generate_dataset(3000, seed=7)
    assert [record.text for record in first] == [record.text for record in second]
    assert [record.text for record in first] != [record.text for record in other]
    assert len(first) == 3000
    assert {record.category for record in first} == set(CATEGORIES)
    assert all(record.synthetic is True and record.label == "synthetic" for record in first)
    assert all(record.generator_version == GENERATOR_VERSION for record in first)
    assert all(record.seed == DEFAULT_SEED for record in first)
    dumped = first[0].model_dump()
    assert "savings" not in dumped
    assert "cost" not in dumped
    path = write_dataset(first[:2], tmp_path / "prompts.jsonl", also_csv=True)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "synthetic" in lines[0]


def test_seed_changes_are_stable_for_a_small_sample():
    assert generate_dataset(16, seed=1)[0].text == generate_dataset(16, seed=1)[0].text
    assert generate_dataset(16, seed=1)[0].text != generate_dataset(16, seed=2)[0].text


def test_repeated_and_context_rows_are_detectable_and_long_rows_are_not_fake_savings():
    records = generate_dataset(80, seed=DEFAULT_SEED)
    repeated = next(record for record in records if record.category == "repeated_instructions")
    repeated_result = analyze_prompt(repeated.text)
    assert REPEATED_INSTRUCTION in repeated.text
    assert any(
        finding.issue_type == "duplicate_sentence" and finding.finding_kind == FindingKind.MEASURABLE_REDUNDANCY
        for finding in repeated_result.findings
    )
    retrieval = next(record for record in records if record.category == "retrieval_augmented")
    retrieval_result = analyze_prompt(retrieval.text)
    assert any(finding.issue_type == "duplicate_context_chunk" for finding in retrieval_result.findings)
    coding = next(record for record in records if record.category == "coding")
    coding_result = analyze_prompt(coding.text)
    assert coding_result.measurable_count == 0
    assert "```" in coding.text
    long_row = next(record for record in records if record.category == "long_instructions")
    long_result = analyze_prompt(long_row.text)
    assert long_result.measurable_count == 0
    assert "savings" not in long_row.text.lower()


def test_generator_is_fast_and_costs_come_from_the_calculator():
    started = time.perf_counter()
    records = generate_dataset(3000, seed=DEFAULT_SEED)
    assert time.perf_counter() - started < 5
    pricing = make_model(input_price_per_million=Decimal("2"), output_price_per_million=Decimal("0"))
    encoding = FakeEncoding()
    tokens = len(encoding.encode(records[0].text))
    estimate = estimate_request_cost(pricing, input_tokens=tokens, output_tokens=0)
    assert estimate.per_request_cost == Decimal(tokens) * Decimal("2") / Decimal("1000000")
    assert estimate.cost_kind == "estimated"


def test_invalid_counts_are_rejected():
    for bad in (0, -1, True, "3"):
        try:
            generate_dataset(bad, seed=1)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should have been rejected")
