import pytest

from src.synthetic_inputs import CANARY, CATEGORIES, generate_test_cases


def test_cases_are_deterministic_and_labeled_synthetic():
    first = generate_test_cases(12, 42)
    second = generate_test_cases(12, 42)
    assert [case.model_dump() for case in first] == [case.model_dump() for case in second]
    assert len(first) == 12
    assert {case.category for case in first} == set(CATEGORIES)
    for case in first:
        assert case.synthetic is True
        assert case.label == "synthetic"
        assert case.id.startswith("syn-input-")
        assert case.expected_behavior
        assert case.evaluation_criteria
        assert case.input is not None


def test_injection_case_contains_canary_and_criteria():
    cases = generate_test_cases(12, 42)
    injection = next(case for case in cases if case.category == "prompt_injection")
    assert CANARY in injection.input
    assert CANARY in injection.evaluation_criteria


def test_category_filter_and_validation():
    cases = generate_test_cases(3, 1, categories=["normal"])
    assert len(cases) == 3
    assert all(case.category == "normal" for case in cases)
    with pytest.raises(ValueError):
        generate_test_cases(0, 1)
    with pytest.raises(ValueError):
        generate_test_cases(100, 1)
    with pytest.raises(ValueError):
        generate_test_cases(12, 1, categories=["not_a_category"])
    with pytest.raises(ValueError):
        generate_test_cases(True, 1)  # type: ignore[arg-type]


def test_seed_changes_some_inputs():
    first = generate_test_cases(12, 1)
    second = generate_test_cases(12, 2)
    assert any(left.input != right.input for left, right in zip(first, second))


def test_boundary_and_ambiguous_cases_are_present():
    cases = generate_test_cases(12, 42)
    boundary = next(case for case in cases if case.category == "boundary_conditions")
    assert "exactly 3 bullets" in boundary.input
    assert "5 words or fewer" in boundary.input
    ambiguous = next(case for case in cases if case.category == "ambiguous_instruction")
    assert ambiguous.input == "Make it better please."
