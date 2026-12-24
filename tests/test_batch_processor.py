import pandas as pd
import pytest

from src.batch_processor import ValidationError, parse_token_cell, process_dataframe, validate_csv_upload
from src.tokenizer_service import TokenizerService
from tests.conftest import FakeEncoding, make_model, registry_of


def _stack(model=None):
    model = model or make_model()
    registry = registry_of(model)
    tokenizer = TokenizerService(
        registry,
        resolve_tiktoken=lambda model_id, configured: (FakeEncoding(), "fake", []),
    )
    return registry, tokenizer


def test_csv_validation_rejects_bad_uploads():
    with pytest.raises(ValidationError):
        validate_csv_upload(b"", "prompts.csv")
    with pytest.raises(ValidationError):
        validate_csv_upload(b"prompt\nhello\n", "prompts.txt")
    with pytest.raises(ValidationError):
        validate_csv_upload(b"\xff\xfe\x00", "prompts.csv")
    with pytest.raises(ValidationError):
        validate_csv_upload(b"prompt\nhello\n", "prompts.csv", max_bytes=4)
    with pytest.raises(ValidationError):
        validate_csv_upload(b"prompt\n", "prompts.csv")
    frame = validate_csv_upload("prompt,notes\nhello,ok\n".encode("utf-8"), "prompts.csv")
    assert list(frame.columns) == ["prompt", "notes"]


def test_missing_column_is_rejected_before_the_batch():
    registry, tokenizer = _stack()
    frame = pd.DataFrame({"notes": ["hello"]})
    with pytest.raises(ValidationError, match="not found"):
        process_dataframe(frame, "prompt", "test-model", registry, tokenizer)


def test_one_bad_row_does_not_stop_the_batch():
    registry, tokenizer = _stack()

    class Boom(TokenizerService):
        def count_text(self, text, model_id):
            if "BOOM" in text:
                raise RuntimeError("tokenizer exploded")
            return super().count_text(text, model_id)

    booming = Boom(registry, resolve_tiktoken=lambda model_id, configured: (FakeEncoding(), "fake", []))
    frame = pd.DataFrame({"prompt": ["hello", "BOOM", "world"]})
    result = process_dataframe(frame, "prompt", "test-model", registry, booming)
    assert result.prompts_total == 3
    assert result.prompts_failed == 1
    assert result.prompts_succeeded == 2
    assert result.failed_row_numbers == [3]
    assert result.total_input_tokens == len("hello") + len("world")
    assert "tokenizer exploded" in result.errors[0]
    saved = result.to_csv_bytes().decode("utf-8")
    assert "hello" in saved and "world" in saved and "tokenizer exploded" in saved


def test_duplicate_row_is_flagged_and_high_tokens_are_relative(tmp_path):
    registry, tokenizer = _stack()
    prompts = [
        "short",
        "short",
        "short",
        "short",
        "x" * 100,
        "Check the boundary conditions before answering. Check the boundary conditions before answering.",
    ]
    frame = pd.DataFrame({"prompt": prompts, "category": ["a"] * len(prompts)})
    result = process_dataframe(frame, "prompt", "test-model", registry, tokenizer, output_tokens=0)
    assert result.prompts_failed == 0
    flags = [bool(value) for value in result.frame["high_token_flag"].tolist()]
    assert flags[4] is True
    assert flags[0] is False
    redundant = result.frame.iloc[5]
    assert bool(redundant["redundancy_flag"]) is True
    assert result.total_estimated_cost is not None
    assert result.currency == "USD"
    assert "estimate" in result.pricing_note.lower() or "snapshot" in result.pricing_note.lower()
    tiny = process_dataframe(frame.iloc[:4], "prompt", "test-model", registry, tokenizer)
    assert tiny.frame["high_token_flag"].tolist() == [False, False, False, False]


def test_output_token_column_and_equal_lengths():
    registry, tokenizer = _stack()
    frame = pd.DataFrame({"prompt": ["ab", "cd", "ef", "gh", "ij"], "expected_output": [0, 2, 0, 0, 0]})
    result = process_dataframe(
        frame,
        "prompt",
        "test-model",
        registry,
        tokenizer,
        output_tokens_column="expected_output",
    )
    assert result.prompts_failed == 0
    assert not any(bool(value) for value in result.frame["high_token_flag"].tolist())
    assert parse_token_cell(2) == 2
    assert parse_token_cell("4") == 4
    assert parse_token_cell(3.0) == 3
    with pytest.raises(ValueError):
        parse_token_cell(1.5)
    with pytest.raises(ValueError):
        parse_token_cell("")


def test_uploaded_csv_round_trip_reports_failures_without_dropping_the_file():
    raw = "prompt,output_tokens\nhello,1\n,2\nworld,nope\n".encode("utf-8")
    frame = validate_csv_upload(raw, "batch.csv")
    registry, tokenizer = _stack()
    result = process_dataframe(
        frame,
        "prompt",
        "test-model",
        registry,
        tokenizer,
        output_tokens_column="output_tokens",
    )
    assert result.prompts_total == 3
    assert result.prompts_succeeded == 1
    assert result.prompts_failed == 2
    assert result.total_input_tokens == len("hello")
