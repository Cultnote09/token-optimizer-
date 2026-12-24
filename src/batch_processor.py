"""Count and price many prompts from a table.

A bad row is recorded and the rest of the batch continues. Uploaded text is
only passed to the local tokenizer and the local rule analyzer. This module
does not open a network connection.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np
import pandas as pd

from src.cost_calculator import estimate_request_cost
from src.model_registry import ModelRegistry
from src.prompt_analyzer import analyze_prompt
from src.schemas import PricingError
from src.tokenizer_service import TokenizerService

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_HIGH_TOKEN_NOTE = (
    "Unusually high means at or above the 95th percentile of successful rows in this file "
    "and above the median. It is relative to this file only, not a universal token budget."
)


class ValidationError(Exception):
    """The upload is not a usable CSV. Row-level problems use BatchResult instead."""


@dataclass
class BatchResult:
    frame: pd.DataFrame
    prompts_total: int
    prompts_succeeded: int
    prompts_failed: int
    total_input_tokens: int
    total_estimated_cost: Decimal | None
    currency: str | None
    high_token_note: str
    pricing_note: str
    errors: list[str] = field(default_factory=list)

    @property
    def failed_row_numbers(self) -> list[int]:
        if self.frame.empty or "error" not in self.frame.columns:
            return []
        failed = self.frame[self.frame["error"].fillna("") != ""]
        return [int(value) for value in failed["source_row"].tolist()]

    def to_csv_bytes(self) -> bytes:
        return self.frame.to_csv(index=False).encode("utf-8")


def validate_csv_upload(
    data: bytes,
    filename: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> pd.DataFrame:
    """Accept a UTF-8 CSV. Reject other extensions, empty files, and unreadable text."""

    if not filename or not filename.lower().endswith(".csv"):
        raise ValidationError("Upload a file whose name ends with .csv.")
    if not isinstance(data, (bytes, bytearray)):
        raise ValidationError("Upload data must be bytes.")
    if len(data) == 0:
        raise ValidationError("The file is empty.")
    if len(data) > max_bytes:
        raise ValidationError(f"The file is larger than the {max_bytes} byte limit.")
    try:
        text = bytes(data).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError("CSV must be UTF-8 text. This file could not be decoded.") from exc
    try:
        frame = pd.read_csv(io.StringIO(text))
    except pd.errors.ParserError as exc:
        raise ValidationError(f"Could not parse the CSV: {exc}") from exc
    except Exception as exc:
        raise ValidationError(f"Could not parse the CSV: {exc}") from exc
    if frame.empty or len(frame.columns) == 0:
        raise ValidationError("The CSV has no data rows.")
    return frame


def process_dataframe(
    frame: pd.DataFrame,
    text_column: str,
    model_id: str,
    registry: ModelRegistry,
    tokenizer: TokenizerService,
    output_tokens: int = 0,
    output_tokens_column: str | None = None,
    analyzer=analyze_prompt,
) -> BatchResult:
    """Process every row. Exceptions on one row do not stop the batch."""

    if text_column not in frame.columns:
        columns = ", ".join(map(str, frame.columns))
        raise ValidationError(f"Column {text_column!r} was not found. Columns: {columns}")
    if output_tokens_column is not None and output_tokens_column not in frame.columns:
        raise ValidationError(f"Output-token column {output_tokens_column!r} was not found.")
    try:
        pricing = registry.get(model_id)
    except Exception as exc:
        raise ValidationError(str(exc)) from exc

    rows: list[dict] = []
    errors: list[str] = []
    for source_row, (_, row) in enumerate(frame.iterrows(), start=2):
        rows.append(
            _process_row(
                source_row,
                row,
                text_column,
                output_tokens,
                output_tokens_column,
                pricing,
                model_id,
                tokenizer,
                analyzer,
                errors,
            )
        )
    result_frame = pd.DataFrame(rows)
    _mark_high_token_rows(result_frame)
    numeric_counts = pd.to_numeric(result_frame["token_count"], errors="coerce").dropna()
    total_tokens = int(numeric_counts.sum()) if not numeric_counts.empty else 0
    costs = result_frame["total_estimated_cost"].dropna() if not result_frame.empty else pd.Series(dtype="object")
    total_cost = None
    if len(costs):
        total_cost = sum((Decimal(str(value)) for value in costs), Decimal("0"))
    currency = pricing.currency if pricing.input_price_per_million is not None else None
    if pricing.input_price_per_million is None:
        pricing_note = f"{model_id} has no configured price. Costs were left blank."
    else:
        pricing_note = (
            f"Costs use {pricing.pricing_status.value} rates for {model_id}. "
            "They are estimates, not invoices."
        )
    return BatchResult(
        frame=result_frame,
        prompts_total=len(result_frame),
        prompts_succeeded=int((result_frame["error"].fillna("") == "").sum()),
        prompts_failed=int((result_frame["error"].fillna("") != "").sum()),
        total_input_tokens=total_tokens,
        total_estimated_cost=total_cost,
        currency=currency,
        high_token_note=_HIGH_TOKEN_NOTE,
        pricing_note=pricing_note,
        errors=errors,
    )


def _process_row(
    source_row,
    row,
    text_column,
    output_tokens,
    output_tokens_column,
    pricing,
    model_id,
    tokenizer,
    analyzer,
    errors: list[str],
) -> dict:
    category = "" if "category" not in row.index else _cell_text(row["category"])
    base = {
        "source_row": source_row,
        "prompt": "",
        "prompt_preview": "",
        "category": category,
        "token_count": pd.NA,
        "tokenizer_id": "",
        "measurement_method": "",
        "assurance": "",
        "input_cost": "",
        "output_cost": "",
        "total_estimated_cost": pd.NA,
        "currency": pricing.currency,
        "rate_label": "",
        "measurable_redundancy_count": pd.NA,
        "redundancy_flag": False,
        "high_token_flag": False,
        "error": "",
    }
    try:
        if pd.isna(row[text_column]):
            raise ValueError("The prompt cell is empty.")
        text = str(row[text_column])
        base["prompt"] = text
        preview = text.replace("\n", " ")
        base["prompt_preview"] = preview if len(preview) <= 120 else preview[:117] + "..."
        if output_tokens_column is None:
            expected_output = output_tokens
        else:
            expected_output = parse_token_cell(row[output_tokens_column])
        counted = tokenizer.count_text(text, model_id)
        if not counted.success or counted.token_count is None:
            raise RuntimeError(counted.error_message or "Token count failed.")
        base.update(
            {
                "token_count": counted.token_count,
                "tokenizer_id": counted.tokenizer_id or "",
                "measurement_method": counted.measurement_method.value,
                "assurance": counted.assurance_label,
            }
        )
        try:
            estimate = estimate_request_cost(
                pricing,
                input_tokens=counted.token_count,
                output_tokens=expected_output,
            )
        except PricingError as exc:
            _add_error(base, errors, source_row, str(exc))
        else:
            base.update(
                {
                    "input_cost": format(estimate.input_cost, "f"),
                    "output_cost": format(estimate.output_cost, "f"),
                    "total_estimated_cost": format(estimate.per_request_cost, "f"),
                    "rate_label": estimate.rate_label,
                }
            )
        try:
            analysis = analyzer(text)
        except Exception as exc:
            _add_error(base, errors, source_row, f"Analysis failed: {exc}")
        else:
            base["measurable_redundancy_count"] = analysis.measurable_count
            base["redundancy_flag"] = analysis.measurable_count > 0
    except Exception as exc:
        _add_error(base, errors, source_row, str(exc))
    return base


def _add_error(base: dict, errors: list[str], source_row: int, message: str) -> None:
    base["error"] = f"{base['error']}; {message}" if base["error"] else message
    errors.append(f"Row {source_row}: {message}")


def parse_token_cell(value) -> int:
    """Read an output-token cell. Floats are accepted only when they are whole numbers."""

    if value is None or (not isinstance(value, str) and pd.isna(value)):
        raise ValueError("Output token cell is empty.")
    if isinstance(value, bool):
        raise ValueError("Output token cell must be a non-negative integer.")
    if isinstance(value, (int, np.integer)):
        number = int(value)
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError("Output token cell must be a whole number.")
        number = int(value)
    else:
        text = str(value).strip()
        if not re.fullmatch(r"\d+", text):
            raise ValueError(f"Output token cell {text!r} is not a non-negative integer.")
        number = int(text)
    if number < 0:
        raise ValueError("Output token cell cannot be negative.")
    return number


def _mark_high_token_rows(frame: pd.DataFrame) -> None:
    successful = frame[frame["error"].fillna("") == ""]
    counts = successful["token_count"].dropna().astype(float)
    if len(counts) < 5:
        return
    if float(counts.max()) == float(counts.min()):
        return
    threshold = float(np.percentile(counts.to_numpy(), 95))
    median = float(np.median(counts.to_numpy()))
    for position in successful.index:
        value = float(frame.at[position, "token_count"])
        if value >= threshold and value > median:
            frame.at[position, "high_token_flag"] = True


def _cell_text(value) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value)
