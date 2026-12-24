"""Shared data shapes.

Money fields are Decimal, and JSON prices are stored as strings. A JSON number
such as 0.15 is a binary float and cannot represent most decimal rates exactly.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

_MODEL_ID = r"^[A-Za-z0-9_./:-]+$"


class MeasurementMethod(str, Enum):
    """How a token number was produced.

    PROVIDER_REPORTED is reserved for a future import of a provider usage object.
    Nothing in this version creates that value from a local calculation.
    """

    EXACT_LOCAL = "exact_local"
    DOCUMENTED_REQUEST_ESTIMATE = "documented_request_estimate"
    LOCAL_CHAT_TEMPLATE = "local_chat_template"
    EXPERIMENTAL_LOCAL = "experimental_local"
    USER_SUPPLIED_COUNT = "user_supplied_count"
    UNAVAILABLE = "unavailable"
    PROVIDER_REPORTED = "provider_reported"


class CountScope(str, Enum):
    PLAIN_TEXT = "plain_text"
    API_REQUEST = "api_request"


class PricingStatus(str, Enum):
    SNAPSHOT = "snapshot"
    USER_PROVIDED = "user_provided"
    UNPRICED = "unpriced"


class TokenizerBackend(str, Enum):
    TIKTOKEN = "tiktoken"
    TRANSFORMERS = "transformers"
    GOOGLE_GENAI_LOCAL = "google_genai_local"
    UNAVAILABLE = "unavailable"


class FindingKind(str, Enum):
    MEASURABLE_REDUNDANCY = "measurable_redundancy"
    SUBJECTIVE_RECOMMENDATION = "subjective_recommendation"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ConfigurationError(Exception):
    """The pricing file is missing, unreadable, or fails validation."""


class PricingError(Exception):
    """A cost request is inconsistent, or the selected record has no usable rate."""


class TokenCountResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    success: bool
    token_count: int | None
    tokenizer_id: str | None = None
    tokenizer_backend: TokenizerBackend
    measurement_method: MeasurementMethod
    count_scope: CountScope
    is_provider_reported: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    overhead_tokens: int | None = None
    plain_text_tokens: int | None = None

    @field_validator("token_count", "overhead_tokens", "plain_text_tokens")
    @classmethod
    def non_negative(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("Token counts cannot be negative.")
        return value

    @model_validator(mode="after")
    def local_counts_are_not_bills(self) -> TokenCountResult:
        if self.measurement_method == MeasurementMethod.PROVIDER_REPORTED:
            if not self.is_provider_reported:
                raise ValueError("A provider-reported count has to say it came from the provider.")
        elif self.is_provider_reported:
            raise ValueError(
                "Local, experimental, and user-supplied counts cannot be marked provider-reported."
            )
        if self.success and self.token_count is None:
            raise ValueError("A successful count needs a token_count.")
        if not self.success and self.token_count is not None:
            raise ValueError("A failed count must leave token_count empty rather than guessing.")
        return self

    @computed_field
    @property
    def assurance_label(self) -> str:
        if not self.success:
            return "Not a token count. Character length and word length were not used as substitutes."
        labels = {
            MeasurementMethod.EXACT_LOCAL: (
                "Local tokenizer count. This is not a provider-reported bill."
            ),
            MeasurementMethod.DOCUMENTED_REQUEST_ESTIMATE: (
                "Documented request estimate. This can differ from the provider's usage field."
            ),
            MeasurementMethod.LOCAL_CHAT_TEMPLATE: (
                "Local chat-template count. This is not a provider-reported bill."
            ),
            MeasurementMethod.EXPERIMENTAL_LOCAL: (
                "Experimental local tokenizer. Check the provider's own counter before relying on it."
            ),
            MeasurementMethod.USER_SUPPLIED_COUNT: "User-supplied token count. This app did not measure it.",
            MeasurementMethod.UNAVAILABLE: (
                "Not a token count. Character length and word length were not used as substitutes."
            ),
            MeasurementMethod.PROVIDER_REPORTED: "Provider-reported usage.",
        }
        return labels[self.measurement_method]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1)
    content: str
    name: str | None = None


class ModelPricing(BaseModel):
    """One price record.

    Cached input tokens and cache-write tokens are separate buckets inside
    input_tokens. They are not added on top of input_tokens, because that would
    bill the same token twice.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model_id: str = Field(pattern=_MODEL_ID)
    display_name: str = Field(min_length=1)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    input_price_per_million: Decimal | None = None
    output_price_per_million: Decimal | None = None
    cached_input_price_per_million: Decimal | None = None
    cache_write_price_per_million: Decimal | None = None
    pricing_source_url: str | None = None
    date_last_verified: str | None = None
    pricing_status: PricingStatus
    price_tier: str = Field(min_length=1)
    tokenizer_backend: TokenizerBackend
    tokenizer_encoding: str | None = None
    notes: str = Field(min_length=1)

    @field_validator(
        "input_price_per_million",
        "output_price_per_million",
        "cached_input_price_per_million",
        "cache_write_price_per_million",
        mode="before",
    )
    @classmethod
    def reject_binary_floats(cls, value: object) -> object:
        if isinstance(value, float):
            raise ValueError("Write money as a string so a binary float is not stored.")
        return value

    @field_validator(
        "input_price_per_million",
        "output_price_per_million",
        "cached_input_price_per_million",
        "cache_write_price_per_million",
    )
    @classmethod
    def non_negative_money(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and (value < 0 or not value.is_finite()):
            raise ValueError("Prices must be finite and non-negative.")
        return value

    @field_validator("date_last_verified")
    @classmethod
    def iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        datetime.strptime(value, "%Y-%m-%d")
        return value

    @field_validator("pricing_source_url")
    @classmethod
    def https_source(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("https://"):
            raise ValueError("Pricing source URLs must start with https://.")
        return value

    @model_validator(mode="after")
    def status_requirements(self) -> ModelPricing:
        prices = (
            self.input_price_per_million,
            self.output_price_per_million,
            self.cached_input_price_per_million,
            self.cache_write_price_per_million,
        )
        if self.pricing_status == PricingStatus.SNAPSHOT:
            if self.input_price_per_million is None or self.output_price_per_million is None:
                raise ValueError("A snapshot record needs input and output prices.")
            if not self.pricing_source_url or not self.date_last_verified:
                raise ValueError("A snapshot record needs a source URL and the date it was checked.")
        elif self.pricing_status == PricingStatus.USER_PROVIDED:
            if self.input_price_per_million is None or self.output_price_per_million is None:
                raise ValueError("A user-provided record needs input and output prices.")
            if not self.date_last_verified:
                raise ValueError("A user-provided record needs the date the user entered it.")
        elif self.pricing_status == PricingStatus.UNPRICED:
            if any(price is not None for price in prices):
                raise ValueError("An unpriced model must leave every price empty.")
        if self.tokenizer_backend == TokenizerBackend.TIKTOKEN and not self.tokenizer_encoding:
            raise ValueError("A tiktoken model needs tokenizer_encoding as its fallback name.")
        if self.tokenizer_backend == TokenizerBackend.TRANSFORMERS and not self.tokenizer_encoding:
            raise ValueError("A transformers model needs the Hub repo id in tokenizer_encoding.")
        return self


class PricingCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    disclaimer: str = Field(min_length=40)
    verified_on: str
    models: list[ModelPricing] = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def supported_version(cls, value: int) -> int:
        if value != 1:
            raise ValueError("Unsupported schema_version. Expected 1.")
        return value

    @field_validator("verified_on")
    @classmethod
    def catalog_date(cls, value: str) -> str:
        datetime.strptime(value, "%Y-%m-%d")
        return value

    @model_validator(mode="after")
    def unique_model_ids(self) -> PricingCatalog:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for model in self.models:
            if model.model_id in seen:
                duplicates.add(model.model_id)
            seen.add(model.model_id)
        if duplicates:
            names = ", ".join(sorted(duplicates))
            raise ValueError(f"Duplicate model_id values: {names}")
        return self


class CostEstimate(BaseModel):
    """An estimate built from token counts and a rate card.

    cost_kind is fixed to "estimated". A provider invoice would be a different
    object, filled from the provider's usage response, not from this formula.
    """

    model_config = ConfigDict(extra="forbid")

    model_id: str
    provider: str
    currency: str
    cost_kind: Literal["estimated"] = "estimated"
    is_provider_reported: Literal[False] = False
    rate_label: str
    pricing_status: PricingStatus
    pricing_source_url: str | None = None
    date_last_verified: str | None = None
    price_tier: str
    input_price_per_million: Decimal
    output_price_per_million: Decimal
    cached_input_price_per_million: Decimal | None = None
    cache_write_price_per_million: Decimal | None = None
    input_tokens: int
    uncached_input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    uncached_input_cost: Decimal
    cached_input_cost: Decimal
    cache_write_cost: Decimal
    input_cost: Decimal
    output_cost: Decimal
    per_request_cost: Decimal
    requests_per_day: int | None = None
    requests_per_month: int | None = None
    daily_cost: Decimal | None = None
    monthly_cost: Decimal | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def total_cost(self) -> Decimal:
        return self.per_request_cost


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_type: str
    finding_kind: FindingKind
    severity: Severity
    explanation: str
    location: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    suggested_action: str
    safe_to_automate: bool


class NormalizationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_text: str
    suggested_text: str
    changed: bool
    note: str


class AnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[Finding]
    summary: str
    measurable_count: int
    subjective_count: int
    whitespace_suggestion: NormalizationResult | None = None
    location_note: str = ""


class SectionCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    token_count: int | None
    tokenizer_id: str | None = None
    measurement_method: MeasurementMethod
    success: bool
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    assurance_label: str


class SectionAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["single_block", "explicit_headings", "user_supplied_sections"]
    sections: list[SectionCount]
    arithmetic_sum: int | None
    whole_text_tokens: int | None = None
    limitation: str


class ComparisonRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    display_name: str
    provider: str
    currency: str
    token_count: int | None
    measurement_method: MeasurementMethod | None
    assurance_label: str
    input_price_per_million: Decimal | None
    output_price_per_million: Decimal | None
    pricing_status: PricingStatus
    date_last_verified: str | None
    pricing_is_stale: bool
    per_request_cost: Decimal | None
    monthly_cost: Decimal | None
    warnings: list[str] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[ComparisonRow]
    warnings: list[str]


class OptimizationRequest(BaseModel):
    """Input contract for a future rewriter. This version only defines it."""

    model_config = ConfigDict(extra="forbid")

    original_prompt: str
    model_id: str
    findings: list[Finding] = Field(default_factory=list)
    expected_output_tokens: int = 0


class OptimizationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["not_implemented", "estimated_only", "evaluated"]
    original_prompt: str
    optimized_prompt: str | None = None
    original_input_tokens: int | None = None
    optimized_input_tokens: int | None = None
    estimated_gross_savings: Decimal | None = None
    optimization_call_cost: Decimal | None = None
    net_savings_after_optimizer_cost: Decimal | None = None
    requirements_validated: bool = False
    savings_are_actual: bool = False
    message: str
    notes: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def actual_savings_require_evaluation(self) -> OptimizationResult:
        if self.savings_are_actual and not (
            self.status == "evaluated" and self.requirements_validated
        ):
            raise ValueError(
                "Savings can be marked actual only after the optimized prompt is evaluated "
                "and the original requirements are checked."
            )
        if self.status != "evaluated" and self.savings_are_actual:
            raise ValueError("An unevaluated result cannot claim actual savings.")
        return self
