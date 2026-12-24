"""Load and look up model pricing.

Prices live in configs/model_pricing.json. The Python modules do not contain
their own copy of the rate card. A snapshot is a number copied from a public
page on a recorded date. It is not a live feed, and it is not an invoice.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from src.project_paths import DEFAULT_PRICING_PATH
from src.schemas import ConfigurationError, ModelPricing, PricingCatalog, PricingStatus

STALE_AFTER_DAYS = 90
_PRICE_KEYS = (
    "input_price_per_million",
    "output_price_per_million",
    "cached_input_price_per_million",
    "cache_write_price_per_million",
)


class ModelRegistry:
    def __init__(self, catalog: PricingCatalog) -> None:
        self.catalog = catalog
        self._by_id = {model.model_id: model for model in catalog.models}

    @classmethod
    def load(cls, path: Path | None = None) -> ModelRegistry:
        pricing_path = Path(path) if path is not None else DEFAULT_PRICING_PATH
        if not pricing_path.is_file():
            raise ConfigurationError(f"Pricing file not found: {pricing_path}")
        try:
            raw_text = pricing_path.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Pricing file is not valid JSON: {exc}") from exc
        except OSError as exc:
            raise ConfigurationError(f"Could not read pricing file: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigurationError("Pricing file must contain a JSON object.")
        _reject_float_prices(raw)
        try:
            catalog = PricingCatalog.model_validate(raw)
        except ValidationError as exc:
            raise ConfigurationError(f"Pricing file failed validation:\n{exc}") from exc
        return cls(catalog)

    @classmethod
    def from_models(
        cls,
        models: list[ModelPricing],
        disclaimer: str = "Test catalog. These rates are fixtures, not a provider bill.",
        verified_on: str = "2026-10-11",
    ) -> ModelRegistry:
        catalog = PricingCatalog(
            schema_version=1,
            disclaimer=disclaimer,
            verified_on=verified_on,
            models=models,
        )
        return cls(catalog)

    @property
    def disclaimer(self) -> str:
        return self.catalog.disclaimer

    @property
    def verified_on(self) -> str:
        return self.catalog.verified_on

    def list_models(self, provider: str | None = None) -> list[ModelPricing]:
        models = list(self.catalog.models)
        if provider is None:
            return models
        return [model for model in models if model.provider == provider]

    def providers(self) -> list[str]:
        return sorted({model.provider for model in self.catalog.models})

    def get(self, model_id: str) -> ModelPricing:
        try:
            return self._by_id[model_id]
        except KeyError as exc:
            known = ", ".join(sorted(self._by_id))
            raise ConfigurationError(
                f"Unknown model_id {model_id!r}. Configured models: {known}"
            ) from exc

    def require(self, model_id: str) -> ModelPricing:
        """Lookup that returns a result-style message through ConfigurationError."""

        return self.get(model_id)


def is_pricing_stale(
    date_last_verified: str | None,
    today: date | None = None,
    stale_after_days: int = STALE_AFTER_DAYS,
) -> bool:
    """True when a recorded check date is older than the reminder window.

    The window is a reminder to re-read the provider page. It is not evidence
    that the price changed.
    """

    if not date_last_verified:
        return False
    checked = datetime.strptime(date_last_verified, "%Y-%m-%d").date()
    current = today or date.today()
    return (current - checked).days > stale_after_days


def replace_rates(
    model: ModelPricing,
    input_price_per_million: Decimal,
    output_price_per_million: Decimal,
    cached_input_price_per_million: Decimal | None,
    cache_write_price_per_million: Decimal | None,
    note: str | None = None,
    entered_on: date | None = None,
) -> ModelPricing:
    """Return a copy whose rates are labeled user-provided.

    The original snapshot object is left unchanged.
    """

    entered = (entered_on or date.today()).isoformat()
    detail = note or (
        "Entered by the user for this calculation. "
        "These rates replace the configured snapshot and were not re-checked against the provider."
    )
    return model.model_copy(
        update={
            "input_price_per_million": input_price_per_million,
            "output_price_per_million": output_price_per_million,
            "cached_input_price_per_million": cached_input_price_per_million,
            "cache_write_price_per_million": cache_write_price_per_million,
            "pricing_status": PricingStatus.USER_PROVIDED,
            "pricing_source_url": None,
            "date_last_verified": entered,
            "price_tier": "user_provided",
            "notes": detail,
        }
    )


def registry_to_json_dict(registry: ModelRegistry) -> dict:
    """Serialize prices as strings so a round trip does not create JSON floats."""

    payload = registry.catalog.model_dump(mode="python")
    for model in payload["models"]:
        for key in _PRICE_KEYS:
            value = model.get(key)
            if isinstance(value, Decimal):
                model[key] = format(value, "f")
        status = model.get("pricing_status")
        backend = model.get("tokenizer_backend")
        if hasattr(status, "value"):
            model["pricing_status"] = status.value
        if hasattr(backend, "value"):
            model["tokenizer_backend"] = backend.value
    return payload


def _reject_float_prices(raw: dict) -> None:
    models = raw.get("models")
    if not isinstance(models, list):
        return
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            continue
        for key in _PRICE_KEYS:
            if isinstance(model.get(key), float):
                model_id = model.get("model_id", f"index {index}")
                raise ConfigurationError(
                    f"{model_id}: {key} is a JSON float. Use a string such as \"0.15\" "
                    "so the rate is not stored as a binary approximation."
                )
