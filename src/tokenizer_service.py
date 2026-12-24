"""Count tokens with the tokenizer that belongs to the selected model.

A plain-text count is the length of the tokenizer's encode() output. An API
request count also includes framing the provider adds around messages. Those
are different numbers. Neither one is the usage field from a billed response.

Character counts and word counts are never returned in token_count. If the
right tokenizer cannot be loaded, the result says the count is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.schemas import (
    ChatMessage,
    CountScope,
    MeasurementMethod,
    ModelPricing,
    TokenCountResult,
    TokenizerBackend,
)
from src.model_registry import ModelRegistry
from src.schemas import ConfigurationError

# OpenAI's public cookbook documents these per-message constants for specific
# snapshots. See:
# https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken
# Newer models are absent from that list on purpose. Guessing their framing
# would present a made-up request size as if it were documented.
_COOKBOOK_URL = "https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken"
_EXACT_OVERHEAD_MODELS = {
    "gpt-3.5-turbo-0125",
    "gpt-4-0314",
    "gpt-4-32k-0314",
    "gpt-4-0613",
    "gpt-4-32k-0613",
    "gpt-4o-mini-2024-07-18",
    "gpt-4o-2024-08-06",
}
_BASE_OVERHEAD_WARNING = (
    "Framing constants come from OpenAI's public tokenizer cookbook "
    f"({_COOKBOOK_URL}). They are not the usage field from an API response."
)


@dataclass(frozen=True)
class OverheadRule:
    assumed_snapshot: str
    tokens_per_message: int
    tokens_per_name: int
    reply_priming_tokens: int
    warning: str


def documented_chat_overhead(model_id: str) -> OverheadRule | None:
    """Return the cookbook framing rule, or None when OpenAI has not published one.

    gpt-4o-mini is checked before gpt-4o, and gpt-4.1 is not treated as gpt-4.
    A substring match would attach the wrong constants.
    """

    if model_id in _EXACT_OVERHEAD_MODELS:
        return OverheadRule(model_id, 3, 1, 3, _BASE_OVERHEAD_WARNING)
    if model_id.startswith("gpt-4o-mini"):
        return OverheadRule(
            "gpt-4o-mini-2024-07-18",
            3,
            1,
            3,
            _BASE_OVERHEAD_WARNING
            + " This alias uses the constants published for gpt-4o-mini-2024-07-18.",
        )
    if model_id.startswith("gpt-4o"):
        return OverheadRule(
            "gpt-4o-2024-08-06",
            3,
            1,
            3,
            _BASE_OVERHEAD_WARNING
            + " This alias uses the constants published for gpt-4o-2024-08-06.",
        )
    if model_id.startswith("gpt-3.5-turbo"):
        return OverheadRule(
            "gpt-3.5-turbo-0125",
            3,
            1,
            3,
            _BASE_OVERHEAD_WARNING
            + " This alias uses the constants published for gpt-3.5-turbo-0125.",
        )
    if model_id == "gpt-4" or (model_id.startswith("gpt-4-") and not model_id.startswith("gpt-4o")):
        return OverheadRule(
            "gpt-4-0613",
            3,
            1,
            3,
            _BASE_OVERHEAD_WARNING + " This alias uses the constants published for gpt-4-0613.",
        )
    return None


def apply_message_overhead(messages: list[ChatMessage], encode: Callable[[str], list], rule: OverheadRule) -> int:
    """Cookbook formula: encode every message field, then add fixed framing tokens."""

    total = 0
    for message in messages:
        total += rule.tokens_per_message
        total += len(encode(message.role))
        total += len(encode(message.content))
        if message.name:
            total += len(encode(message.name))
            total += rule.tokens_per_name
    total += rule.reply_priming_tokens
    return total


def field_token_count(messages: list[ChatMessage], encode: Callable[[str], list]) -> int:
    """Tokens in role, content, and name, with no framing constants added."""

    total = 0
    for message in messages:
        total += len(encode(message.role))
        total += len(encode(message.content))
        if message.name:
            total += len(encode(message.name))
    return total


def resolve_tiktoken_encoding(model_id: str, configured_encoding: str | None, for_model, get_encoding):
    """Pick an encoding, preferring tiktoken's own model map over the config name."""

    warnings: list[str] = []
    try:
        encoding = for_model(model_id)
    except KeyError:
        if not configured_encoding:
            raise
        encoding = get_encoding(configured_encoding)
        warnings.append(
            "tiktoken has no built-in mapping for this model id. "
            f"The count uses the encoding named in the pricing config ({configured_encoding})."
        )
        return encoding, configured_encoding, warnings
    name = getattr(encoding, "name", None) or configured_encoding or "unknown"
    if configured_encoding and name != configured_encoding:
        warnings.append(
            f"Pricing config lists encoding {configured_encoding}, but tiktoken maps this model "
            f"to {name}. This count uses {name}."
        )
    return encoding, name, warnings


def loading_side_effect_note(model: ModelPricing) -> str:
    """Tell the user what may be downloaded. Prompts are not part of that download."""

    if model.tokenizer_backend == TokenizerBackend.TIKTOKEN:
        return (
            "The first time this OpenAI encoding is used, tiktoken may download a small public "
            "encoding file. Your prompt stays on this machine and is not sent as an API request."
        )
    if model.tokenizer_backend == TokenizerBackend.TRANSFORMERS:
        return (
            "The first time this tokenizer is used, Hugging Face tokenizer files may be downloaded. "
            "Model weights are not downloaded. Your prompt is not uploaded."
        )
    if model.tokenizer_backend == TokenizerBackend.GOOGLE_GENAI_LOCAL:
        return (
            "If the optional Google local tokenizer is installed, its first use may download a small "
            "tokenizer asset. This app does not send the prompt to the Gemini API."
        )
    return (
        "This model has no local tokenizer in this app. Nothing is sent to the provider. "
        "Enter a token count from the provider's own counter if you need a cost."
    )


class TokenizerService:
    def __init__(
        self,
        registry: ModelRegistry,
        resolve_tiktoken: Callable | None = None,
        hf_factory: Callable | None = None,
        gemini_factory: Callable | None = None,
    ) -> None:
        self.registry = registry
        self._resolve_tiktoken = resolve_tiktoken or _default_resolve_tiktoken
        self._hf_factory = hf_factory or _default_hf_factory
        self._gemini_factory = gemini_factory or _default_gemini_factory
        self._tiktoken_cache: dict[tuple, tuple] = {}
        self._hf_cache: dict[str, object] = {}
        self._gemini_cache: dict[str, object] = {}

    def count_text(self, text: str, model_id: str) -> TokenCountResult:
        if not isinstance(text, str):
            return self._unavailable(model_id, TokenizerBackend.UNAVAILABLE, "Prompt text must be a string.")
        model, error = self._model_or_error(model_id)
        if error is not None:
            return error
        assert model is not None
        try:
            if model.tokenizer_backend == TokenizerBackend.TIKTOKEN:
                encoding, name, warnings = self._tiktoken_for(model)
                token_ids, special_warning = _encode_tiktoken(encoding, text)
                if special_warning:
                    warnings = [*warnings, special_warning]
                return self._success(
                    model,
                    token_ids_len=len(token_ids),
                    tokenizer_id=name,
                    method=MeasurementMethod.EXACT_LOCAL,
                    scope=CountScope.PLAIN_TEXT,
                    warnings=warnings,
                    plain_text_tokens=len(token_ids),
                )
            if model.tokenizer_backend == TokenizerBackend.TRANSFORMERS:
                tokenizer, name, warnings = self._hf_for(model)
                token_ids = _encode_hf(tokenizer, text)
                warnings = [
                    *warnings,
                    "Special tokens were not added. A hosted chat API can add a chat template, "
                    "BOS or EOS tokens, and tool schemas that are not in this plain-text count.",
                ]
                return self._success(
                    model,
                    token_ids_len=len(token_ids),
                    tokenizer_id=name,
                    method=MeasurementMethod.EXACT_LOCAL,
                    scope=CountScope.PLAIN_TEXT,
                    warnings=warnings,
                    plain_text_tokens=len(token_ids),
                )
            if model.tokenizer_backend == TokenizerBackend.GOOGLE_GENAI_LOCAL:
                counter = self._gemini_for(model)
                count = _count_gemini(counter, text)
                return self._success(
                    model,
                    token_ids_len=count,
                    tokenizer_id=model.model_id,
                    method=MeasurementMethod.EXPERIMENTAL_LOCAL,
                    scope=CountScope.PLAIN_TEXT,
                    warnings=[
                        "Google's local tokenizer is experimental and text-only. "
                        "It can differ from billed usage for tools, images, audio, cached content, "
                        "and thinking tokens."
                    ],
                    plain_text_tokens=count,
                )
            return self._unavailable(
                model.model_id,
                TokenizerBackend.UNAVAILABLE,
                model.notes,
            )
        except Exception as exc:
            return self._unavailable(
                model.model_id,
                model.tokenizer_backend,
                f"Could not count tokens with {model.tokenizer_backend.value}: {exc}",
            )

    def count_chat_request(self, messages: list[ChatMessage] | list[dict], model_id: str) -> TokenCountResult:
        """Count a text-only chat request.

        When a published framing formula exists, the result is a documented
        estimate of the request. Otherwise the result stays a plain-text count
        of the message fields and says that API framing was not applied.
        """

        try:
            parsed = [_coerce_message(message) for message in messages]
        except (TypeError, ValueError) as exc:
            return self._unavailable(model_id, TokenizerBackend.UNAVAILABLE, str(exc))
        model, error = self._model_or_error(model_id)
        if error is not None:
            return error
        assert model is not None
        if not parsed:
            return self._success(
                model,
                token_ids_len=0,
                tokenizer_id=model.tokenizer_encoding,
                method=MeasurementMethod.EXACT_LOCAL,
                scope=CountScope.PLAIN_TEXT,
                warnings=["No messages were provided, so the count is 0."],
                plain_text_tokens=0,
                overhead_tokens=0,
            )
        plain = self.count_text("".join(message.content for message in parsed), model_id)
        try:
            if model.tokenizer_backend == TokenizerBackend.TIKTOKEN:
                return self._count_tiktoken_chat(model, parsed, plain)
            if model.tokenizer_backend == TokenizerBackend.TRANSFORMERS:
                return self._count_hf_chat(model, parsed, plain)
        except Exception as exc:
            return self._unavailable(
                model.model_id,
                model.tokenizer_backend,
                f"Could not count the chat request: {exc}",
            )
        return self._unavailable(
            model.model_id,
            model.tokenizer_backend,
            "No local chat-request counter is available for this model. "
            "The plain-text count, if you requested one separately, is not an API request count. "
            "Character length and word length were not used as substitutes.",
        )

    def _count_tiktoken_chat(
        self,
        model: ModelPricing,
        messages: list[ChatMessage],
        plain: TokenCountResult,
    ) -> TokenCountResult:
        encoding, name, load_warnings = self._tiktoken_for(model)
        encode = lambda text: _encode_tiktoken(encoding, text)[0]  # noqa: E731
        fields = field_token_count(messages, encode)
        rule = documented_chat_overhead(model.model_id)
        if rule is None:
            return self._success(
                model,
                token_ids_len=fields,
                tokenizer_id=name,
                method=MeasurementMethod.EXACT_LOCAL,
                scope=CountScope.PLAIN_TEXT,
                warnings=[
                    *load_warnings,
                    "No published per-message overhead formula is configured for this model. "
                    "This is a plain-text count of the role, content, and name fields, not an API request count.",
                    *plain.warnings,
                ],
                plain_text_tokens=plain.plain_text_tokens,
                overhead_tokens=0,
            )
        total = apply_message_overhead(messages, encode, rule)
        return self._success(
            model,
            token_ids_len=total,
            tokenizer_id=name,
            method=MeasurementMethod.DOCUMENTED_REQUEST_ESTIMATE,
            scope=CountScope.API_REQUEST,
            warnings=[*load_warnings, rule.warning],
            plain_text_tokens=plain.plain_text_tokens,
            overhead_tokens=total - fields,
        )

    def _count_hf_chat(
        self,
        model: ModelPricing,
        messages: list[ChatMessage],
        plain: TokenCountResult,
    ) -> TokenCountResult:
        tokenizer, name, load_warnings = self._hf_for(model)
        payload = [message.model_dump(exclude_none=True) for message in messages]
        template = getattr(tokenizer, "apply_chat_template", None)
        if not callable(template):
            return self._success(
                model,
                token_ids_len=plain.token_count or 0,
                tokenizer_id=name,
                method=MeasurementMethod.EXACT_LOCAL,
                scope=CountScope.PLAIN_TEXT,
                warnings=[
                    *load_warnings,
                    "This tokenizer has no chat template. The number is a plain-text count of the "
                    "message contents, not an API request count.",
                ],
                plain_text_tokens=plain.plain_text_tokens,
                overhead_tokens=0,
            )
        token_ids = template(payload, tokenize=True, add_generation_prompt=False)
        return self._success(
            model,
            token_ids_len=len(token_ids),
            tokenizer_id=name,
            method=MeasurementMethod.LOCAL_CHAT_TEMPLATE,
            scope=CountScope.API_REQUEST,
            warnings=[
                *load_warnings,
                "Counted with the tokenizer's local chat template. "
                "A hosted API can still bill a different number.",
            ],
            plain_text_tokens=plain.plain_text_tokens,
            overhead_tokens=None,
        )

    def _tiktoken_for(self, model: ModelPricing):
        key = ("tiktoken", model.model_id, model.tokenizer_encoding)
        cached = self._tiktoken_cache.get(key)
        if cached is not None:
            return cached
        encoding, name, warnings = self._resolve_tiktoken(model.model_id, model.tokenizer_encoding)
        cached = (encoding, name, warnings)
        self._tiktoken_cache[key] = cached
        return cached

    def _hf_for(self, model: ModelPricing):
        repo_id = model.tokenizer_encoding or model.model_id
        if repo_id not in self._hf_cache:
            self._hf_cache[repo_id] = self._hf_factory(repo_id)
        return self._hf_cache[repo_id], repo_id, []

    def _gemini_for(self, model: ModelPricing):
        if model.model_id not in self._gemini_cache:
            self._gemini_cache[model.model_id] = self._gemini_factory(model.model_id)
        return self._gemini_cache[model.model_id]

    def _model_or_error(self, model_id: str) -> tuple[ModelPricing | None, TokenCountResult | None]:
        try:
            return self.registry.get(model_id), None
        except ConfigurationError as exc:
            return None, self._unavailable(model_id, TokenizerBackend.UNAVAILABLE, str(exc))

    def _success(
        self,
        model: ModelPricing,
        token_ids_len: int,
        tokenizer_id: str | None,
        method: MeasurementMethod,
        scope: CountScope,
        warnings: list[str],
        plain_text_tokens: int | None,
        overhead_tokens: int | None = None,
    ) -> TokenCountResult:
        return TokenCountResult(
            model_id=model.model_id,
            success=True,
            token_count=token_ids_len,
            tokenizer_id=tokenizer_id,
            tokenizer_backend=model.tokenizer_backend,
            measurement_method=method,
            count_scope=scope,
            is_provider_reported=False,
            warnings=warnings,
            overhead_tokens=overhead_tokens,
            plain_text_tokens=plain_text_tokens,
        )

    def _unavailable(self, model_id: str, backend: TokenizerBackend, message: str) -> TokenCountResult:
        detail = message.strip()
        if "not a token count" not in detail.lower():
            detail = (
                f"{detail} This result is not a token count. "
                "Character length and word length were not used as substitutes."
            )
        return TokenCountResult(
            model_id=model_id,
            success=False,
            token_count=None,
            tokenizer_id=None,
            tokenizer_backend=backend,
            measurement_method=MeasurementMethod.UNAVAILABLE,
            count_scope=CountScope.PLAIN_TEXT,
            is_provider_reported=False,
            error_message=detail,
        )


def _coerce_message(message: ChatMessage | dict) -> ChatMessage:
    if isinstance(message, ChatMessage):
        parsed = message
    elif isinstance(message, dict):
        parsed = ChatMessage.model_validate(message)
    else:
        raise TypeError("Each chat message must be a ChatMessage or a dict with role and content.")
    if not isinstance(parsed.content, str):
        raise TypeError("Only plain-text message content is supported.")
    return parsed


def _encode_tiktoken(encoding, text: str) -> tuple[list, str | None]:
    try:
        return list(encoding.encode(text)), None
    except Exception:
        try:
            return list(encoding.encode(text, disallowed_special=())), (
                "The text contains special tokens. They were included in the local count. "
                "An API may treat them differently."
            )
        except Exception:
            raise


def _encode_hf(tokenizer, text: str) -> list:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        encoded = tokenizer(text, add_special_tokens=False)
        return list(encoded["input_ids"])


def _count_gemini(counter, text: str) -> int:
    if hasattr(counter, "count_tokens"):
        result = counter.count_tokens(text)
    else:
        result = counter(text)
    if isinstance(result, int):
        return result
    total = getattr(result, "total_tokens", None)
    if total is None and isinstance(result, dict):
        total = result.get("total_tokens")
    if total is None:
        raise TypeError("Gemini tokenizer did not return total_tokens.")
    return int(total)


def _default_resolve_tiktoken(model_id: str, configured_encoding: str | None):
    import tiktoken

    return resolve_tiktoken_encoding(
        model_id,
        configured_encoding,
        tiktoken.encoding_for_model,
        tiktoken.get_encoding,
    )


def _default_hf_factory(repo_id: str):
    from transformers import AutoTokenizer

    # Tokenizer files only. from_pretrained on a tokenizer does not download weights.
    return AutoTokenizer.from_pretrained(repo_id, use_fast=True)


def _default_gemini_factory(model_id: str):
    try:
        from google.genai.local_tokenizer import LocalTokenizer
    except ImportError as exc:
        raise ImportError(
            "The optional Google local tokenizer is not installed. "
            "This app will not approximate Gemini tokens with another model's tokenizer."
        ) from exc
    return LocalTokenizer(model_name=model_id)
