"""Attribute tokens to sections the user marked.

If the paste has no recognized headings and the caller did not pass sections,
the whole text is one block. The app does not invent a system-prompt versus
user-task split from an unmarked paragraph.

The sum of section counts can differ from a provider bill. Providers add
message framing, tool schemas, and special tokens that are not inside the sections.
"""

from __future__ import annotations

import re

from src.schemas import SectionAttribution, SectionCount
from src.tokenizer_service import TokenizerService

SECTION_ORDER = (
    "system_instructions",
    "user_task",
    "conversation_history",
    "retrieved_context",
    "tool_output",
    "examples_and_formatting",
    "unstructured_text",
)

_HEADING_TO_SECTION = {
    "system instructions": "system_instructions",
    "system prompt": "system_instructions",
    "user task": "user_task",
    "conversation history": "conversation_history",
    "retrieved context": "retrieved_context",
    "tool output": "tool_output",
    "examples": "examples_and_formatting",
    "examples and formatting": "examples_and_formatting",
    "formatting requirements": "examples_and_formatting",
}
_HEADING = re.compile(r"(?m)^#{1,3}\s+(.+?)\s*$")

_LIMITATION = (
    "These are section-level plain-text counts. "
    "They can differ from the provider's billed usage because an API request may add "
    "message framing, tool schemas, special tokens, or other overhead. "
    "The arithmetic sum is not an invoice line."
)


def attribute_prompt(
    text: str | None,
    model_id: str,
    tokenizer: TokenizerService,
    sections: dict[str, str] | None = None,
) -> SectionAttribution:
    """Count either caller-supplied sections, explicit Markdown headings, or one block."""

    if sections is not None:
        cleaned = _validate_sections(sections)
        counted = [_count_named(name, body, model_id, tokenizer) for name, body in cleaned]
        return SectionAttribution(
            mode="user_supplied_sections",
            sections=counted,
            arithmetic_sum=_sum_counts(counted),
            whole_text_tokens=None,
            limitation=(
                _LIMITATION
                + " The original paste was not reconstructed, so there is no whole-text total to compare. "
                + "Heading lines you did not put inside a section are not included."
            ),
        )

    if not isinstance(text, str):
        raise TypeError("Prompt text must be a string when sections are not supplied.")
    parsed = parse_marked_sections(text)
    if parsed is None:
        only = _count_named("unstructured_text", text, model_id, tokenizer)
        return SectionAttribution(
            mode="single_block",
            sections=[only],
            arithmetic_sum=only.token_count,
            whole_text_tokens=only.token_count,
            limitation=(
                _LIMITATION
                + " The paste had no recognized section headings, so it was counted as one block. "
                + "Component boundaries were not guessed."
            ),
        )
    counted = [_count_named(name, body, model_id, tokenizer) for name, body in parsed]
    whole = _count_named("whole_paste", text, model_id, tokenizer)
    return SectionAttribution(
        mode="explicit_headings",
        sections=counted,
        arithmetic_sum=_sum_counts(counted),
        whole_text_tokens=whole.token_count,
        limitation=(
            _LIMITATION
            + " Heading lines are not part of the section bodies, so the arithmetic sum can differ "
            + "from the plain-text count of the whole paste. Neither number is the billed API usage."
        ),
    )


def parse_marked_sections(text: str) -> list[tuple[str, str]] | None:
    """Split on headings such as '## System instructions'. Return None if none match.

    Bare words like 'system' inside a sentence are not headings. Only Markdown
    heading lines are recognized, which keeps an unmarked prompt as one block.
    """

    matches = list(_HEADING.finditer(text))
    if not matches:
        return None
    recognized = []
    for match in matches:
        key = _HEADING_TO_SECTION.get(match.group(1).strip().lower())
        if key is not None:
            recognized.append(match)
    if not recognized:
        return None
    grouped: dict[str, list[str]] = {}
    for index, match in enumerate(recognized):
        name = _HEADING_TO_SECTION[match.group(1).strip().lower()]
        body_start = match.end()
        body_end = recognized[index + 1].start() if index + 1 < len(recognized) else len(text)
        grouped.setdefault(name, []).append(text[body_start:body_end].strip())
    ordered = []
    for name in SECTION_ORDER:
        if name in grouped:
            ordered.append((name, "\n\n".join(part for part in grouped[name] if part)))
    return ordered


def _validate_sections(sections: dict[str, str]) -> list[tuple[str, str]]:
    unknown = [key for key in sections if key not in SECTION_ORDER]
    if unknown:
        allowed = ", ".join(SECTION_ORDER)
        raise ValueError(f"Unknown section name(s): {', '.join(unknown)}. Allowed names: {allowed}.")
    pairs = []
    for name in SECTION_ORDER:
        if name not in sections:
            continue
        body = sections[name]
        if not isinstance(body, str):
            raise TypeError(f"Section {name} must be a string.")
        pairs.append((name, body))
    if not pairs:
        raise ValueError("Provide at least one section. An empty map is not a prompt breakdown.")
    return pairs


def _count_named(name: str, body: str, model_id: str, tokenizer: TokenizerService) -> SectionCount:
    result = tokenizer.count_text(body, model_id)
    return SectionCount(
        name=name,
        token_count=result.token_count,
        tokenizer_id=result.tokenizer_id,
        measurement_method=result.measurement_method,
        success=result.success,
        warnings=list(result.warnings),
        error_message=result.error_message,
        assurance_label=result.assurance_label,
    )


def _sum_counts(sections: list[SectionCount]) -> int | None:
    if not sections or any(section.token_count is None for section in sections):
        return None
    return sum(section.token_count or 0 for section in sections)
