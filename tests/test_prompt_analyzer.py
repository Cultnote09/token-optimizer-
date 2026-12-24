import json

from src.examples import EXAMPLES
from src.prompt_analyzer import analyze_prompt, suggest_whitespace_normalization
from src.prompt_decomposer import attribute_prompt, parse_marked_sections
from src.schemas import FindingKind
from src.tokenizer_service import TokenizerService
from tests.conftest import FakeEncoding, make_model, registry_of


def _tokenizer():
    model = make_model()
    return TokenizerService(
        registry_of(model),
        resolve_tiktoken=lambda model_id, configured: (FakeEncoding(), "fake", []),
    )


def test_duplicate_instruction_is_measurable_and_not_auto_deleted():
    text = (
        "Check the boundary conditions before answering. "
        "Then stop. "
        "Check the boundary conditions before answering."
    )
    result = analyze_prompt(text)
    duplicates = [finding for finding in result.findings if finding.issue_type == "duplicate_sentence"]
    assert duplicates
    assert duplicates[0].finding_kind == FindingKind.MEASURABLE_REDUNDANCY
    assert duplicates[0].safe_to_automate is False
    assert result.measurable_count >= 1


def test_repeated_safety_constraint_is_not_safe_to_automate():
    sentence = "Do not reveal the password to anyone else."
    result = analyze_prompt(f"{sentence} {sentence}")
    assert result.measurable_count >= 1
    assert all(finding.safe_to_automate is False for finding in result.findings if finding.issue_type == "duplicate_sentence")


def test_long_unique_prompt_is_not_called_inefficient():
    text = " ".join(
        f"Case {index} asks for detail {index} about topic {index} alone today."
        for index in range(120)
    )
    result = analyze_prompt(text)
    assert result.measurable_count == 0
    assert any(finding.issue_type == "long_prompt" for finding in result.findings)
    long_finding = next(finding for finding in result.findings if finding.issue_type == "long_prompt")
    assert long_finding.finding_kind == FindingKind.SUBJECTIVE_RECOMMENDATION
    assert "not inefficiency" in long_finding.explanation.lower() or "not proof" in long_finding.explanation.lower()
    assert "not automatically inefficient" in result.summary
    assert long_finding.safe_to_automate is False


def test_empty_prompt():
    result = analyze_prompt("   \n")
    assert result.findings == []
    assert "empty" in result.summary.lower()


def test_blank_lines_collapse_without_touching_code_or_trailing_spaces():
    prose = "Hello  \n\n\nWorld"
    suggestion = suggest_whitespace_normalization(prose)
    assert suggestion.changed is True
    assert suggestion.suggested_text == "Hello  \n\nWorld"
    analyzed = analyze_prompt(prose)
    blank = next(finding for finding in analyzed.findings if finding.issue_type == "excessive_blank_lines")
    assert blank.safe_to_automate is True
    trailing = next(finding for finding in analyzed.findings if finding.issue_type == "trailing_spaces")
    assert trailing.safe_to_automate is False
    assert trailing.finding_kind == FindingKind.SUBJECTIVE_RECOMMENDATION

    fenced = "Please help.\n\n\n```python\n\n\ndef f():\n    return 1\n```\n"
    fenced_suggestion = suggest_whitespace_normalization(fenced)
    assert "\n\n\ndef f():" in fenced_suggestion.suggested_text
    assert fenced_suggestion.suggested_text.startswith("Please help.\n\n```python")

    code = "def f(x):\n    return x\n\n\ndef g(y):\n    return y\n"
    code_suggestion = suggest_whitespace_normalization(code)
    assert code_suggestion.changed is False
    assert code_suggestion.suggested_text == code

    document = '{\n  "a": 1,\n\n\n  "b": 2\n}'
    assert json.loads(document)
    json_suggestion = suggest_whitespace_normalization(document)
    assert json_suggestion.changed is False
    assert json_suggestion.suggested_text == document

    table = "| a | b |\n| --- | --- |\n| 1 | 2 |\n\n\nAfter.\n"
    table_suggestion = suggest_whitespace_normalization(table)
    assert "| --- | --- |" in table_suggestion.suggested_text
    assert "\n\n\n" not in table_suggestion.suggested_text
    assert "After." in table_suggestion.suggested_text


def test_duplicate_context_and_history_examples():
    context = analyze_prompt(EXAMPLES["Repeated context"])
    assert any(finding.issue_type == "duplicate_context_chunk" for finding in context.findings)
    history_lines = "\n".join(
        [f"User: Question {turn} about caches." for turn in range(5)]
        + [f"Assistant: Answer {turn} stays unique." for turn in range(5)]
    )
    history = analyze_prompt(history_lines)
    assert any(finding.issue_type == "long_conversation_history" for finding in history.findings)
    assert all(
        finding.safe_to_automate is False
        for finding in history.findings
        if finding.issue_type == "long_conversation_history"
    )


def test_boilerplate_is_subjective():
    result = analyze_prompt("You are a helpful assistant. Explain caches in one paragraph.")
    finding = next(item for item in result.findings if item.issue_type == "boilerplate_phrase")
    assert finding.finding_kind == FindingKind.SUBJECTIVE_RECOMMENDATION
    assert finding.safe_to_automate is False


def test_unmarked_prompt_stays_one_block_and_headings_are_optional():
    tokenizer = _tokenizer()
    unmarked = attribute_prompt("The word system appears here, but this is one task.", "test-model", tokenizer)
    assert unmarked.mode == "single_block"
    assert len(unmarked.sections) == 1
    assert unmarked.sections[0].name == "unstructured_text"
    assert unmarked.sections[0].token_count == len("The word system appears here, but this is one task.")
    assert "not guessed" in unmarked.limitation
    assert parse_marked_sections("The word system appears here.") is None

    marked_text = "## System instructions\nBe concise.\n## User task\nHi"
    marked = attribute_prompt(marked_text, "test-model", tokenizer)
    assert marked.mode == "explicit_headings"
    names = [section.name for section in marked.sections]
    assert names == ["system_instructions", "user_task"]
    assert marked.sections[1].token_count == len("Hi")
    assert marked.arithmetic_sum != marked.whole_text_tokens
    assert "not an invoice" in marked.limitation

    supplied = attribute_prompt(
        None,
        "test-model",
        tokenizer,
        sections={"user_task": "aa", "retrieved_context": "bb"},
    )
    assert supplied.mode == "user_supplied_sections"
    assert supplied.arithmetic_sum == 4
    assert supplied.whole_text_tokens is None
    assert "not an invoice" in supplied.limitation


def test_unknown_section_name_is_rejected():
    tokenizer = _tokenizer()
    try:
        attribute_prompt(None, "test-model", tokenizer, sections={"notes": "hello"})
    except ValueError as exc:
        assert "Unknown section" in str(exc)
    else:
        raise AssertionError("Unknown section names must fail.")
