"""Rule-based prompt checks.

A measurable finding is something the code can point at, such as a sentence that
occurs twice. A subjective finding is a review hint, such as "this is long".
Length by itself is not treated as inefficiency.

Whitespace cleanup only collapses extra blank lines in prose. It does not strip
trailing spaces, because Markdown uses two trailing spaces as a hard line break.
Text inside fenced code, a whole source-code document, JSON, or XML is left as-is.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

from src.schemas import (
    AnalysisResult,
    Finding,
    FindingKind,
    NormalizationResult,
    Severity,
)

_FENCE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]+")
_CHUNK_SPLIT = re.compile(r"\r?\n---\r?\n")
_TURN = re.compile(r"(?im)^(user|assistant|human|ai|system)\s*:")
_WORD = re.compile(r"\b[\w']+\b", re.UNICODE)
_TABLE_LINE = re.compile(r"^\s*\|.+\|\s*$")
_CODE_HINT = re.compile(
    r"\b(def|class|function|import|return|const|let|var)\b|[{;]\s*$"
)

_STOPWORDS = frozenset(
    "a an the and or of to for in on with your you is are was be this that it as at by from".split()
)
_BOILERPLATE = (
    "you are a helpful assistant",
    "as a large language model",
    "please provide a detailed and comprehensive response",
    "take a deep breath and work step by step",
)
_LONG_PROMPT_WORDS = 500
_LONG_SENTENCE_WORDS = 80
_MIN_DUPLICATE_SENTENCE_WORDS = 5
_MIN_PARAGRAPH_CHARS = 40
_HISTORY_TURNS = 8


@dataclass(frozen=True)
class Segment:
    kind: str
    start: int
    end: int
    text: str


def analyze_prompt(text: str) -> AnalysisResult:
    """Inspect one prompt. An empty prompt has no findings and is not called inefficient."""

    if not isinstance(text, str):
        raise TypeError("Prompt text must be a string.")
    location_note = ""
    if "\r\n" in text or "\r" in text:
        location_note = "Locations are computed after converting line endings to \\n."
    normalized_newlines = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized_newlines.strip() == "":
        return AnalysisResult(
            findings=[],
            summary="The prompt is empty, so there is nothing to analyze.",
            measurable_count=0,
            subjective_count=0,
            location_note=location_note,
        )

    segments = segment_text(normalized_newlines)
    findings: list[Finding] = []
    findings.extend(_duplicate_sentences(normalized_newlines, segments))
    findings.extend(_duplicate_paragraphs(segments))
    findings.extend(_near_duplicate_paragraphs(segments))
    findings.extend(_duplicate_chunks(normalized_newlines))
    findings.extend(_repeated_phrases(segments))
    findings.extend(_boilerplate(segments))
    whitespace = suggest_whitespace_normalization(normalized_newlines)
    if whitespace.changed:
        findings.append(
            Finding(
                issue_type="excessive_blank_lines",
                finding_kind=FindingKind.MEASURABLE_REDUNDANCY,
                severity=Severity.LOW,
                explanation=(
                    "Prose outside code fences contains three or more blank lines in a row. "
                    "The preview collapses those runs to one blank line. "
                    "Formatting inside code fences, tables, JSON, XML, and code-like documents is left unchanged."
                ),
                location="prose regions outside protected blocks",
                suggested_action="Review the whitespace preview. Apply it only if the blank lines were accidental.",
                safe_to_automate=True,
            )
        )
    findings.extend(_trailing_spaces(segments))
    findings.extend(_long_sentences(segments))
    findings.extend(_long_prompt(normalized_newlines))
    findings.extend(_conversation_history(normalized_newlines, segments))
    if any(segment.kind == "protected" for segment in segments):
        findings.append(
            Finding(
                issue_type="protected_formatting",
                finding_kind=FindingKind.SUBJECTIVE_RECOMMENDATION,
                severity=Severity.INFO,
                explanation=(
                    "Some of the text was treated as code, a fenced block, or structured data. "
                    "Repeated lines inside those regions were not flagged, and whitespace there was not rewritten."
                ),
                location=None,
                suggested_action="No change. This note explains why code was left alone.",
                safe_to_automate=False,
            )
        )

    findings = _sorted_findings(findings)
    measurable = sum(1 for finding in findings if finding.finding_kind == FindingKind.MEASURABLE_REDUNDANCY)
    subjective = sum(
        1 for finding in findings if finding.finding_kind == FindingKind.SUBJECTIVE_RECOMMENDATION
    )
    if measurable == 0:
        summary = (
            "No measurable redundancy was found. "
            "A long prompt is not automatically inefficient."
        )
    else:
        summary = (
            f"Found {measurable} measurable redundancy issue(s) and {subjective} subjective suggestion(s). "
            "Measurable means the text is repeated or padded. It does not mean the whole prompt should be deleted."
        )
    return AnalysisResult(
        findings=findings,
        summary=summary,
        measurable_count=measurable,
        subjective_count=subjective,
        whitespace_suggestion=whitespace if whitespace.changed else None,
        location_note=location_note,
    )


def suggest_whitespace_normalization(text: str) -> NormalizationResult:
    """Collapse extra blank lines in prose. Return the original text when nothing safe can change."""

    lf_text = text.replace("\r\n", "\n").replace("\r", "\n")
    segments = segment_text(lf_text)
    if len(segments) == 1 and segments[0].kind == "protected":
        return NormalizationResult(
            original_text=text,
            suggested_text=text,
            changed=False,
            note=(
                "Left unchanged because the text looks like source code, a fenced document, "
                "JSON, or XML. Meaningful formatting was not rewritten."
            ),
        )
    pieces: list[str] = []
    for segment in segments:
        if segment.kind == "protected":
            pieces.append(segment.text)
        else:
            pieces.append(_collapse_blank_lines(segment.text))
    suggested_lf = "".join(pieces)
    changed = suggested_lf != lf_text
    suggested = suggested_lf
    if "\r\n" in text and "\n" not in text.replace("\r\n", ""):
        suggested = suggested_lf.replace("\n", "\r\n")
    note = (
        "Collapsed runs of three or more blank lines in prose to a single blank line. "
        "Trailing spaces were kept because Markdown can use them as hard line breaks. "
        "Code fences and structured documents were not edited."
        if changed
        else "No safe blank-line change was available."
    )
    return NormalizationResult(
        original_text=text,
        suggested_text=suggested if changed else text,
        changed=changed,
        note=note,
    )


def segment_text(text: str) -> list[Segment]:
    """Split a prompt into prose and protected regions. Offsets refer to this string."""

    if _is_structured_document(text):
        return [Segment("protected", 0, len(text), text)]
    if not _FENCE.search(text) and _looks_like_unfenced_code(text):
        return [Segment("protected", 0, len(text), text)]
    segments: list[Segment] = []
    cursor = 0
    for match in _FENCE.finditer(text):
        if match.start() > cursor:
            segments.append(Segment("prose", cursor, match.start(), text[cursor : match.start()]))
        segments.append(Segment("protected", match.start(), match.end(), match.group()))
        cursor = match.end()
    if cursor < len(text):
        segments.append(Segment("prose", cursor, len(text), text[cursor:]))
    if not segments:
        segments.append(Segment("prose", 0, len(text), text))
    return segments


def _collapse_blank_lines(prose: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", prose)


def _is_structured_document(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[0] in "{[":
        try:
            json.loads(stripped)
        except json.JSONDecodeError:
            return False
        return True
    if stripped.startswith("<"):
        try:
            ET.fromstring(stripped)
        except ET.ParseError:
            return False
        return True
    return False


def _looks_like_unfenced_code(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        return False
    codey = 0
    for line in lines:
        if line.startswith("    ") or line.startswith("\t") or _CODE_HINT.search(line):
            codey += 1
    return codey >= 3 and codey / len(lines) >= 0.4


def _duplicate_sentences(text: str, segments: list[Segment]) -> list[Finding]:
    grouped: dict[str, list[tuple[int, int, str]]] = {}
    for segment in segments:
        if segment.kind != "prose":
            continue
        for match in _SENTENCE.finditer(segment.text):
            raw = match.group()
            key = _squash(raw)
            if len(_WORD.findall(key)) < _MIN_DUPLICATE_SENTENCE_WORDS:
                continue
            start = segment.start + match.start()
            end = segment.start + match.end()
            grouped.setdefault(key, []).append((start, end, raw.strip()))
    findings = []
    for copies in grouped.values():
        if len(copies) < 2:
            continue
        start, end, snippet = copies[0]
        words = len(_WORD.findall(copies[0][2]))
        severity = Severity.HIGH if len(copies) >= 3 or words >= 20 else Severity.MEDIUM
        findings.append(
            Finding(
                issue_type="duplicate_sentence",
                finding_kind=FindingKind.MEASURABLE_REDUNDANCY,
                severity=severity,
                explanation=(
                    f"The same sentence appears {len(copies)} times. "
                    "This is measured repetition, not a judgment that the instruction is unimportant. "
                    "A repeated constraint can still be intentional."
                ),
                location=_location(text, start, end, f"{len(copies)} copies"),
                start_char=start,
                end_char=end,
                suggested_action="Compare the copies. Remove one only if it adds no constraint, example, or safety rule.",
                safe_to_automate=False,
            )
        )
    return findings


def _paragraphs(segment: Segment) -> list[tuple[int, int, str]]:
    paragraphs = []
    cursor = 0
    for part in re.split(r"(\n\s*\n)", segment.text):
        if part.strip() and not re.fullmatch(r"\n\s*\n", part):
            start = segment.start + cursor
            paragraphs.append((start, start + len(part), part.strip()))
        cursor += len(part)
    return paragraphs


def _duplicate_paragraphs(segments: list[Segment]) -> list[Finding]:
    grouped: dict[str, list[tuple[int, int]]] = {}
    for segment in segments:
        if segment.kind != "prose":
            continue
        for start, end, raw in _paragraphs(segment):
            key = _squash(raw)
            if len(key) < _MIN_PARAGRAPH_CHARS:
                continue
            grouped.setdefault(key, []).append((start, end))
    findings = []
    for copies in grouped.values():
        if len(copies) < 2:
            continue
        findings.append(
            Finding(
                issue_type="duplicate_paragraph",
                finding_kind=FindingKind.MEASURABLE_REDUNDANCY,
                severity=Severity.HIGH if len(copies) >= 3 else Severity.MEDIUM,
                explanation=(
                    f"The same paragraph appears {len(copies)} times. "
                    "Identical context blocks are a common source of extra input tokens."
                ),
                location=f"{len(copies)} copies; first at characters {copies[0][0]}-{copies[0][1]}",
                start_char=copies[0][0],
                end_char=copies[0][1],
                suggested_action="Keep one copy unless each copy is serving a different instruction.",
                safe_to_automate=False,
            )
        )
    return findings


def _near_duplicate_paragraphs(segments: list[Segment]) -> list[Finding]:
    import difflib

    collected: list[tuple[int, int, str]] = []
    for segment in segments:
        if segment.kind != "prose":
            continue
        collected.extend(_paragraphs(segment))
    collected = [item for item in collected if len(_squash(item[2])) >= 80][:40]
    findings = []
    reported = 0
    for index, (_, _, left) in enumerate(collected):
        for _, _, right in collected[index + 1 :]:
            if _squash(left) == _squash(right):
                continue
            ratio = difflib.SequenceMatcher(a=_squash(left), b=_squash(right)).ratio()
            if ratio < 0.95:
                continue
            reported += 1
            findings.append(
                Finding(
                    issue_type="near_duplicate_paragraph",
                    finding_kind=FindingKind.MEASURABLE_REDUNDANCY,
                    severity=Severity.MEDIUM,
                    explanation=(
                        "Two long paragraphs are almost the same by character overlap. "
                        "The ratio is a heuristic, so confirm that they are actually redundant "
                        "before deleting either one."
                    ),
                    location=f"character overlap {ratio:.2f}",
                    suggested_action="Read both paragraphs. Merge them only if they state the same requirement.",
                    safe_to_automate=False,
                )
            )
            if reported >= 3:
                return findings
    return findings


def _duplicate_chunks(text: str) -> list[Finding]:
    parts = _CHUNK_SPLIT.split(text)
    if len(parts) < 3:
        return []
    grouped: dict[str, int] = Counter()
    for part in parts:
        key = _squash(part)
        if len(key) >= 30:
            grouped[key] += 1
    findings = []
    for key, count in grouped.items():
        if count < 2:
            continue
        findings.append(
            Finding(
                issue_type="duplicate_context_chunk",
                finding_kind=FindingKind.MEASURABLE_REDUNDANCY,
                severity=Severity.HIGH,
                explanation=(
                    f"A context block separated by --- appears {count} times. "
                    "Retrieved documents are sometimes pasted twice. "
                    "This check only sees exact repeats of those blocks."
                ),
                location=f"block starts with: {key[:80]}",
                suggested_action="Keep a single copy of the retrieved block if the copies are identical.",
                safe_to_automate=False,
            )
        )
    return findings


def _repeated_phrases(segments: list[Segment]) -> list[Finding]:
    words: list[str] = []
    for segment in segments:
        if segment.kind != "prose":
            continue
        words.extend(match.group(0).lower() for match in _WORD.finditer(segment.text))
    if len(words) < 5:
        return []
    counts: Counter[tuple[str, ...]] = Counter(
        tuple(words[index : index + 5]) for index in range(len(words) - 4)
    )
    findings = []
    for phrase, count in counts.most_common(12):
        if count < 3:
            break
        if sum(1 for word in phrase if word in _STOPWORDS) >= 4:
            continue
        rendered = " ".join(phrase)
        findings.append(
            Finding(
                issue_type="repeated_phrase",
                finding_kind=FindingKind.MEASURABLE_REDUNDANCY,
                severity=Severity.LOW,
                explanation=(
                    f"The five-word phrase \"{rendered}\" appears {count} times in prose. "
                    "Repeated terminology can be required. This flags the repetition so you can decide."
                ),
                location=f"phrase count {count}",
                suggested_action="Leave domain terms in place. Shorten the phrase only when the repeats are filler.",
                safe_to_automate=False,
            )
        )
        if len(findings) >= 5:
            break
    return findings


def _boilerplate(segments: list[Segment]) -> list[Finding]:
    prose = "\n".join(segment.text for segment in segments if segment.kind == "prose").lower()
    findings = []
    for phrase in _BOILERPLATE:
        if phrase in prose:
            findings.append(
                Finding(
                    issue_type="boilerplate_phrase",
                    finding_kind=FindingKind.SUBJECTIVE_RECOMMENDATION,
                    severity=Severity.INFO,
                    explanation=(
                        f"Found the common filler phrase \"{phrase}\". "
                        "This is a subjective hint. It is not proof that the prompt is wasteful, "
                        "and safety or policy text is not in this list."
                    ),
                    location=phrase,
                    suggested_action="Delete the phrase only if it does not change the task.",
                    safe_to_automate=False,
                )
            )
    return findings


def _trailing_spaces(segments: list[Segment]) -> list[Finding]:
    hits = 0
    for segment in segments:
        if segment.kind != "prose":
            continue
        for line in segment.text.split("\n"):
            if _TABLE_LINE.match(line) or line.startswith("    ") or line.startswith("\t"):
                continue
            if line.endswith(" ") and line.strip():
                hits += 1
    if hits == 0:
        return []
    return [
        Finding(
            issue_type="trailing_spaces",
            finding_kind=FindingKind.SUBJECTIVE_RECOMMENDATION,
            severity=Severity.INFO,
            explanation=(
                f"{hits} prose line(s) end with spaces. Markdown treats two trailing spaces as a hard line break, "
                "so those spaces were not removed."
            ),
            location="prose lines ending in spaces",
            suggested_action="Remove the spaces yourself only when they are not formatting.",
            safe_to_automate=False,
        )
    ]


def _long_sentences(segments: list[Segment]) -> list[Finding]:
    findings = []
    for segment in segments:
        if segment.kind != "prose":
            continue
        for match in _SENTENCE.finditer(segment.text):
            words = _WORD.findall(match.group())
            if len(words) < _LONG_SENTENCE_WORDS:
                continue
            start = segment.start + match.start()
            findings.append(
                Finding(
                    issue_type="long_sentence",
                    finding_kind=FindingKind.SUBJECTIVE_RECOMMENDATION,
                    severity=Severity.INFO,
                    explanation=(
                        f"One sentence has {len(words)} words. "
                        "A long sentence might be splittable. That is a writing suggestion, "
                        "not proof of wasted tokens, and it is not a reason to drop constraints."
                    ),
                    location=f"characters {start}-{start + len(match.group())}",
                    start_char=start,
                    end_char=start + len(match.group()),
                    suggested_action="Split the sentence if it is hard to read. Keep every requirement.",
                    safe_to_automate=False,
                )
            )
            if len(findings) >= 3:
                return findings
    return findings


def _long_prompt(text: str) -> list[Finding]:
    word_count = len(_WORD.findall(text))
    if word_count < _LONG_PROMPT_WORDS:
        return []
    return [
        Finding(
            issue_type="long_prompt",
            finding_kind=FindingKind.SUBJECTIVE_RECOMMENDATION,
            severity=Severity.INFO,
            explanation=(
                f"This prompt has {word_count} words. Length by itself is not inefficiency. "
                "A long specification can be the right prompt. Review it only for material you do not need."
            ),
            location=f"{word_count} words",
            suggested_action="Do not shorten the prompt only to make this notice go away.",
            safe_to_automate=False,
        )
    ]


def _conversation_history(text: str, segments: list[Segment]) -> list[Finding]:
    if len(segments) == 1 and segments[0].kind == "protected":
        return []
    turns = len(_TURN.findall(text))
    if turns < _HISTORY_TURNS:
        return []
    return [
        Finding(
            issue_type="long_conversation_history",
            finding_kind=FindingKind.SUBJECTIVE_RECOMMENDATION,
            severity=Severity.MEDIUM,
            explanation=(
                f"Found {turns} lines that look like User, Assistant, Human, AI, or System turns. "
                "History uses input tokens. Whether older turns can be dropped is a judgment, "
                "not something this check can prove."
            ),
            location=f"{turns} labeled turns",
            suggested_action="Keep turns the model still needs. Do not delete history automatically.",
            safe_to_automate=False,
        )
    ]


def _sorted_findings(findings: list[Finding]) -> list[Finding]:
    severity_rank = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2, Severity.INFO: 3}
    kind_rank = {FindingKind.MEASURABLE_REDUNDANCY: 0, FindingKind.SUBJECTIVE_RECOMMENDATION: 1}
    return sorted(findings, key=lambda finding: (kind_rank[finding.finding_kind], severity_rank[finding.severity]))


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _location(text: str, start: int, end: int, prefix: str) -> str:
    snippet = re.sub(r"\s+", " ", text[start:end]).strip()
    if len(snippet) > 80:
        snippet = snippet[:77] + "..."
    return f"{prefix}; characters {start}-{end}; \"{snippet}\""
