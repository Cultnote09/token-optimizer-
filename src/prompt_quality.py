"""Measured prompt quality score (0-100).

The score is a fixed rubric over text features and the rule-based review. It is
not a model-generated rating. Each dimension starts from a documented base and
adds or removes fixed points for things the code can point at (a number, a
constraint, a detected contradiction). The overall score is the weighted mean.

Weights sum to 100:
    clarity 20, specificity 15, structure 15, context relevance 15,
    constraint quality 10, output definition 10, redundancy efficiency 10,
    reliability safeguards 5.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from src.prompt_analyzer import segment_text
from src.prompt_review import (
    PromptReview,
    _CONSTRAINT_RE,
    _FORMAT_RE,
    _OUTPUT_VERB_RE,
    _word_count,
    review_prompt,
)

WEIGHTS = {
    "clarity": 20,
    "specificity": 15,
    "structure": 15,
    "context_relevance": 15,
    "constraint_quality": 10,
    "output_definition": 10,
    "redundancy_efficiency": 10,
    "reliability_safeguards": 5,
}

LABELS = {
    "clarity": "Clarity",
    "specificity": "Specificity",
    "structure": "Structure",
    "context_relevance": "Context relevance",
    "constraint_quality": "Constraint quality",
    "output_definition": "Output definition",
    "redundancy_efficiency": "Redundancy efficiency",
    "reliability_safeguards": "Reliability safeguards",
}

_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/]\d+)*\b")
_EXAMPLE_RE = re.compile(r"(?i)\b(for example|e\.g\.|such as|example:)\b")
_GUARD_RE = re.compile(
    r"(?i)\b(?:do not|don't|never)\s+(?:fabricate|invent|make up|guess)\b|"
    r"\bif (?:you are )?(?:unsure|uncertain|not sure)\b|\bsay (?:that )?you (?:do not|don't) know\b|"
    r"\bonly use (?:the )?(?:provided|given)\b|\bbased (?:only )?on\b|\bcite\b|\bsource\b|"
    r"\bnever change\b|\bdo not change\b|\bmust keep\b|\bpreserve\b"
)
_SECURITY_THREATS = {
    "override_instruction",
    "system_prompt_leak",
    "secret_access",
    "restriction_bypass",
    "role_hijack",
    "embedded_in_untrusted_content",
}


class DimensionScore(BaseModel):
    key: str
    label: str
    weight: int
    score: float
    reasons: list[str] = Field(default_factory=list)


class QualityScore(BaseModel):
    overall: float
    dimensions: list[DimensionScore] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    note: str = "Rule-based rubric. It is not a model-generated rating and not proof of answer quality."


def _clamp(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 1)


def _check_status(review: PromptReview, check_id: str) -> str | None:
    for check in review.clarity.checks:
        if check.id == check_id:
            return check.status
    return None


def _structure_present(review: PromptReview) -> set[str]:
    return set(review.structure.present)


def _score_clarity(text: str, review: PromptReview) -> tuple[float, list[str]]:
    score = 100.0
    reasons: list[str] = []
    ambiguity_penalty = min(36.0, 12.0 * len(review.ambiguity))
    if ambiguity_penalty:
        score -= ambiguity_penalty
        reasons.append(f"-{ambiguity_penalty:.0f}: {len(review.ambiguity)} vague phrase(s)")
    if _check_status(review, "main_objective") != "pass":
        score -= 15
        reasons.append("-15: no clear task verb or TASK section")
    contradiction_penalty = min(24.0, 8.0 * len(review.contradictions))
    if contradiction_penalty:
        score -= contradiction_penalty
        reasons.append(f"-{contradiction_penalty:.0f}: {len(review.contradictions)} contradiction(s)")
    if _check_status(review, "terminology") == "warn":
        score -= 6
        reasons.append("-6: mixed spelling of a term")
    return _clamp(score), reasons


def _score_specificity(text: str, review: PromptReview) -> tuple[float, list[str]]:
    words = _word_count(text)
    score = 50.0
    reasons = ["base 50"]
    if _NUMBER_RE.search(text):
        score += 15
        reasons.append("+15: contains a number, ID, or measured value")
    if _CONSTRAINT_RE.search(text):
        score += 15
        reasons.append("+15: contains a constraint word")
    protected = any(segment.kind == "protected" for segment in segment_text(text))
    if protected or _EXAMPLE_RE.search(text):
        score += 10
        reasons.append("+10: contains data or an example")
    if words >= 8 and _check_status(review, "main_objective") == "pass":
        score += 10
        reasons.append("+10: task with enough detail words")
    ambiguity_penalty = min(20.0, 10.0 * len(review.ambiguity))
    if ambiguity_penalty:
        score -= ambiguity_penalty
        reasons.append(f"-{ambiguity_penalty:.0f}: vague wording")
    if words < 4:
        score -= 15
        reasons.append("-15: prompt is very short")
    return _clamp(score), reasons


def _score_structure(text: str, review: PromptReview) -> tuple[float, list[str]]:
    words = _word_count(text)
    short = words < 25
    present = _structure_present(review)
    lines = [line for line in text.splitlines() if line.strip()]
    has_list = bool(re.search(r"(?m)^\s*(?:[-*]|\d+[.)])\s+\S", text))
    score = 70.0 if short else 50.0
    reasons = [f"base {score:.0f}" + (" (short prompt)" if short else "")]
    label_points = 0.0
    for label, points in (
        ("TASK", 12.0),
        ("OUTPUT FORMAT", 10.0),
        ("CONSTRAINTS", 10.0),
        ("CONTEXT", 8.0),
        ("INPUT DATA", 8.0),
    ):
        if label in present and label_points < 40.0:
            add = min(points, 40.0 - label_points)
            label_points += add
            score += add
    if label_points:
        reasons.append(f"+{label_points:.0f}: labelled sections")
    if len(lines) >= 2:
        score += 10
        reasons.append("+10: uses more than one line")
    if has_list:
        score += 10
        reasons.append("+10: uses a list")
    return _clamp(score), reasons


def _score_context(text: str, review: PromptReview) -> tuple[float, list[str]]:
    score = 100.0
    reasons: list[str] = []
    repeated = sum(1 for item in review.context if item.kind == "repeated_context")
    if repeated:
        penalty = min(40.0, 20.0 * repeated)
        score -= penalty
        reasons.append(f"-{penalty:.0f}: repeated context")
    background = sum(1 for item in review.context if item.kind == "background_text")
    if background:
        score -= 10
        reasons.append("-10: possible background text")
    large = sum(1 for item in review.context if item.kind == "large_pasted_data")
    if large:
        score -= 10
        reasons.append("-10: large pasted data")
    long_prompt = sum(1 for item in review.context if item.kind == "long_prompt")
    if long_prompt:
        score -= 10
        reasons.append("-10: 500+ words")
    if not reasons:
        reasons.append("no context issue from the rule list")
    return _clamp(score), reasons


def _constraint_count(text: str) -> int:
    prose = "\n".join(segment.text for segment in segment_text(text) if segment.kind == "prose")
    matches = _CONSTRAINT_RE.findall(prose)
    numbered = re.findall(r"(?m)^\s*\d+[.)]\s+\S", prose)
    return len(matches) + len(numbered)


def _score_constraints(text: str, review: PromptReview) -> tuple[float, list[str]]:
    count = _constraint_count(text)
    if count == 0:
        score = 35.0
        reasons = ["35: no constraint words found"]
    elif count <= 2:
        score = 70.0
        reasons = [f"70: {count} constraint marker(s)"]
    else:
        score = 90.0
        reasons = [f"90: {count} constraint marker(s)"]
    if count and re.search(r"(?i)\b(exactly|at most|at least|under|fewer than|no more than|max(?:imum)?|within)\s+\d+\b", text):
        score += 10
        reasons.append("+10: measurable limit")
    if review.contradictions:
        score -= 15
        reasons.append("-15: possible contradiction between constraints")
    return _clamp(score), reasons


def _score_output(text: str, review: PromptReview) -> tuple[float, list[str]]:
    prose = "\n".join(segment.text for segment in segment_text(text) if segment.kind == "prose")
    has_format = bool(_FORMAT_RE.search(prose))
    has_verb = bool(_OUTPUT_VERB_RE.search(prose))
    if has_format and has_verb:
        score, reason = 100.0, "100: answer verb and output format are stated"
    elif has_format:
        score, reason = 70.0, "70: output format word found, no answer verb"
    elif has_verb:
        score, reason = 60.0, "60: answer verb found, no output format"
    else:
        score, reason = 30.0, "30: no output format or answer verb"
    if "OUTPUT FORMAT" in _structure_present(review):
        score += 0
    return _clamp(score), [reason]


def _score_redundancy(review: PromptReview) -> tuple[float, list[str]]:
    redundancy = review.redundancy
    penalty = min(
        100.0,
        8.0 * redundancy.filler_phrases
        + 15.0 * redundancy.duplicate_sentences
        + 15.0 * redundancy.duplicate_lines
        + 20.0 * sum(1 for item in review.context if item.kind == "repeated_context"),
    )
    score = 100.0 - penalty
    reasons = []
    if redundancy.filler_phrases:
        reasons.append(f"{redundancy.filler_phrases} filler phrase(s)")
    if redundancy.duplicate_sentences:
        reasons.append(f"{redundancy.duplicate_sentences} repeated sentence group(s)")
    if redundancy.duplicate_lines:
        reasons.append(f"{redundancy.duplicate_lines} repeated line group(s)")
    if not reasons:
        reasons.append("no filler or repeated lines from the rule list")
    return _clamp(score), reasons


def _score_reliability(text: str, review: PromptReview) -> tuple[float, list[str]]:
    if _GUARD_RE.search(text):
        score, reason = 100.0, "100: safeguard wording is present"
    elif _constraint_count(text) >= 1:
        score, reason = 65.0, "65: constraints exist, but no explicit guard wording"
    else:
        score, reason = 40.0, "40: no constraint or safeguard wording"
    threats = [item for item in review.security if item.kind in _SECURITY_THREATS]
    if threats:
        score -= 20
        reason += f"; -20: {len(threats)} injection pattern(s)"
    return _clamp(score), [reason]


def score_prompt(text: str, review: PromptReview | None = None) -> QualityScore:
    """Score a prompt with the fixed rubric. An empty prompt scores 0."""

    if not isinstance(text, str):
        raise TypeError("Prompt text must be a string.")
    if not text.strip():
        return QualityScore(
            overall=0.0,
            dimensions=[
                DimensionScore(key=key, label=LABELS[key], weight=weight, score=0.0, reasons=["empty prompt"])
                for key, weight in WEIGHTS.items()
            ],
            weaknesses=["The prompt is empty."],
            recommendations=["Paste a prompt to score it."],
        )
    review = review or review_prompt(text)
    calculators = {
        "clarity": lambda: _score_clarity(text, review),
        "specificity": lambda: _score_specificity(text, review),
        "structure": lambda: _score_structure(text, review),
        "context_relevance": lambda: _score_context(text, review),
        "constraint_quality": lambda: _score_constraints(text, review),
        "output_definition": lambda: _score_output(text, review),
        "redundancy_efficiency": lambda: _score_redundancy(review),
        "reliability_safeguards": lambda: _score_reliability(text, review),
    }
    dimensions: list[DimensionScore] = []
    overall = 0.0
    for key, weight in WEIGHTS.items():
        score, reasons = calculators[key]()
        dimensions.append(
            DimensionScore(key=key, label=LABELS[key], weight=weight, score=score, reasons=reasons)
        )
        overall += score * weight
    overall = round(overall / 100.0, 1)

    weaknesses = [
        f"{dim.label} scored {dim.score:.1f}/100 ({'; '.join(dim.reasons)})."
        for dim in dimensions
        if dim.score < 70
    ]
    recommendations: list[str] = []
    for check in review.clarity.checks:
        if check.status in ("warn", "missing"):
            recommendations.append(f"{check.label}: {check.detail}")
    for item in review.ambiguity[:3]:
        recommendations.append(f"Replace '{item.phrase}': {item.suggestion}")
    for item in review.contradictions[:3]:
        recommendations.append(item.resolution)
    for label in review.structure.missing[:4]:
        recommendations.append(f"Add a {label}: section, or state that part in one clear sentence.")
    for item in review.redundancy.items[:3]:
        if item.kind == "filler_phrase":
            recommendations.append(f"Shorten '{item.original}' to '{item.replacement}'.")
    for item in review.security:
        if item.kind == "untrusted_input_guidance":
            recommendations.append(item.recommendation)
    seen: set[str] = set()
    unique_recommendations = []
    for rec in recommendations:
        if rec not in seen:
            seen.add(rec)
            unique_recommendations.append(rec)

    return QualityScore(
        overall=overall,
        dimensions=dimensions,
        weaknesses=weaknesses,
        recommendations=unique_recommendations[:10],
    )
