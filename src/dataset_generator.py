"""Build a labeled synthetic prompt set.

Every record is generated from templates and a fixed random seed. The generator
does not measure tokens, costs, or savings. Those numbers are computed later
from the records, so the file itself does not contain experimental results.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.project_paths import SYNTHETIC_DATA_DIR

GENERATOR_VERSION = "1.0.0"
DEFAULT_SEED = 42
DEFAULT_COUNT = 3000
REPEATED_INSTRUCTION = "Check the boundary conditions before answering."

CATEGORIES = (
    "coding",
    "technical_question",
    "data_analysis",
    "summarization",
    "long_instructions",
    "repeated_instructions",
    "retrieval_augmented",
    "conversation_history",
)

_TOPICS = (
    "token budgets",
    "retry policies",
    "cache invalidation",
    "schema migrations",
    "outlier detection",
    "unicode normalization",
    "query planning",
    "access logs",
)
_LANGS = ("Python", "SQL", "JavaScript")
_TASKS = (
    "merge two sorted lists without mutating the inputs",
    "parse a CSV row that may contain commas inside quotes",
    "validate an email-like string without using a network call",
)


class SyntheticPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    category: str
    synthetic: bool = True
    seed: int
    generator_version: str
    label: str = Field(default="synthetic")


def generate_dataset(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> list[SyntheticPrompt]:
    """Return `count` prompts. The same seed and count always return the same texts."""

    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    rng = random.Random(seed)
    base, extra = divmod(count, len(CATEGORIES))
    records: list[SyntheticPrompt] = []
    running_index = 0
    for category_index, category in enumerate(CATEGORIES):
        category_count = base + (1 if category_index < extra else 0)
        for local_index in range(category_count):
            text = _render(category, running_index, local_index, rng)
            records.append(
                SyntheticPrompt(
                    id=f"syn-{running_index:06d}",
                    text=text,
                    category=category,
                    synthetic=True,
                    seed=seed,
                    generator_version=GENERATOR_VERSION,
                    label="synthetic",
                )
            )
            running_index += 1
    return records


def write_dataset(records: list[SyntheticPrompt], output: Path, also_csv: bool = False) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
    if also_csv:
        csv_path = output.with_suffix(".csv")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["id", "category", "text", "synthetic", "seed", "generator_version", "label"],
            )
            writer.writeheader()
            for record in records:
                writer.writerow(record.model_dump())
    return output


def _render(category: str, index: int, local_index: int, rng: random.Random) -> str:
    topic = _TOPICS[index % len(_TOPICS)]
    noun = _TOPICS[(index + 3) % len(_TOPICS)]
    draw = rng.randint(2, 40)
    if category == "coding":
        lang = _LANGS[local_index % len(_LANGS)]
        task = _TASKS[local_index % len(_TASKS)]
        fence = "python" if lang == "Python" else lang.lower()
        return (
            f"Variant {index}. Write a {lang} function that {task}. "
            f"Handle punctuation, empty input, and the Unicode sample '你好 — café'. "
            f"Example id: {draw}. Do not use eval().\n"
            f"```{fence}\n# sample {index}\nvalue = {draw}\n\n\n```\n"
        )
    if category == "technical_question":
        return (
            f"Variant {index}. Explain how {topic} works to a new engineer. "
            f"Include one limitation and one edge case involving punctuation such as quotes, commas, and ellipses... "
            f"A second audience note: ¿Por qué importa {noun}? C'est déjà utile. "
            f"Reference number {draw}."
        )
    if category == "data_analysis":
        return (
            f"Variant {index}. You are given a table of {draw} rows about {topic}. "
            f"Compute the median and explain which rows look unusual. "
            f"Do not drop rows only because a cell is blank.\n"
            f"```csv\nid,topic,value\n{index},{topic},{draw}\n```\n"
        )
    if category == "summarization":
        return (
            f"Summarize the following notes in exactly five bullets. Variant {index}.\n"
            f"Notes: The team reviewed {topic} on case {draw}. "
            f"They compared {noun} with a holdout sample and wrote down disagreements. "
            f"Keep the number {draw} in the summary."
        )
    if category == "long_instructions":
        lines = [
            f"Project brief {index} about {topic}. "
            "Each numbered rule below is its own requirement and must remain."
        ]
        for rule_number in range(1, 61):
            value = rng.randint(10, 99)
            lines.append(
                f"Rule {rule_number} says angle {rule_number} for case {rule_number} value {value}."
            )
        return "\n".join(lines)
    if category == "repeated_instructions":
        sentence = REPEATED_INSTRUCTION
        return (
            f"Variant {index} about {topic}.\n"
            f"{sentence}\n{sentence}\n"
            f"Extra constraint {index}: mention {topic} once, using sample {draw}.\n"
            f"{sentence}"
        )
    if category == "retrieval_augmented":
        document = (
            f"Source note {index}: The value of {topic} is {draw}. "
            f"This note also mentions {noun} and should be quoted carefully."
        )
        return (
            "Retrieved context:\n"
            f"---\n{document}\n"
            f"---\n{document}\n"
            f"---\nQuestion: What does the note say about {topic}?\n"
        )
    if category == "conversation_history":
        lines = []
        for turn in range(8):
            lines.append(f"User: Question {turn} about {topic} variant {index}.")
            lines.append(f"Assistant: Answer {turn} for variant {index} mentions {noun} and sample {draw}.")
        lines.append(f"User: Now answer the final question about {topic}.")
        return "\n".join(lines)
    raise ValueError(f"Unknown category: {category}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic prompt dataset. All rows are labeled synthetic.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=SYNTHETIC_DATA_DIR / "prompts.jsonl",
    )
    parser.add_argument("--csv", action="store_true", help="Also write a CSV beside the JSONL file.")
    args = parser.parse_args(argv)
    records = generate_dataset(args.count, args.seed)
    path = write_dataset(records, args.output, also_csv=args.csv)
    print(f"Wrote {len(records)} synthetic prompts to {path}")
    print("These rows are synthetic. The file does not contain measured costs or savings.")


if __name__ == "__main__":
    main()
