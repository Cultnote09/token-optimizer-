"""Short synthetic examples for the dashboard. They are not measured benchmarks."""

EXAMPLES = {
    "Short question": "Explain what an API token is in two sentences.",
    "Duplicate instructions": (
        "Check the boundary conditions before answering.\n"
        "Explain the difference between a list and a tuple.\n"
        "Check the boundary conditions before answering.\n"
    ),
    "Repeated context": (
        "Retrieved context:\n"
        "---\n"
        "Source note: The migration finished on Tuesday and the rollback plan is written.\n"
        "---\n"
        "Source note: The migration finished on Tuesday and the rollback plan is written.\n"
        "---\n"
        "Question: When did the migration finish?\n"
    ),
    "Code fence": (
        "Please review this function.\n"
        "\n"
        "\n"
        "```python\n"
        "\n"
        "\n"
        "def f(value):\n"
        "    return value\n"
        "```\n"
    ),
}
