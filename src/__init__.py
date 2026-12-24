"""LLM Token Cost Analyzer.

The package is split so each stage can be tested without the dashboard:

* tokenizer_service counts tokens with a named tokenizer
* cost_calculator turns token counts and a pricing record into an estimate
* prompt_analyzer looks for measurable redundancy with rules, not another LLM
* prompt_decomposer attributes tokens only to sections the user actually marked
"""

__version__ = "0.1.0"
