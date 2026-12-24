"""Paths that stay stable no matter which folder the command was launched from."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRICING_PATH = PROJECT_ROOT / "configs" / "model_pricing.json"
SYNTHETIC_DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
FIGURES_DIR = PROJECT_ROOT / "artifacts" / "figures"


def load_environment() -> None:
    """Load a local .env file when python-dotenv is installed.

    This version does not read API keys. The hook exists so a future optimizer
    can use the same startup path without changing the app entry point.
    """

    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(PROJECT_ROOT / ".env")
