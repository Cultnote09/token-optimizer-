"""Dashboard entry point.

Run from the project root:

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.ui.analyzer_page import render_analyzer
from src.ui.breakdown_page import render_breakdown
from src.ui.comparison_page import render_comparison
from src.ui.cost_page import render_cost
from src.ui.dataset_page import render_dataset
from src.ui.home import render_home

st.set_page_config(
    page_title="LLM Token Cost Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.navigation(
    [
        st.Page(render_home, title="Home", default=True),
        st.Page(render_analyzer, title="Prompt Analyzer"),
        st.Page(render_cost, title="Cost Calculator"),
        st.Page(render_breakdown, title="Token Breakdown"),
        st.Page(render_comparison, title="Model Comparison"),
        st.Page(render_dataset, title="Dataset Analysis"),
    ]
).run()
