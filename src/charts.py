"""Plotly figures built only from numbers the caller already calculated."""

from __future__ import annotations

import plotly.graph_objects as go


def bar_chart(labels: list[str], values: list[float], title: str, y_title: str) -> go.Figure:
    figure = go.Figure(go.Bar(x=labels, y=values, marker_color="#0F6E6E"))
    figure.update_layout(template="plotly_white", title=title, yaxis_title=y_title, xaxis_title="")
    return figure


def pie_chart(labels: list[str], values: list[float], title: str) -> go.Figure:
    figure = go.Figure(go.Pie(labels=labels, values=values, hole=0.35))
    figure.update_layout(template="plotly_white", title=title)
    return figure


def histogram(values: list[float], title: str, x_title: str) -> go.Figure:
    figure = go.Figure(go.Histogram(x=values, nbinsx=30, marker_color="#0F6E6E"))
    figure.update_layout(template="plotly_white", title=title, xaxis_title=x_title, yaxis_title="Prompts")
    return figure
