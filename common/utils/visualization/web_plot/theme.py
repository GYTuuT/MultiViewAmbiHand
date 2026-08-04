"""Define the compact dark theme used by static web plots."""

from __future__ import annotations

import plotly.graph_objects as go

CATEGORICAL_COLORS = (
    "#38bdf8",
    "#a3e635",
    "#fbbf24",
    "#f472b6",
    "#a78bfa",
    "#2dd4bf",
    "#fb7185",
    "#fb923c",
)

PLOTLY_CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": True}


def make_midnight_template() -> go.layout.Template:
    """Build the dark template shared by every web-plot figure."""

    axis = {
        "gridcolor": "#334155",
        "linecolor": "#64748b",
        "zerolinecolor": "#475569",
    }
    scene_axis = {
        "backgroundcolor": "#111827",
        "gridcolor": "#334155",
        "linecolor": "#64748b",
        "showbackground": True,
        "zerolinecolor": "#475569",
    }
    return go.layout.Template(
        layout={
            "annotationdefaults": {"font": {"color": "#e2e8f0"}},
            "colorway": CATEGORICAL_COLORS,
            "font": {
                "color": "#dbeafe",
                "family": "Inter, DejaVu Sans, sans-serif",
                "size": 13,
            },
            "paper_bgcolor": "#0b1120",
            "plot_bgcolor": "#111827",
            "scene": {
                "bgcolor": "#111827",
                "xaxis": scene_axis,
                "yaxis": scene_axis,
                "zaxis": scene_axis,
            },
            "showlegend": False,
            "title": {"font": {"color": "#f8fafc", "size": 20}, "x": 0.03},
            "xaxis": axis,
            "yaxis": axis,
        }
    )
