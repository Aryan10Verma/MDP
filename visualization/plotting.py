"""Supporting line charts: time histories, convergence, line profiles, benchmarks."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from visualization.field_renderer import PALETTE

# Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387–411, Tables I and II.
# u along the vertical centreline x = 0.5, v along the horizontal centreline y = 0.5
GHIA_Y = [1.0, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5, 0.4531, 0.2813,
          0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0]
GHIA_U = {
    100: [1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.2109,
          -0.15662, -0.1015, -0.06434, -0.04775, -0.04192, -0.03717, 0.0],
    400: [1.0, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477, -0.17119,
          -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.0],
    1000: [1.0, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.0608, -0.10648,
           -0.27805, -0.38289, -0.2973, -0.2222, -0.20196, -0.18109, 0.0],
}
GHIA_X = [1.0, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5, 0.2344, 0.2266,
          0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0]
GHIA_V = {
    100: [0.0, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454, 0.17527,
          0.17507, 0.16077, 0.12317, 0.1089, 0.10091, 0.09233, 0.0],
    400: [0.0, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598, 0.05186, 0.30174,
          0.30203, 0.28124, 0.22965, 0.2092, 0.19713, 0.1836, 0.0],
    1000: [0.0, -0.21388, -0.27669, -0.33714, -0.39188, -0.5155, -0.42665, -0.31966, 0.02526, 0.32235,
           0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.0],
}


def chart_layout(fig: go.Figure, title: str, xlabel: str, ylabel: str, height: int = 360, log_y=False):
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, Inter, system-ui, sans-serif", size=15, color=PALETTE["white"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"], height=height,
        font=dict(family="Inter, sans-serif", color=PALETTE["muted"], size=12),
        margin=dict(l=60, r=20, t=45, b=80), hovermode="x unified",
        legend=dict(bgcolor="rgba(20,43,67,0.8)", bordercolor=PALETTE["grid"], borderwidth=1,
                    orientation="h", y=-0.22, x=0, xanchor="left", yanchor="top"),
    )
    fig.update_xaxes(title=xlabel, gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["grid"], mirror=True, showline=True)
    fig.update_yaxes(title=ylabel, gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["grid"], mirror=True,
                     showline=True, type="log" if log_y else "linear", tickformat=".4g" if not log_y else None)
    return fig


def time_history(history: list[dict], unit: str, convert=lambda v: v, tlabel="s", tconv=lambda t: t):
    t = [tconv(h["time"]) for h in history]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=[convert(h["max"]) for h in history], name="maximum",
                             line=dict(color=PALETTE["orange"], width=2)))
    fig.add_trace(go.Scatter(x=t, y=[convert(h["mean"]) for h in history], name="area-weighted mean",
                             line=dict(color=PALETTE["cyan"], width=2)))
    fig.add_trace(go.Scatter(x=t, y=[convert(h["min"]) for h in history], name="minimum",
                             line=dict(color=PALETTE["blue"], width=2, dash="dot")))
    return chart_layout(fig, "Temperature history", f"time [{tlabel}]", f"T [{unit}]")


def convergence(history: list[dict], tol: float | None = None):
    fig = go.Figure(go.Scatter(x=[h["iteration"] for h in history], y=[h["residual"] for h in history],
                               mode="lines+markers", marker=dict(size=4), line=dict(color=PALETTE["orange"], width=2),
                               name="relative update"))
    if tol:
        fig.add_hline(y=tol, line=dict(color=PALETTE["cyan"], dash="dash"), annotation_text="tolerance",
                      annotation_font_color=PALETTE["cyan"])
    return chart_layout(fig, "Nonlinear convergence", "iteration", "relative update", log_y=True)


def profile(dist, series: dict[str, np.ndarray], xlabel: str, ylabel: str, title: str):
    colors = [PALETTE["orange"], PALETTE["cyan"], PALETTE["blue"], PALETTE["white"]]
    fig = go.Figure()
    for (name, y), c in zip(series.items(), colors):
        fig.add_trace(go.Scatter(x=dist, y=y, name=name, line=dict(color=c, width=2)))
    return chart_layout(fig, title, xlabel, ylabel)


def ghia_figure(re_key: int, y_sim, u_sim, x_sim, v_sim):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=("u/U along x = L/2", "v/U along y = L/2"))
    fig.add_trace(go.Scatter(x=u_sim, y=y_sim, name="this run", line=dict(color=PALETTE["orange"], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=GHIA_U[re_key], y=GHIA_Y, name=f"Ghia et al. Re={re_key}", mode="markers",
                             marker=dict(color=PALETTE["cyan"], size=7, symbol="circle-open", line=dict(width=2))), 1, 1)
    fig.add_trace(go.Scatter(x=x_sim, y=v_sim, name="this run", showlegend=False,
                             line=dict(color=PALETTE["orange"], width=2)), 1, 2)
    fig.add_trace(go.Scatter(x=GHIA_X, y=GHIA_V[re_key], name="Ghia", showlegend=False, mode="markers",
                             marker=dict(color=PALETTE["cyan"], size=7, symbol="circle-open", line=dict(width=2))), 1, 2)
    chart_layout(fig, "", "", "", height=400)
    fig.update_xaxes(title_text="u/U", row=1, col=1)
    fig.update_yaxes(title_text="y/L", row=1, col=1)
    fig.update_xaxes(title_text="x/L", row=1, col=2)
    fig.update_yaxes(title_text="v/U", row=1, col=2)
    fig.update_annotations(font=dict(color=PALETTE["white"], size=13))
    fig.update_layout(hovermode="closest")
    return fig


def histogram(values: np.ndarray, label: str, unit: str):
    fig = go.Figure(go.Histogram(x=values, nbinsx=50, marker=dict(color=PALETTE["cyan"], line=dict(width=0))))
    return chart_layout(fig, f"Distribution of {label} (nodal values)", f"{label} [{unit}]" if unit else label,
                        "nodes", height=320)
