"""Live 2D preview of the domain, boundary conditions and mesh."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from visualization.field_renderer import PALETTE, base_layout

BC_STYLE = {
    "Dirichlet": (PALETTE["orange"], "solid"),
    "Neumann": (PALETTE["cyan"], "solid"),
    "Robin": (PALETTE["blue"], "solid"),
    "Insulated": (PALETTE["muted"], "dash"),
    "No-slip wall": (PALETTE["white"], "solid"),
    "Moving wall": (PALETTE["orange"], "solid"),
    "Inlet": (PALETTE["cyan"], "solid"),
    "Outlet (do-nothing)": (PALETTE["blue"], "dash"),
}
BIDS = {"left": 0, "right": 1, "bottom": 2, "top": 3}


def domain_figure(x0, y0, lx, ly, unit, bc_types: dict, nx: int, ny: int, refine: int,
                  cylinder: dict | None = None, velocities: dict | None = None, height=380):
    fig = go.Figure()
    try:
        x0, y0, lx, ly = float(x0), float(y0), float(lx), float(ly)
    except (TypeError, ValueError):
        return base_layout(fig, "", height=height, unit_len=unit)
    if lx <= 0 or ly <= 0:
        fig.add_annotation(text="Width and height must be positive", showarrow=False,
                           font=dict(color=PALETTE["orange"]))
        return base_layout(fig, "", height=height, equal_axes=False, unit_len=unit)
    x1, y1 = x0 + lx, y0 + ly
    fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, fillcolor="rgba(25,52,78,0.85)", line=dict(width=0))
    cx = max(int(nx), 1) * 2 ** max(int(refine), 0)
    cy = max(int(ny), 1) * 2 ** max(int(refine), 0)
    step = max(1, int(np.ceil(max(cx, cy) / 64)))
    xs, ys = [], []
    for i in range(0, cx + 1, step):
        x = x0 + lx * i / cx
        xs += [x, x, None]
        ys += [y0, y1, None]
    for j in range(0, cy + 1, step):
        y = y0 + ly * j / cy
        xs += [x0, x1, None]
        ys += [y, y, None]
    fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color="rgba(119,168,232,0.28)", width=0.7),
                               hoverinfo="skip", showlegend=False))
    if cylinder:
        try:
            c_x, c_y, r = float(cylinder["cx"]), float(cylinder["cy"]), float(cylinder["r"])
            fig.add_shape(type="circle", x0=c_x - r, y0=c_y - r, x1=c_x + r, y1=c_y + r,
                          fillcolor=PALETTE["bg"], line=dict(color=PALETTE["white"], width=2))
        except (KeyError, TypeError, ValueError):
            pass
    segs = {"left": ([x0, x0], [y0, y1]), "right": ([x1, x1], [y0, y1]),
            "bottom": ([x0, x1], [y0, y0]), "top": ([x0, x1], [y1, y1])}
    shown = set()
    for side, (sx, sy) in segs.items():
        t = bc_types.get(side, "?")
        color, dash = BC_STYLE.get(t, (PALETTE["muted"], "dot"))
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color=color, width=5, dash=dash),
                                 name=t, legendgroup=t, showlegend=t not in shown,
                                 hovertemplate=f"{side} (id {BIDS[side]}): {t}<extra></extra>"))
        shown.add(t)
    pad_x, pad_y = 0.06 * max(lx, ly), 0.06 * max(lx, ly)
    labels = {"left": (x0 - pad_x, y0 + ly / 2, 90), "right": (x1 + pad_x, y0 + ly / 2, -90),
              "bottom": (x0 + lx / 2, y0 - pad_y, 0), "top": (x0 + lx / 2, y1 + pad_y, 0)}
    for side, (lxp, lyp, ang) in labels.items():
        fig.add_annotation(x=lxp, y=lyp, text=f"{side} · id {BIDS[side]}", showarrow=False, textangle=ang,
                           font=dict(size=11, color=PALETTE["muted"], family="JetBrains Mono, monospace"))
    if velocities:
        for side, (u, v) in velocities.items():
            if not (u or v):
                continue
            sx, sy = segs[side]
            mx, my = np.mean(sx), np.mean(sy)
            s = np.hypot(u, v)
            L = 0.18 * min(lx, ly)
            fig.add_annotation(x=mx + L * u / s, y=my + L * v / s, ax=mx, ay=my, xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2,
                               arrowcolor=PALETTE["orange"], text="")
    base_layout(fig, "", height=height, unit_len=unit)
    fig.update_xaxes(range=[x0 - 2 * pad_x, x1 + 2 * pad_x])
    fig.update_yaxes(range=[y0 - 2 * pad_y, y1 + 2 * pad_y])
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
                      margin=dict(l=50, r=10, t=10, b=40))
    if step > 1:
        fig.add_annotation(text=f"{cx}×{cy} cells (every {step}th line drawn)", xref="paper", yref="paper",
                           x=1, y=1.0, xanchor="right", yanchor="bottom", showarrow=False,
                           font=dict(size=10, color=PALETTE["muted"]))
    else:
        fig.add_annotation(text=f"{cx}×{cy} cells", xref="paper", yref="paper", x=1, y=1.0,
                           xanchor="right", yanchor="bottom", showarrow=False, font=dict(size=10, color=PALETTE["muted"]))
    return fig
