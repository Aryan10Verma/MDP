"""Plotly figures for 2D finite element fields (presentation only).

Colour scales are always set from the data being drawn (or, for animations,
from the global min/max across all frames so colours mean the same thing in
every frame). Changing any view option never touches the loaded arrays.
"""
from __future__ import annotations

import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go

COLORMAPS = {
    "Viridis": "Viridis",
    "Plasma": "Plasma",
    "Inferno": "Inferno",
    "Coolwarm": "RdBu_r",
    "Turbo": "Turbo",
    "Grayscale": "Greys_r",
    "Cividis": "Cividis",
}

PALETTE = {
    "bg": "#0B1728", "panel": "#142B43", "card": "#19344E", "orange": "#F59A38",
    "cyan": "#55C6DD", "blue": "#77A8E8", "white": "#F5F7FA", "muted": "#A6B6C8", "grid": "#21405E",
}


def base_layout(fig: go.Figure, title: str = "", height: int = 560, equal_axes: bool = True, unit_len="m"):
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, Inter, system-ui, sans-serif", size=16, color=PALETTE["white"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
        font=dict(family="Inter, sans-serif", color=PALETTE["muted"], size=12),
        height=height, margin=dict(l=60, r=20, t=50 if title else 20, b=50),
        dragmode="pan", hovermode="closest",
        legend=dict(bgcolor="rgba(20,43,67,0.8)", bordercolor=PALETTE["grid"], borderwidth=1),
    )
    fig.update_xaxes(title=f"x [{unit_len}]", gridcolor=PALETTE["grid"], zeroline=False, showline=True,
                     linecolor=PALETTE["grid"], mirror=True)
    fig.update_yaxes(title=f"y [{unit_len}]", gridcolor=PALETTE["grid"], zeroline=False, showline=True,
                     linecolor=PALETTE["grid"], mirror=True)
    if equal_axes:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _colorbar(label: str, unit: str, zmin: float, zmax: float) -> dict:
    return dict(
        title=dict(text=f"{label}<br>[{unit}]" if unit else label, side="right",
                   font=dict(color=PALETTE["white"])),
        tickfont=dict(family="JetBrains Mono, monospace", color=PALETTE["muted"]),
        outlinewidth=0, thickness=16, len=0.9,
        tickformat=".4g",
    )


def field_trace(xs, ys, Z, label, unit, cmap, zmin=None, zmax=None, contours=False, n_contours=15,
                show_scale=True):
    zmin = float(np.nanmin(Z)) if zmin is None else zmin
    zmax = float(np.nanmax(Z)) if zmax is None else zmax
    if zmax == zmin:
        zmax = zmin + (abs(zmin) * 1e-9 or 1e-12)
    common = dict(x=xs, y=ys, z=Z, colorscale=COLORMAPS.get(cmap, cmap), zmin=zmin, zmax=zmax,
                  colorbar=_colorbar(label, unit, zmin, zmax), showscale=show_scale,
                  hovertemplate="x=%{x:.4g}<br>y=%{y:.4g}<br>" + label + "=%{z:.6g} " + unit + "<extra></extra>")
    if contours:
        size = (zmax - zmin) / n_contours
        # levels strictly inside (zmin, zmax): a level equal to the data minimum mis-colours the boundary
        return go.Contour(**common, contours=dict(coloring="heatmap", showlines=True,
                                                  start=zmin + 0.5 * size, end=zmax - 0.5 * size, size=size),
                          line=dict(color="rgba(245,247,250,0.55)", width=0.8), ncontours=n_contours)
    return go.Heatmap(**common, zsmooth="best")


def isolines_trace(xs, ys, Z, n=15, color="rgba(245,247,250,0.6)", label=""):
    zmin, zmax = float(np.nanmin(Z)), float(np.nanmax(Z))
    if zmax == zmin:
        return None
    size = (zmax - zmin) / n
    return go.Contour(x=xs, y=ys, z=Z, showscale=False, contours=dict(coloring="none", start=zmin + 0.5 * size,
                      end=zmax - 0.5 * size, size=size, showlabels=False), line=dict(color=color, width=1),
                      hoverinfo="skip", name=label or "contours", showlegend=False)


def mesh_trace(ex, ey):
    return go.Scattergl(x=ex, y=ey, mode="lines", line=dict(color="rgba(166,182,200,0.35)", width=0.6),
                        hoverinfo="skip", name="mesh", showlegend=False)


def quiver_traces(xs, ys, U, V, density: int = 22, scale: float = 1.0, color=PALETTE["white"]):
    """Arrow glyphs sampled from the (probed) velocity field."""
    step_x = max(1, len(xs) // density)
    step_y = max(1, len(ys) // max(int(density * (ys[-1] - ys[0]) / (xs[-1] - xs[0] + 1e-30)), 4))
    X, Y = np.meshgrid(xs[::step_x], ys[::step_y])
    u = U[::step_y, ::step_x]
    v = V[::step_y, ::step_x]
    ok = np.isfinite(u) & np.isfinite(v)
    smax = np.nanmax(np.hypot(u, v))
    if not ok.any() or not smax:
        return []
    h = (xs[1] - xs[0]) * step_x
    sc = 0.9 * h / smax * scale
    fig = ff.create_quiver(X[ok], Y[ok], u[ok], v[ok], scale=sc, arrow_scale=0.3, line=dict(width=1.1, color=color))
    tr = fig.data[0]
    tr.update(hoverinfo="skip", name="velocity vectors", showlegend=False)
    return [tr]


def streamline_traces(xs, ys, U, V, density: float = 1.2, color="rgba(245,247,250,0.8)"):
    Uf = np.nan_to_num(U)
    Vf = np.nan_to_num(V)
    if not np.any(Uf) and not np.any(Vf):
        return []
    # figure_factory requires a modest uniform grid
    sx = max(1, len(xs) // 90)
    sy = max(1, len(ys) // 90)
    try:
        with np.errstate(all="ignore"):
            fig = ff.create_streamline(xs[::sx], ys[::sy], Uf[::sy, ::sx], Vf[::sy, ::sx], density=density,
                                       arrow_scale=0.012 * (xs[-1] - xs[0]), line=dict(color=color, width=1))
    except Exception:  # noqa: BLE001
        return []
    tr = fig.data[0]
    tr.update(hoverinfo="skip", name="streamlines", showlegend=False)
    return [tr]


def boundary_trace(x0, x1, y0, y1):
    return go.Scatter(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode="lines",
                      line=dict(color=PALETTE["orange"], width=1.6), hoverinfo="skip", showlegend=False)


def animation_figure(xs, ys, frames_Z: list, times: list[float], label: str, unit: str, cmap: str,
                     contours: bool, time_label=lambda t: f"t = {t:.4g} s", unit_len="m"):
    zmin = float(np.nanmin([np.nanmin(z) for z in frames_Z]))
    zmax = float(np.nanmax([np.nanmax(z) for z in frames_Z]))
    first = field_trace(xs, ys, frames_Z[0], label, unit, cmap, zmin, zmax, contours)
    fig = go.Figure(data=[first])
    fig.frames = [go.Frame(data=[field_trace(xs, ys, Z, label, unit, cmap, zmin, zmax, contours)],
                           name=str(i), layout=dict(title_text=f"{label} — {time_label(t)}"))
                  for i, (Z, t) in enumerate(zip(frames_Z, times))]
    steps = [dict(method="animate", label=f"{t:.3g}",
                  args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
             for i, t in enumerate(times)]
    base_layout(fig, f"{label} — {time_label(times[0])}", height=620, unit_len=unit_len)
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.12, xanchor="left", yanchor="top", active=-1,
                          bgcolor=PALETTE["card"], bordercolor=PALETTE["grid"], font=dict(color=PALETTE["white"]),
                          pad=dict(r=8, t=4),
                          buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(frame=dict(duration=180, redraw=True), fromcurrent=True,
                                                    transition=dict(duration=0))]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                              dict(label="⟲ Restart", method="animate",
                                   args=[["0"], dict(frame=dict(duration=0, redraw=True), mode="immediate")]),
                          ])],
        sliders=[dict(active=0, x=0.22, y=-0.1, len=0.78, steps=steps, bgcolor=PALETTE["card"],
                      activebgcolor=PALETTE["orange"], bordercolor=PALETTE["grid"],
                      font=dict(color=PALETTE["muted"], size=10),
                      currentvalue=dict(prefix="t = ", suffix=" s", font=dict(color=PALETTE["white"])))],
        margin=dict(b=110),
    )
    return fig


def polyline_trace(xs, ys, name="streamlines", color="rgba(245,247,250,0.78)", width=1.1):
    return go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color=color, width=width), hoverinfo="skip",
                        name=name, showlegend=False)
