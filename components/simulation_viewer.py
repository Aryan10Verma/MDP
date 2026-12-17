"""Result viewer, analysis panels, run details, logs and downloads for one run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from backend.orchestration import runs
from components.illustrations import EMPTY
from components.theme import backend_chip, chip, stub_banner
from visualization import field_renderer as R
from visualization import plotting as P
from visualization import pyvista_loader as L

FAMILY_NAMES = {"laplace": "Laplace / Poisson", "heat": "Transient heat", "navier_stokes": "Navier–Stokes"}


# ------------------------------------------------------------------ cached loading
@st.cache_resource(show_spinner=False, max_entries=64)
def _mesh(path: str, mtime: float):
    return L.load_mesh(path)


def mesh(path: Path):
    return _mesh(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False, max_entries=256)
def _sampled(path: str, mtime: float, field: str, component: str, extra_vector: str | None, derived: str | None):
    m = _mesh(path, mtime)
    vals = L.scalar_values(m, field, component)
    if derived == "gradient":
        vals = np.linalg.norm(L.gradient(m, vals), axis=1)
    arrays = {"_f": vals}
    if extra_vector:
        arrays["_vec"] = np.asarray(m.point_data[extra_vector])[:, :2]
    xs, ys, g, mask = L.sample_grid(m, arrays)
    return xs, ys, g["_f"], g.get("_vec"), vals


@st.cache_data(show_spinner=False, max_entries=64)
def _streamlines_cached(path: str, mtime: float, density: float):
    return L.streamlines_xy(_mesh(path, mtime), "velocity", density)


def _streamlines(path: Path, density: float):
    try:
        return _streamlines_cached(str(path), path.stat().st_mtime, float(density))
    except Exception:  # noqa: BLE001
        return None, None


def sampled(path: Path, field, component="magnitude", extra_vector=None, derived=None):
    return _sampled(str(path), path.stat().st_mtime, field, component, extra_vector, derived)


def _no_data(msg: str):
    st.markdown(f"<div class='pl-empty'>{EMPTY}<div>{msg}</div></div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ header
def header(rec: dict, cfg: dict, diag: dict):
    st.markdown(f"<div class='pl-kicker'>Results · {FAMILY_NAMES.get(rec['family'], rec['family'])}</div>"
                f"<div class='pl-page-title'>{rec['name']}</div>", unsafe_allow_html=True)
    st.markdown(f"{chip(rec['status'])} {backend_chip(rec.get('is_stub', False))} "
                f"<span class='pl-mono' style='color:#A6B6C8;font-size:.78rem;margin-left:.4rem'>{rec['id']}</span>",
                unsafe_allow_html=True)
    st.write("")
    c = st.columns(5)
    c[0].metric("Created", rec.get("created", "—").replace("T", " ")[:19])
    c[1].metric("Runtime", f"{rec['runtime_s']:.2f} s" if rec.get("runtime_s") is not None else "—")
    c[2].metric("Cells", f"{diag.get('n_cells', rec.get('estimates', {}).get('cells', 0)):,}")
    c[3].metric("Unknowns", f"{diag.get('n_dofs', rec.get('estimates', {}).get('dofs', 0)):,}")
    conv = diag.get("converged")
    c[4].metric("Converged", "yes" if conv else ("no" if conv is False else "—"))
    if rec.get("is_stub"):
        stub_banner()


# ------------------------------------------------------------------ viewer
def _temp_conv(unit: str, display: str):
    if unit == "K" and display == "°C":
        return (lambda v: v - 273.15), "°C"
    return (lambda v: v), unit


def viewer(rs: L.ResultSet, rec: dict, cfg: dict):
    fam = rs.family
    fields = [f for f in rs.fields if f.name != "stream_function" or fam == "navier_stokes"]
    left, right = st.columns([1, 3.2], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("<div class='pl-section-title'>View</div>", unsafe_allow_html=True)
            names = [f.name for f in fields]
            default_field = "velocity" if "velocity" in names else names[0]
            fname = st.selectbox("Field", names, index=names.index(default_field),
                                 format_func=lambda n: next(f.label for f in fields if f.name == n), key=f"v.field.{rs.run_id}")
            finfo = next(f for f in fields if f.name == fname)
            component = "magnitude"
            derived = None
            if finfo.ncomp > 1:
                component = st.radio("Component", ["magnitude", "x", "y"], horizontal=True, key=f"v.comp.{rs.run_id}",
                                     format_func={"magnitude": "|u|", "x": "uₓ", "y": "u_y"}.get)
            else:
                if st.toggle("Gradient magnitude |∇·|", key=f"v.grad.{rs.run_id}",
                             help="Post-processed from the nodal solution with PyVista (not computed by the solver)."):
                    derived = "gradient"
            rep = st.radio("Representation", ["Colour map", "Filled contours", "3D surface (warped)"],
                           key=f"v.rep.{rs.run_id}")
            default_cmap = {"heat": "Inferno", "navier_stokes": "Viridis"}.get(fam, "Viridis")
            cmap = st.selectbox("Colour map", list(R.COLORMAPS), index=list(R.COLORMAPS).index(default_cmap),
                                key=f"v.cmap.{rs.run_id}")
            lines = st.toggle("Contour lines", value=fam != "navier_stokes", key=f"v.lines.{rs.run_id}")
            n_lines = st.slider("Contour levels", 5, 40, 15, key=f"v.nlines.{rs.run_id}") if lines or rep == "Filled contours" else 15
            show_mesh = st.toggle("Mesh edges", value=False, key=f"v.mesh.{rs.run_id}")
            vectors = streams = False
            vdens, sdens = 22, 1.2
            if "velocity" in names:
                vectors = st.toggle("Velocity vectors", value=False, key=f"v.vec.{rs.run_id}")
                if vectors:
                    vdens = st.slider("Vector density", 8, 45, 22, key=f"v.vd.{rs.run_id}")
                streams = st.toggle("Streamlines", value=True, key=f"v.sl.{rs.run_id}")
                if streams:
                    sdens = st.slider("Streamline density", 0.5, 3.0, 1.2, 0.1, key=f"v.sd.{rs.run_id}")
            warp = 1.0
            if rep == "3D surface (warped)":
                warp = st.slider("Warp factor", 0.05, 5.0, 1.0, 0.05, key=f"v.warp.{rs.run_id}",
                                 help="Scales the height only; the field values and colours are unchanged.")
            tdisp = "K"
            if finfo.unit == "K" and derived is None:
                tdisp = st.radio("Temperature unit", ["K", "°C"], horizontal=True, key=f"v.tu.{rs.run_id}")
            mode = "single"
            idx = len(rs.files) - 1
            if rs.is_time_series:
                mode = st.radio("Time", ["Animation", "Single snapshot", "Compare initial / final"],
                                key=f"v.tmode.{rs.run_id}")
                if mode == "Single snapshot":
                    idx = st.select_slider("Snapshot time [s]", options=list(range(len(rs.files))), value=len(rs.files) - 1,
                                           format_func=lambda i: f"{rs.times[i]:.4g}", key=f"v.tidx.{rs.run_id}")
            st.caption("View settings change only the presentation; the loaded numerical data is never modified.")

    conv, unit = _temp_conv(finfo.unit, tdisp)
    label = finfo.label + (f" ({component})" if finfo.ncomp > 1 and component != "magnitude" else
                           (" magnitude" if finfo.ncomp > 1 else ""))
    if derived == "gradient":
        label, unit, conv = f"|∇{fname}|", (f"{finfo.unit}/m" if finfo.unit and finfo.unit != "1" else "1/m"), (lambda v: v)
    dom = cfg.get("domain", {})
    unit_len = "m"
    with right:
        try:
            vec_name = "velocity" if vectors and "velocity" in names else None
            if rs.is_time_series and mode == "Animation":
                frames = []
                for p in rs.files:
                    xs, ys, Z, _, _ = sampled(p, fname, component, None, derived)
                    frames.append(conv(Z))
                fig = R.animation_figure(xs, ys, frames, rs.times, label, unit, cmap,
                                         rep == "Filled contours" or lines, unit_len=unit_len)
                st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "scrollZoom": True})
                st.caption(f"{len(frames)} snapshots. Colour scale fixed to the global range over all snapshots "
                           f"so colours are comparable between frames.")
                stats_path = rs.files[-1]
            elif rs.is_time_series and mode == "Compare initial / final":
                xs, ys, Z0, _, _ = sampled(rs.files[0], fname, component, None, derived)
                _, _, Z1, _, _ = sampled(rs.files[-1], fname, component, None, derived)
                Z0, Z1 = conv(Z0), conv(Z1)
                zmin, zmax = float(np.nanmin([np.nanmin(Z0), np.nanmin(Z1)])), float(np.nanmax([np.nanmax(Z0), np.nanmax(Z1)]))
                c1, c2 = st.columns(2)
                for col, Z, t in ((c1, Z0, rs.times[0]), (c2, Z1, rs.times[-1])):
                    fig = go.Figure([R.field_trace(xs, ys, Z, label, unit, cmap, zmin, zmax, rep == "Filled contours", n_lines)])
                    if lines:
                        tr = R.isolines_trace(xs, ys, Z, n_lines)
                        if tr is not None:
                            fig.add_trace(tr)
                    R.base_layout(fig, f"t = {t:.4g} s", height=460, unit_len=unit_len)
                    col.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
                st.caption("Shared colour scale across both panels.")
                stats_path = rs.files[-1]
            else:
                p = rs.files[idx]
                xs, ys, Z, V, nodal = sampled(p, fname, component, vec_name, derived)
                Z = conv(Z)
                if rep == "3D surface (warped)":
                    fig = _surface(xs, ys, Z, label, unit, cmap, warp, dom)
                else:
                    fig = go.Figure([R.field_trace(xs, ys, Z, label, unit, cmap, contours=rep == "Filled contours",
                                                   n_contours=n_lines)])
                    if lines and rep != "Filled contours":
                        tr = R.isolines_trace(xs, ys, Z, n_lines)
                        if tr is not None:
                            fig.add_trace(tr)
                    if show_mesh:
                        ex_, ey_, n = L.edges_xy(mesh(p))
                        if ex_ is None:
                            st.caption(f"Mesh has {n:,} edges — too many to draw interactively.")
                        else:
                            fig.add_trace(R.mesh_trace(ex_, ey_))
                    if streams and "velocity" in names:
                        sx_, sy_ = _streamlines(p, sdens)
                        if sx_:
                            fig.add_trace(R.polyline_trace(sx_, sy_))
                    if V is not None and vectors:
                        fig.add_traces(R.quiver_traces(xs, ys, V[..., 0], V[..., 1], density=vdens))
                    x0, x1, y0, y1 = L.bounds2d(mesh(p))
                    fig.add_trace(R.boundary_trace(x0, x1, y0, y1))
                    ttl = f"{label}" + (f" — t = {rs.times[idx]:.4g} s" if rs.is_time_series else "")
                    R.base_layout(fig, ttl, height=640, unit_len=unit_len)
                st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False, "scrollZoom": True,
                                                                         "toImageButtonOptions": {"format": "png", "scale": 2}})
                stats_path = p
            st.caption("Drag to pan · scroll to zoom · double-click to reset the view. The field is probed from the "
                       "VTU nodal data onto a display grid; statistics below use the nodal values directly.")
        except L.ResultError as e:
            st.error(f"Visualization failed: {e}")
            return
        except Exception as e:  # noqa: BLE001
            st.error("Visualization failed. The result files may be corrupted.")
            with st.expander("Technical details"):
                st.exception(e)
            return

        m = mesh(stats_path)
        vals = L.scalar_values(m, fname, component)
        if derived == "gradient":
            vals = np.linalg.norm(L.gradient(m, vals), axis=1)
        s = L.statistics(m, conv(vals))
        c = st.columns(4)
        c[0].metric(f"Minimum [{unit}]", f"{s['min']:.6g}")
        c[1].metric(f"Maximum [{unit}]", f"{s['max']:.6g}")
        c[2].metric(f"Mean (area-weighted) [{unit}]", f"{s['mean']:.6g}")
        c[3].metric("Domain area [m²]", f"{s['area']:.4g}")


def _surface(xs, ys, Z, label, unit, cmap, warp, dom):
    rng = float(np.nanmax(Z) - np.nanmin(Z)) or 1.0
    span = max(xs[-1] - xs[0], ys[-1] - ys[0])
    height = (Z - np.nanmin(Z)) / rng * 0.35 * span * warp
    fig = go.Figure(go.Surface(x=xs, y=ys, z=height, surfacecolor=Z, colorscale=R.COLORMAPS.get(cmap, cmap),
                               cmin=float(np.nanmin(Z)), cmax=float(np.nanmax(Z)),
                               colorbar=dict(title=dict(text=f"{label}<br>[{unit}]", font=dict(color=R.PALETTE["white"])),
                                             tickfont=dict(color=R.PALETTE["muted"]), outlinewidth=0),
                               hovertemplate=f"x=%{{x:.4g}}<br>y=%{{y:.4g}}<br>{label}=%{{surfacecolor:.6g}} {unit}<extra></extra>"))
    fig.update_layout(height=640, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=30, b=0),
                      font=dict(color=R.PALETTE["muted"]),
                      scene=dict(xaxis=dict(title="x [m]", backgroundcolor=R.PALETTE["bg"], gridcolor=R.PALETTE["grid"]),
                                 yaxis=dict(title="y [m]", backgroundcolor=R.PALETTE["bg"], gridcolor=R.PALETTE["grid"]),
                                 zaxis=dict(title="warp (not to scale)", showticklabels=False,
                                            backgroundcolor=R.PALETTE["bg"], gridcolor=R.PALETTE["grid"]),
                                 aspectmode="data"))
    return fig


# ------------------------------------------------------------------ analysis
def analysis(rs: L.ResultSet, rec: dict, cfg: dict, diag: dict):
    fam = rs.family
    if fam == "laplace":
        _analysis_laplace(rs, cfg, diag)
    elif fam == "heat":
        _analysis_heat(rs, cfg, diag)
    else:
        _analysis_ns(rs, cfg, diag)


def _solver_metrics(diag: dict):
    ls = diag.get("linear_solver", {})
    if not ls:
        return
    c = st.columns(4)
    c[0].metric("Linear solver", ls.get("type", "—"))
    c[1].metric("Preconditioner", ls.get("preconditioner", "—"))
    if "iterations" in ls:
        c[2].metric("Iterations", f"{ls['iterations']:,}")
    elif "iterations_total" in ls:
        c[2].metric("Iterations (total)", f"{ls['iterations_total']:,}")
    res = ls.get("relative_residual", ls.get("max_relative_residual"))
    if res is not None:
        c[3].metric("Relative residual", f"{res:.2e}")


def _line_controls(rs, key, x0, x1, y0, y1):
    c1, c2 = st.columns([1, 2])
    orient = c1.radio("Line", ["Horizontal (y = const)", "Vertical (x = const)"], key=f"lp.o.{key}")
    if orient.startswith("Horizontal"):
        pos = c2.slider("y [m]", float(y0), float(y1), float((y0 + y1) / 2), key=f"lp.p.{key}", format="%.4g")
        return (x0, pos), (x1, pos), "x [m]"
    pos = c2.slider("x [m]", float(x0), float(x1), float((x0 + x1) / 2), key=f"lp.p.{key}", format="%.4g")
    return (pos, y0), (pos, y1), "y [m]"


def _analysis_laplace(rs, cfg, diag):
    st.markdown("#### Solver convergence")
    _solver_metrics(diag)
    m = mesh(rs.files[-1])
    f = rs.fields[0]
    vals = L.scalar_values(m, f.name)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(P.histogram(vals, f.name, f.unit), width="stretch", theme=None)
    with c2:
        x0, x1, y0, y1 = L.bounds2d(m)
        a, b, xl = _line_controls(rs, rs.run_id, x0, x1, y0, y1)
        dist, s, pts = L.line_profile(m, {f.name: vals}, a, b)
        coord = pts[:, 0] if xl.startswith("x") else pts[:, 1]
        st.plotly_chart(P.profile(coord, {f.label: s[f.name]}, xl, f"{f.name} [{f.unit}]", "Field along line"),
                        width="stretch", theme=None)


def _analysis_heat(rs, cfg, diag):
    hist = diag.get("time_history")
    if not hist:
        hist = []
        for t, p in zip(rs.times, rs.files):
            mm = mesh(p)
            v = L.scalar_values(mm, "T")
            s = L.statistics(mm, v)
            hist.append({"time": t, **s})
        st.caption("Solver did not provide a time history; computed from the snapshots.")
    tdisp = st.radio("Temperature unit", ["K", "°C"], horizontal=True, key=f"a.tu.{rs.run_id}")
    conv = (lambda v: v - 273.15) if tdisp == "°C" else (lambda v: v)
    first, last = hist[0], hist[-1]
    c = st.columns(5)
    c[0].metric(f"Final max [{tdisp}]", f"{conv(last['max']):.5g}")
    c[1].metric(f"Final min [{tdisp}]", f"{conv(last['min']):.5g}")
    c[2].metric(f"Final mean [{tdisp}]", f"{conv(last['mean']):.5g}")
    c[3].metric("Mean change ΔT [K]", f"{last['mean'] - first['mean']:+.4g}")
    c[4].metric("Time steps", f"{diag.get('time_steps', len(hist) - 1):,}")
    st.plotly_chart(P.time_history(hist, tdisp, conv), width="stretch", theme=None)
    st.markdown("#### Solver convergence")
    _solver_metrics(diag)


def _analysis_ns(rs, cfg, diag):
    stt = diag.get("statistics", {})
    prob = cfg.get("problem", {})
    c = st.columns(4)
    if stt:
        c[0].metric("Max speed [m/s]", f"{stt.get('max_speed', float('nan')):.5g}")
        c[1].metric("Mean speed [m/s]", f"{stt.get('mean_speed', float('nan')):.5g}")
        c[2].metric("Pressure min [Pa]", f"{stt.get('pressure_min', float('nan')):.5g}")
        c[3].metric("Pressure max [Pa]", f"{stt.get('pressure_max', float('nan')):.5g}")
    nl = diag.get("nonlinear", {})
    c = st.columns(4)
    c[0].metric("Reynolds number", f"{diag.get('reynolds', prob.get('reynolds', 0)):,.4g}")
    c[1].metric("Nonlinear iterations", f"{nl.get('iterations', '—')}")
    c[2].metric("Final residual", f"{nl.get('final_residual', float('nan')):.2e}")
    c[3].metric("Linear solver", diag.get("linear_solver", {}).get("type", "—"))
    if "primary_vortex_center" in stt:
        x, y = stt["primary_vortex_center"]
        st.caption(f"Primary vortex centre (min ψ = {stt.get('psi_min', 0):.5g} m²/s) at x = {x:.4g} m, y = {y:.4g} m "
                   f"(nearest grid node).")
    if nl.get("history"):
        st.plotly_chart(P.convergence(nl["history"], prob.get("nonlinear_tolerance")), width="stretch", theme=None)
    m = mesh(rs.files[-1])
    vel = np.asarray(m.point_data["velocity"])
    dom = cfg.get("domain", {})
    x0, y0, lx, ly = dom.get("x0", 0), dom.get("y0", 0), dom.get("lx", 1), dom.get("ly", 1)
    st.markdown("#### Centreline velocity profiles")
    _, sv, pv_ = L.line_profile(m, {"u": vel[:, 0]}, (x0 + lx / 2, y0), (x0 + lx / 2, y0 + ly))
    _, sh, ph_ = L.line_profile(m, {"v": vel[:, 1]}, (x0, y0 + ly / 2), (x0 + lx, y0 + ly / 2))
    ghia = _ghia_case(cfg)
    if ghia:
        U = ghia
        re_key = min(P.GHIA_U, key=lambda r: abs(r - prob.get("reynolds", 0)))
        fig = P.ghia_figure(re_key, (pv_[:, 1] - y0) / ly, sv["u"] / U, (ph_[:, 0] - x0) / lx, sh["v"] / U)
        st.plotly_chart(fig, width="stretch", theme=None)
        yi = np.interp(P.GHIA_Y, (pv_[:, 1] - y0) / ly, sv["u"] / U)
        err = float(np.nanmax(np.abs(yi - np.array(P.GHIA_U[re_key]))))
        st.caption(f"Benchmark: Ghia, Ghia & Shin (1982), Re = {re_key}. Maximum deviation of u/U at the tabulated "
                   f"points: {err:.3g}. This is a comparison, not a formal verification.")
    else:
        c1, c2 = st.columns(2)
        c1.plotly_chart(P.profile(pv_[:, 1], {"u": sv["u"]}, "y [m]", "u [m/s]", "u along x = centre"),
                        width="stretch", theme=None)
        c2.plotly_chart(P.profile(ph_[:, 0], {"v": sh["v"]}, "x [m]", "v [m/s]", "v along y = centre"),
                        width="stretch", theme=None)
        st.caption("Ghia et al. benchmark overlay appears for square lid-driven cavities at Re = 100, 400 or 1000.")


def _ghia_case(cfg) -> float | None:
    p = cfg.get("problem", {})
    d = cfg.get("domain", {})
    if p.get("preset") != "Lid-driven cavity" or abs(d.get("lx", 0) - d.get("ly", 1)) > 1e-12 * max(d.get("lx", 1), 1):
        return None
    re = p.get("reynolds", 0)
    if not any(abs(re - r) <= 0.01 * r for r in P.GHIA_U):
        return None
    b = p.get("boundaries", {})
    top = b.get("top", {})
    if top.get("type") != "Moving wall" or any(b.get(s, {}).get("type") != "No-slip wall" for s in ("left", "right", "bottom")):
        return None
    U, V = top.get("velocity") or (0, 0)
    return U if U > 0 and V == 0 else None


# ------------------------------------------------------------------ details, logs, downloads
def details(rec: dict, cfg: dict, diag: dict):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Domain & mesh")
        d, m = cfg.get("domain", {}), cfg.get("mesh", {})
        st.table({"Quantity": ["Origin", "Size", "Subdivisions", "Global refinement", "Cells", "Element degree"],
                  "Value": [f"({d.get('x0', 0):g}, {d.get('y0', 0):g}) m", f"{d.get('lx', 0):g} × {d.get('ly', 0):g} m",
                            f"{m.get('nx')} × {m.get('ny')}", str(m.get("global_refinement")),
                            f"{diag.get('n_cells', '—')}", f"Q{m.get('fe_degree', 1)}"]})
        st.markdown("#### Numerical settings")
        ls = cfg.get("linear_solver", {})
        st.table({"Setting": ["Backend", "Method", "Linear solver", "Preconditioner", "Max iterations", "Rel. tolerance"],
                  "Value": [rec.get("backend_label", rec.get("backend")), diag.get("method", "—"), ls.get("solver"),
                            ls.get("preconditioner"), str(ls.get("max_iterations")), f"{ls.get('relative_tolerance', 0):.1e}"]})
    with c2:
        st.markdown("#### Physical parameters (SI)")
        prob = cfg.get("problem", {})
        rows = []
        for k, v in prob.items():
            if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                rows.append((k.replace("_", " "), f"{v:g}" if isinstance(v, float) else str(v)))
            elif isinstance(v, dict) and "source" in v and "muparser_si" in v:
                rows.append((k.replace("_", " "), f"{v['source']} [{v['unit']}]"))
        st.table({"Parameter": [r[0] for r in rows], "Value": [r[1] for r in rows]})
        bcs = prob.get("boundaries", {})
        if bcs:
            st.markdown("#### Boundary conditions")
            out = []
            for side, b in bcs.items():
                desc = b.get("type")
                if b.get("value"):
                    desc += f": {b['value']['source']} [{b['value']['unit']}]"
                if b.get("h") is not None:
                    desc += f": h = {b['h']:g} W/(m²·K), T∞ = {b['ambient']['source']} [{b['ambient']['unit']}]"
                if b.get("velocity") and any(b["velocity"]):
                    desc += f": u = ({b['velocity'][0]:g}, {b['velocity'][1]:g}) m/s"
                out.append((side, desc))
            st.table({"Boundary": [o[0] for o in out], "Condition": [o[1] for o in out]})
    with st.expander("Generated parameter file (.prm)"):
        st.code(runs.read_text(rec["id"], "parameters.prm"), language="ini")
    if st.button("Load this configuration into the editor", icon=":material/edit:"):
        raw = cfg.get("inputs", {})
        st.session_state["reopen"] = (rec["family"], raw)
        st.switch_page({"laplace": "views/laplace.py", "heat": "views/heat.py",
                        "navier_stokes": "views/navier_stokes.py"}[rec["family"]])


def logs(rec: dict):
    log = runs.log_messages(rec["id"], 400)
    err = runs.read_text(rec["id"], "solver.err.log")
    st.markdown("**Solver output (stdout)**")
    st.code(log or "(empty)", language="text")
    st.markdown("**Solver errors (stderr)**")
    st.code(err or "(empty)", language="text")


def downloads(rec: dict):
    d = runs.run_dir(rec["id"])
    groups = [
        ("VTU result files", [p for p in sorted((d / "output").glob("*.vtu"))], "application/xml"),
        ("VTK/PVD collection", [p for p in sorted((d / "output").glob("*.pvd"))], "application/xml"),
        ("Simulation logs", [p for p in (d / "solver.log", d / "solver.err.log") if p.exists()], "text/plain"),
        ("Parameter file", [d / "parameters.prm"], "text/plain"),
        ("Configuration & diagnostics", [p for p in (d / "config.json", d / "diagnostics.json") if p.exists()],
         "application/json"),
    ]
    with st.container(border=True):
        st.markdown("<div class='pl-section-title'>Everything</div>", unsafe_allow_html=True)
        st.download_button("Download all run artifacts (.zip)", data=runs.zip_run(rec["id"]),
                           file_name=f"{rec['id']}.zip", mime="application/zip", type="primary",
                           icon=":material/folder_zip:")
    for title, files, mime in groups:
        files = [f for f in files if f.exists()]
        if not files:
            continue
        with st.expander(f"{title} ({len(files)})", expanded=len(files) <= 3):
            for f in files[:200]:
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"<span class='pl-mono' style='font-size:.85rem'>{f.relative_to(d)}</span> "
                            f"<span style='color:#A6B6C8;font-size:.75rem'>{f.stat().st_size / 1024:,.1f} KiB</span>",
                            unsafe_allow_html=True)
                c2.download_button("Download", data=f.read_bytes(), file_name=f.name, mime=mime,
                                   key=f"dl.{rec['id']}.{f.relative_to(d)}", width="stretch")
            if len(files) > 200:
                st.caption("Showing the first 200 files; the ZIP contains all of them.")


def render(run_id: str):
    rec = runs.refresh(run_id)
    if not rec:
        _no_data("This run no longer exists.")
        return
    cfg = runs.config(run_id)
    diag = runs.diagnostics(run_id)
    header(rec, cfg, diag)
    if rec["status"] in runs.ACTIVE:
        st.info("This simulation is still running. Results appear here when it completes.")
        from components.run_panel import run_status
        run_status(run_id, rec["family"])
        return
    if rec["status"] != "completed":
        st.error(rec.get("error") or "The run did not complete.")
        t1, t2, t3 = st.tabs(["Logs", "Run details", "Downloads"])
        with t1:
            logs(rec)
        with t2:
            details(rec, cfg, diag)
        with t3:
            downloads(rec)
        return
    try:
        rs = L.discover(run_id)
    except L.ResultError as e:
        st.error(f"Results could not be loaded: {e}")
        return
    t1, t2, t3, t4, t5 = st.tabs(["Viewer", "Analysis", "Run details", "Logs", "Downloads"])
    with t1:
        viewer(rs, rec, cfg)
    with t2:
        try:
            analysis(rs, rec, cfg, diag)
        except Exception as e:  # noqa: BLE001
            st.error("Analysis could not be computed from the result files.")
            with st.expander("Technical details"):
                st.exception(e)
    with t3:
        details(rec, cfg, diag)
    with t4:
        logs(rec)
    with t5:
        downloads(rec)
