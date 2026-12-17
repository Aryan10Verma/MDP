import streamlit as st

from backend.validation import units as U
from components.boundary_conditions import SIDE_NAMES, SIDES, tex, unit_tex
from components.domain_preview import domain_figure
from components.equation_editor import expression_input
from components.mesh_editor import domain_section, mesh_section
from components.parameter_forms import field_label, linear_solver_section, number, select
from components.unit_selector import unit_input
from components.workspace import workspace

FAMILY, PREFIX = "heat", "heat"
T_UNITS = ["K", "°C"]


def form(ctx, backend):
    caps = backend.capabilities
    raw = {}
    with st.expander("A · Simulation settings", expanded=True):
        ctx.default("name", "Heat simulation")
        raw["name"] = st.text_input("Simulation name", key=ctx.k("name"), max_chars=80)
        ctx.slot("name")
        c1, c2 = st.columns(2)
        c1.text_input("Material model", "Isotropic, constant properties", disabled=True,
                      help="Spatially varying properties are not implemented by the current solvers.")
        c2.text_input("Domain", "2D rectangle", disabled=True)

    with st.expander("B · Physical properties", expanded=True):
        raw["rho"] = unit_input(ctx, "rho", "Density", "ρ", "density", default_value=2700,
                                description="Mass per unit volume.")
        raw["cp"] = unit_input(ctx, "cp", "Specific heat capacity", "cₚ", "specific_heat", default_value=900,
                               description="Energy needed to raise 1 kg by 1 K.")
        raw["k"] = unit_input(ctx, "k", "Thermal conductivity", "k", "thermal_conductivity", default_value=205,
                              description="Measures how efficiently a material conducts heat.")
        try:
            rho = U.to_si(raw["rho"]["value"], "density", raw["rho"]["unit"])
            cp = U.to_si(raw["cp"]["value"], "specific_heat", raw["cp"]["unit"])
            k = U.to_si(raw["k"]["value"], "thermal_conductivity", raw["k"]["unit"])
            alpha = k / (rho * cp)
            field_label("Thermal diffusivity (calculated)", "α = k / (ρ cₚ)", U.QUANTITIES["thermal_diffusivity"].dimension_label)
            st.markdown(f"<div class='pl-estimate'><span>α = <b>{alpha:.4e}</b> m²/s</span>"
                        f"<span>= {alpha * 1e6:.4g} mm²/s</span></div>", unsafe_allow_html=True)
        except (TypeError, ZeroDivisionError, U.UnitError):
            st.caption("α will be shown once ρ, cₚ and k are valid.")
        st.markdown("")
        mode = select(ctx, "source.mode", "Volumetric heat source Q", ["zero", "expression"], slot=False,
                      format_func=lambda s: {"zero": "None (Q = 0)", "expression": "Expression Q(x, y, t)"}[s])
        if mode == "expression":
            s = expression_input(ctx, "source", "Heat source Q", "Q", quantity="volumetric_heat",
                                 variables=("x", "y", "t"), default_text="1e5",
                                 examples=["1e5", "1e6*exp(-((x-0.05)^2+(y-0.05)^2)/0.0001)", "1e5*sin(pi*t/10)^2"])
            raw["source"] = {"mode": mode, **s}
        else:
            raw["source"] = {"mode": "zero", "value": "0", "unit": "W/m³"}
            ctx.slot("source")

    with st.expander("C · Domain geometry", expanded=False):
        raw["domain"] = domain_section(ctx, {})

    with st.expander("D · Initial temperature  T(x, y, t₀)", expanded=False):
        mode = select(ctx, "initial.mode", "Initial condition", ["uniform", "expression"], slot=False,
                      format_func=lambda s: {"uniform": "Uniform temperature", "expression": "Spatial expression"}[s])
        ini = expression_input(ctx, "initial", "Initial temperature", r"T(x,y,t_0)", quantity="temperature",
                               default_text="300", unit_choices=T_UNITS,
                               examples=["300", "300 + 100*sin(pi*x)*sin(pi*y)", "293.15 + 50*x"])
        raw["initial"] = {"mode": mode, **ini}

    with st.expander("E · Boundary conditions", expanded=False):
        st.caption("Dirichlet: fixed T.  Neumann: k ∂T/∂n = q (heat flux into the domain).  Insulated: q = 0.  "
                   "Robin (convection): −k ∂T/∂n = h (T − T∞).")
        types = caps.get("boundary_types", ["Dirichlet"])
        bcs = {}
        for side in SIDES:
            key = f"bc.{side}"
            st.markdown(f"<span class='pl-side-tag'>{SIDE_NAMES[side]}</span>", unsafe_allow_html=True)
            t = select(ctx, f"{key}.type", f"{side} type", types, slot=False, label_visibility="collapsed")
            b = {"type": t}
            if t == "Dirichlet":
                b.update(expression_input(ctx, key, "Temperature", "T", quantity="temperature", unit_choices=T_UNITS,
                                          variables=("x", "y", "t"), default_text="300", show_label=False, slot=False,
                                          examples=["300", "300 + 50*sin(pi*t/60)"]))
            elif t == "Neumann":
                b.update(expression_input(ctx, key, "Heat flux", r"k\,\partial_n T", quantity="heat_flux",
                                          variables=("x", "y", "t"), default_text="1000", show_label=False, slot=False))
            elif t == "Robin":
                c1, c2 = st.columns(2)
                with c1:
                    b["h"] = unit_input(ctx, f"{key}.h", "Heat-transfer coeff.", "h", "heat_transfer_coeff",
                                        default_value=25, slot=False, show_si=False)
                with c2:
                    b["ambient"] = expression_input(ctx, f"{key}.ambient", "Ambient temperature", r"T_\infty",
                                                    quantity="temperature", unit_choices=T_UNITS,
                                                    variables=("x", "y", "t"), default_text="293.15", slot=False)
            ctx.slot(key)
            bcs[side] = b
        raw["bc"] = bcs

    with st.expander("F · Time stepping", expanded=True):
        tm = {}
        c1, c2, c3, c4 = st.columns([1, 1, 1, 0.9])
        with c1:
            tm["t0"] = number(ctx, "time.t0", "Initial time t₀", default=0.0, fmt="%g")
        with c2:
            tm["t_end"] = number(ctx, "time.t_end", "Final time", default=30.0, fmt="%g")
        with c3:
            tm["dt"] = number(ctx, "time.dt", "Time step Δt", default=0.25, fmt="%g")
        with c4:
            tm["unit"] = select(ctx, "time.unit", "Unit", U.QUANTITIES["time"].symbols)
        try:
            n = (tm["t_end"] - tm["t0"]) / tm["dt"]
            whole = abs(n - round(n)) <= 1e-9 * max(1, n)
            st.markdown(f"<div class='pl-estimate'><span>Number of steps N = (t_end − t₀)/Δt = "
                        f"<b>{n:.6g}</b></span><span>{'✓ whole number' if whole else '✗ not a whole number'}"
                        f"</span></div>", unsafe_allow_html=True)
        except (TypeError, ZeroDivisionError):
            pass
        methods = caps.get("time_methods", ["Backward Euler"])
        c5, c6 = st.columns(2)
        with c5:
            tm["method"] = select(ctx, "time.method", "Time integration", methods,
                                  help="θ = 1: backward Euler (L-stable, 1st order). θ = ½: Crank–Nicolson (2nd order).")
        with c6:
            if tm["method"] == "θ-method":
                tm["theta"] = number(ctx, "time.theta", "θ", default=0.75, min_value=0.0, max_value=1.0, step=0.05)
            else:
                tm["theta"] = {"Backward Euler": 1.0, "Crank–Nicolson": 0.5}[tm["method"]]
                st.text_input("θ", f"{tm['theta']:g}", disabled=True)
        theta = tm["theta"]
        st.latex(rf"\left(M + {theta:g}\,\Delta t\,K\right)T^{{n+1}} = \left(M - {1 - theta:g}\,\Delta t\,K\right)T^n"
                 rf" + \Delta t\left[{theta:g}\,F^{{n+1}} + {1 - theta:g}\,F^n\right]")
        tm["snapshot_every"] = number(ctx, "time.snapshot_every", "Write a snapshot every … steps", default=4,
                                      integer=True, min_value=1, help="The final state is always written.")
        raw["time"] = tm

    with st.expander("G · Mesh", expanded=False):
        raw["mesh"] = mesh_section(ctx, caps, {}, FAMILY, backend.is_stub)
    with st.expander("H · Linear solver", expanded=False):
        raw["solver"] = linear_solver_section(ctx, caps, {})
    return raw


def math_preview(raw, cfg):
    st.markdown("**Transient heat conduction**")
    st.latex(r"\rho c_p\,\frac{\partial T}{\partial t} = \nabla\cdot(k\,\nabla T) + Q \quad \text{in } \Omega\times(t_0, t_{end}]")
    st.latex(r"\frac{\partial T}{\partial t} = \alpha\,\nabla^2 T + \frac{Q}{\rho c_p}, \qquad \alpha = \frac{k}{\rho c_p}")
    if cfg is not None:
        p = cfg.problem
        st.latex(rf"\rho = {p.density:g}\,\mathrm{{kg/m^3}},\; c_p = {p.specific_heat:g}\,\mathrm{{J/(kg\,K)}},\;"
                 rf" k = {p.conductivity:g}\,\mathrm{{W/(m\,K)}},\; \alpha = {p.diffusivity:.4g}\,\mathrm{{m^2/s}}")
    q = tex(raw["source"]["value"], ("x", "y", "t")) if raw["source"]["mode"] != "zero" else "0"
    st.latex(rf"Q(x,y,t) = {q}{unit_tex(raw['source']['unit'])}")
    st.latex(rf"T(x,y,t_0) = {tex(raw['initial']['value'])}{unit_tex(raw['initial']['unit'])}")
    st.markdown("**Boundary conditions**")
    for side in SIDES:
        b = raw["bc"][side]
        G = rf"\quad \text{{on }} \Gamma_{{\text{{{side}}}}}"
        if b["type"] == "Dirichlet":
            st.latex(rf"T = {tex(b['value'], ('x', 'y', 't'))}{unit_tex(b['unit'])}{G}")
        elif b["type"] == "Neumann":
            st.latex(rf"k\,\frac{{\partial T}}{{\partial n}} = {tex(b['value'], ('x', 'y', 't'))}{unit_tex(b['unit'])}{G}")
        elif b["type"] == "Insulated":
            st.latex(rf"k\,\frac{{\partial T}}{{\partial n}} = 0{G}")
        elif b["type"] == "Robin":
            hv = b.get("h", {}).get("value")
            hv = f"{hv:g}" if isinstance(hv, (int, float)) else "h"
            st.latex(rf"-k\,\frac{{\partial T}}{{\partial n}} = {hv}\,\big(T - "
                     rf"{tex(b['ambient']['value'], ('x', 'y', 't'))}{unit_tex(b['ambient']['unit'])}\big){G}")
    t = raw["time"]
    st.markdown("**Time discretisation**")
    st.markdown(f"{t['method']} (θ = {float(t['theta']):g}), t ∈ [{t['t0']:g}, {t['t_end']:g}] {t['unit']}, "
                f"Δt = {t['dt']:g} {t['unit']}"
                + (f", **{cfg.problem.n_steps:,} steps**, {cfg.estimates['snapshots']} snapshots." if cfg else "."))
    st.markdown("**Variables** — T temperature [K], ρ density [kg/m³], cₚ specific heat [J/(kg·K)], "
                "k conductivity [W/(m·K)], Q volumetric heat source [W/m³], t time [s], x, y [m].")


def domain_preview(raw):
    d, mesh = raw["domain"], raw["mesh"]
    fig = domain_figure(d["x0"], d["y0"], d["lx"], d["ly"], d["unit"], {s: raw["bc"][s]["type"] for s in SIDES},
                        mesh["nx"], mesh["ny"], mesh["refine"])
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


workspace(FAMILY, PREFIX, "Transient diffusion", "Transient Heat Transfer Solver",
          "Simulate temperature distribution and thermal diffusion over time.", form, math_preview, domain_preview)
