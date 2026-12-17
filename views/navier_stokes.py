import streamlit as st

from backend.validation import units as U
from components.boundary_conditions import SIDE_NAMES, SIDES
from components.domain_preview import domain_figure
from components.mesh_editor import domain_section, mesh_section
from components.parameter_forms import field_label, linear_solver_section, number, select
from components.unit_selector import unit_input
from components.workspace import workspace

FAMILY, PREFIX = "navier_stokes", "ns"
ALL_PRESETS = ["Lid-driven cavity", "Flow past a cylinder"]


def form(ctx, backend):
    caps = backend.capabilities
    raw = {}
    with st.expander("A · Problem settings", expanded=True):
        ctx.default("name", "Flow simulation")
        raw["name"] = st.text_input("Simulation name", key=ctx.k("name"), max_chars=80)
        ctx.slot("name")
        supported = caps.get("presets", [])
        raw["preset"] = select(ctx, "preset", "Geometry preset", ALL_PRESETS,
                               format_func=lambda p: p if p in supported else f"{p} — not supported by this backend",
                               help="Flow past a cylinder needs a body-fitted mesh, which only the deal.II solver provides.")
        c1, c2 = st.columns(2)
        c1.text_input("Simulation mode", "Steady state", disabled=True,
                      help="Transient Navier–Stokes is not part of the current scope.")
        c2.text_input("Regime", "Incompressible, laminar", disabled=True)

    with st.expander("B · Fluid properties", expanded=True):
        raw["rho"] = unit_input(ctx, "rho", "Density", "ρ", "density", default_value=1.0)
        raw["mu"] = unit_input(ctx, "mu", "Dynamic viscosity", "μ", "dynamic_viscosity", default_value=0.01)
        try:
            rho = U.to_si(raw["rho"]["value"], "density", raw["rho"]["unit"])
            mu = U.to_si(raw["mu"]["value"], "dynamic_viscosity", raw["mu"]["unit"])
            field_label("Kinematic viscosity (calculated)", "ν = μ / ρ", U.QUANTITIES["kinematic_viscosity"].dimension_label)
            st.markdown(f"<div class='pl-estimate'><span>ν = <b>{mu / rho:.4e}</b> m²/s</span></div>",
                        unsafe_allow_html=True)
        except (TypeError, ZeroDivisionError, U.UnitError):
            pass

    with st.expander("C · Domain geometry", expanded=False):
        raw["domain"] = domain_section(ctx, {})
        if raw["preset"] == "Flow past a cylinder":
            st.markdown("**Cylinder** (same length unit as the domain)")
            c1, c2, c3 = st.columns(3)
            with c1:
                cx = number(ctx, "cylinder.cx", "Centre x", default=0.2, fmt="%g")
            with c2:
                cy = number(ctx, "cylinder.cy", "Centre y", default=0.2, fmt="%g")
            with c3:
                r = number(ctx, "cylinder.r", "Radius", default=0.05, fmt="%g")
            ctx.slot("cylinder")
            raw["cylinder"] = {"cx": cx, "cy": cy, "r": r}

    with st.expander("D · Velocity boundary conditions", expanded=False):
        types = caps.get("boundary_types", ["No-slip wall"])
        if caps.get("wall_velocity") == "tangential":
            st.caption("This backend models enclosed, wall-driven flow: walls may slide along themselves only.")
        bcs = {}
        for side in SIDES:
            key = f"bc.{side}"
            st.markdown(f"<span class='pl-side-tag'>{SIDE_NAMES[side]}</span>", unsafe_allow_html=True)
            t = select(ctx, f"{key}.type", f"{side} type", types, slot=False, label_visibility="collapsed")
            b = {"type": t}
            if t in ("Moving wall", "Inlet"):
                c1, c2, c3 = st.columns([1, 1, 0.9])
                with c1:
                    b["ux"] = number(ctx, f"{key}.ux", "uₓ", default=1.0 if side == "top" else 0.0, fmt="%g")
                with c2:
                    b["uy"] = number(ctx, f"{key}.uy", "u_y", default=0.0, fmt="%g")
                with c3:
                    b["unit"] = select(ctx, f"{key}.unit", "Unit", U.QUANTITIES["velocity"].symbols, slot=False)
            ctx.slot(key)
            bcs[side] = b
        raw["bc"] = bcs

    with st.expander("E · Pressure", expanded=False):
        modes = ["Zero mean", "Outlet pressure"]
        pm = select(ctx, "pressure.mode", "Pressure reference", modes,
                    help="Enclosed flows fix pressure only up to a constant: the solver imposes zero mean. "
                         "With an outlet, the do-nothing condition sets the outlet pressure.")
        p = {"mode": pm, "value": 0.0, "unit": "Pa"}
        if pm == "Outlet pressure":
            p.update(unit_input(ctx, "pressure", "Outlet pressure", "p_out", "pressure", default_value=0.0, slot=False))
        raw["pressure"] = p

    with st.expander("F · Numerical settings", expanded=False):
        if backend.is_stub:
            st.warning("The stub uses a stream-function/vorticity finite-difference method, **not** the planned "
                       "Taylor–Hood Q₂/Q₁ elements. The deal.II solver uses Q₂ velocity and Q₁ pressure — two "
                       "different finite element spaces, which keeps the discrete problem inf-sup stable "
                       "without pressure stabilisation.")
        else:
            st.info("Taylor–Hood Q₂/Q₁: velocity uses biquadratic (Q₂) and pressure bilinear (Q₁) elements. "
                    "This pair is inf-sup stable, so no pressure stabilisation is needed.")
        raw["mesh"] = mesh_section(ctx, caps, {}, FAMILY, backend.is_stub)
        st.markdown("**Nonlinear iteration**")
        c1, c2, c3 = st.columns(3)
        with c1:
            nm = select(ctx, "nonlinear.method", "Linearisation", caps.get("nonlinear_methods", ["Picard"]),
                        help="Picard: robust, linear convergence. Newton: quadratic convergence near the solution.")
        with c2:
            ni = number(ctx, "nonlinear.max_iter", "Max iterations", default=300, integer=True, min_value=1)
        with c3:
            nt = number(ctx, "nonlinear.tol", "Tolerance", default=1e-7, fmt="%.1e")
        raw["nonlinear"] = {"method": nm, "max_iter": ni, "tol": nt}
        st.markdown("**Linear solver**")
        raw["solver"] = linear_solver_section(ctx, caps, {})
    return raw


def math_preview(raw, cfg):
    st.markdown("**Steady incompressible Navier–Stokes**")
    st.latex(r"\rho\,(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \mu\,\nabla^2\mathbf{u} + \rho\,\mathbf{f}")
    st.latex(r"\nabla\cdot\mathbf{u} = 0")
    st.caption("General transient form ρ(∂u/∂t + u·∇u) = −∇p + μ∇²u + ρf — the current scope solves the steady case, f = 0.")
    st.latex(r"\nu = \frac{\mu}{\rho}, \qquad Re = \frac{U\,L}{\nu}")
    if cfg is not None:
        p = cfg.problem
        st.latex(rf"\rho = {p.density:g}\,\mathrm{{kg/m^3}},\;\mu = {p.dynamic_viscosity:g}\,\mathrm{{Pa\,s}},\;"
                 rf"\nu = {p.kinematic_viscosity:.4g}\,\mathrm{{m^2/s}}")
        st.latex(rf"U = {p.velocity_scale:g}\,\mathrm{{m/s}},\; L = {p.length_scale:g}\,\mathrm{{m}}"
                 rf"\;\Rightarrow\; Re = {p.reynolds:,.4g}")
        st.caption("U is the largest boundary speed; L is the domain width (cavity) or the cylinder diameter. "
                   "Re compares inertial to viscous forces: low Re flows are smooth and viscous-dominated; "
                   "as Re grows, boundary layers thin and secondary vortices appear.")
    st.markdown("**Boundary conditions**")
    for side in SIDES:
        b = raw["bc"][side]
        G = rf"\quad \text{{on }} \Gamma_{{\text{{{side}}}}}"
        if b["type"] == "No-slip wall":
            st.latex(rf"\mathbf{{u}} = \mathbf{{0}}{G}")
        elif b["type"] in ("Moving wall", "Inlet"):
            st.latex(rf"\mathbf{{u}} = ({b.get('ux', 0):g},\,{b.get('uy', 0):g})\,\mathrm{{{b.get('unit', 'm/s')}}}{G}")
        else:
            st.latex(rf"\big(\mu\nabla\mathbf{{u}} - p\,I\big)\,\mathbf{{n}} = -p_{{out}}\,\mathbf{{n}}{G}")
    st.markdown("**Pressure** — " + ("zero mean over Ω (enclosed flow)" if raw["pressure"]["mode"] == "Zero mean"
                                     else "fixed by the outlet condition"))
    st.markdown("**Variables** — **u** velocity [m/s], p pressure [Pa], ρ density [kg/m³], μ dynamic viscosity "
                "[Pa·s], **f** body force per unit mass [m/s²]. ∇·u = 0 is the incompressibility constraint.")


def domain_preview(raw):
    d, mesh = raw["domain"], raw["mesh"]
    vel = {s: (raw["bc"][s].get("ux", 0) or 0, raw["bc"][s].get("uy", 0) or 0) for s in SIDES
           if raw["bc"][s]["type"] in ("Moving wall", "Inlet")}
    fig = domain_figure(d["x0"], d["y0"], d["lx"], d["ly"], d["unit"], {s: raw["bc"][s]["type"] for s in SIDES},
                        mesh["nx"], mesh["ny"], mesh["refine"], cylinder=raw.get("cylinder"), velocities=vel)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


workspace(FAMILY, PREFIX, "Incompressible laminar flow", "Fluid Dynamics Solver",
          "Simulate incompressible laminar fluid flow and visualize velocity and pressure fields.",
          form, math_preview, domain_preview)
