import streamlit as st

from backend.validation import units as U
from components.boundary_conditions import SIDES, scalar_bc, tex, unit_tex
from components.domain_preview import domain_figure
from components.equation_editor import expression_input
from components.mesh_editor import domain_section, mesh_section
from components.parameter_forms import linear_solver_section, select
from components.workspace import workspace

FAMILY, PREFIX = "laplace", "lap"
EXAMPLES = ["1", "sin(pi*x)*sin(pi*y)", "x*y", "5*exp(-x^2-y^2)", "1 + 0.5*x", "2*pi^2*sin(pi*x)*sin(pi*y)"]


def form(ctx, backend):
    caps = backend.capabilities
    raw = {}
    with st.expander("A · Problem settings", expanded=True):
        ctx.default("name", "Poisson manufactured solution")
        raw["name"] = st.text_input("Simulation name", key=ctx.k("name"), max_chars=80)
        ctx.slot("name")
        c1, c2 = st.columns(2)
        with c1:
            raw["problem"] = select(ctx, "problem", "Problem type", ["Laplace", "Poisson"],
                                    help="Laplace: f = 0. Poisson: a source term f(x, y) is present.")
        with c2:
            raw["model"] = select(ctx, "model", "Physical interpretation", list(U.SCALAR_MODELS),
                                  help="Sets the meaning and units of u, k, f and the boundary flux.")
        c3, c4 = st.columns(2)
        c3.text_input("Spatial dimension", "2D", disabled=True)
        c4.text_input("Domain type", "Rectangle", disabled=True)
    m = U.SCALAR_MODELS[raw["model"]]

    with st.expander("B · Domain geometry", expanded=False):
        raw["domain"] = domain_section(ctx, {})

    with st.expander("C · Material / coefficient  k(x, y)", expanded=False):
        modes = ["constant", "expression"] if caps.get("variable_coefficient") else ["constant"]
        mode = select(ctx, "coefficient.mode", "Coefficient type", modes,
                      format_func=lambda s: {"constant": "Constant", "expression": "Spatial expression k(x, y)"}[s],
                      slot=False)
        if not caps.get("variable_coefficient"):
            st.caption("The selected solver supports constant coefficients only.")
        c = expression_input(ctx, "coefficient", f"Coefficient {m['k_label']}", m["k_label"],
                             quantity=m["k"], default_text="1", examples=EXAMPLES if mode == "expression" else ["1"],
                             description="Must be strictly positive everywhere in the domain.")
        raw["coefficient"] = {"mode": mode, **c}

    with st.expander("D · Source term  f(x, y)", expanded=False):
        if raw["problem"] == "Laplace":
            st.info("Laplace problem: the source term is f = 0. Switch the problem type to Poisson to add a source.")
            ctx.default("source.unit", U.QUANTITIES[m["f"]].symbols[0])
            raw["source"] = {"mode": "zero", "value": "0",
                             "unit": ctx.get("source.unit") if ctx.get("source.unit") in U.QUANTITIES[m["f"]].symbols
                             else U.QUANTITIES[m["f"]].symbols[0]}
            ctx.slot("source")
        else:
            mode = select(ctx, "source.mode", "Source type", ["zero", "constant", "expression"],
                          default="expression", slot=False,
                          format_func=lambda s: {"zero": "Zero", "constant": "Constant",
                                                 "expression": "Spatial expression f(x, y)"}[s])
            if mode == "zero":
                raw["source"] = {"mode": "zero", "value": "0", "unit": U.QUANTITIES[m["f"]].symbols[0]}
                ctx.slot("source")
            else:
                s = expression_input(ctx, "source", "Source f", "f", quantity=m["f"], default_text="1",
                                     examples=EXAMPLES)
                raw["source"] = {"mode": mode, **s}

    with st.expander("E · Boundary conditions", expanded=False):
        u, k = m["u_label"], m["k_label"]
        st.caption(f"Dirichlet: {u} = g on the side.  Neumann: {k} ∂{u}/∂n = q, with n the outward normal "
                   f"(q > 0 means flux into the domain).")
        bcs = {}
        types = caps.get("boundary_types", ["Dirichlet"])
        for side in SIDES:
            bcs[side] = scalar_bc(ctx, side, types, {"Dirichlet": m["u"], "Neumann": m["q"]},
                                  lhs={"Dirichlet": f"{u}", "Neumann": rf"{k}\,\partial_n {u}"},
                                  examples=["0", "1", "sin(pi*x)", "x*y"])
        raw["bc"] = bcs

    with st.expander("F · Mesh", expanded=False):
        raw["mesh"] = mesh_section(ctx, caps, {}, FAMILY, backend.is_stub)

    with st.expander("G · Linear solver", expanded=False):
        raw["solver"] = linear_solver_section(ctx, caps, {})
    return raw


def math_preview(raw, cfg):
    m = U.SCALAR_MODELS[raw["model"]]
    u, k = m["u_label"], m["k_label"]
    kk = tex(raw["coefficient"]["value"])
    ff = tex(raw["source"]["value"]) if raw["source"]["mode"] != "zero" else "0"
    st.markdown(f"**{raw['problem']} problem** — {raw['model'].lower()}")
    st.latex(rf"-\nabla\cdot\big({k}(x,y)\,\nabla {u}\big) = f(x,y) \quad \text{{in }} \Omega")
    d = raw["domain"]
    try:
        st.latex(rf"\Omega = ({d['x0']:g},\,{d['x0'] + d['lx']:g}) \times ({d['y0']:g},\,{d['y0'] + d['ly']:g})"
                 rf"\;\mathrm{{{d['unit'].replace('μ', 'mu ')}}}")
    except TypeError:
        pass
    st.latex(rf"{k}(x,y) = {kk}{unit_tex(raw['coefficient']['unit'])}")
    st.latex(rf"f(x,y) = {ff}{unit_tex(raw['source']['unit'])}")
    if raw["problem"] == "Laplace" and raw["coefficient"]["mode"] == "constant":
        st.caption(f"With constant {k} and f = 0 this is the Laplace equation ∇²{u} = 0.")
    st.markdown("**Boundary conditions**")
    for side in SIDES:
        b = raw["bc"][side]
        g = tex(b.get("value", "0"))
        if b["type"] == "Dirichlet":
            st.latex(rf"{u} = {g}{unit_tex(b.get('unit', ''))} \quad \text{{on }} \Gamma_{{\text{{{side}}}}}")
        else:
            st.latex(rf"{k}\,\frac{{\partial {u}}}{{\partial n}} = {g}{unit_tex(b.get('unit', ''))}"
                     rf" \quad \text{{on }} \Gamma_{{\text{{{side}}}}}")
    st.markdown("**Variables**")
    st.markdown(
        f"- `{u}` — unknown scalar field [{U.QUANTITIES[m['u']].si_symbol}]\n"
        f"- `{k}(x,y)` — coefficient [{U.QUANTITIES[m['k']].si_symbol}]\n"
        f"- `f(x,y)` — source [{U.QUANTITIES[m['f']].si_symbol}]\n"
        f"- `x, y` — spatial coordinates [m] (expressions are evaluated in metres)")
    if cfg is not None:
        st.markdown(f"**Discretisation** — Q{cfg.mesh.fe_degree} elements on {cfg.mesh.cells_x}×{cfg.mesh.cells_y} "
                    f"cells, {cfg.estimates['dofs']:,} unknowns, {cfg.linear_solver.solver} "
                    f"({cfg.linear_solver.preconditioner}).")


def domain_preview(raw):
    d, mesh = raw["domain"], raw["mesh"]
    fig = domain_figure(d["x0"], d["y0"], d["lx"], d["ly"], d["unit"], {s: raw["bc"][s]["type"] for s in SIDES},
                        mesh["nx"], mesh["ny"], mesh["refine"])
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


workspace(FAMILY, PREFIX, "Steady scalar fields", "Laplace & Poisson Solver",
          "Explore steady-state scalar fields using the finite element method.", form, math_preview, domain_preview)
