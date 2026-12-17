import streamlit as st

from backend.solvers.registry import backends
from components.parameter_forms import load_presets
from components.theme import page_header

page_header("Start", "New Simulation", "Pick an equation family and a starting configuration. Everything stays editable.")

FAMS = [
    ("laplace", "lap", "Laplace / Poisson", "views/laplace.py", r"-\nabla\cdot(k\nabla u) = f",
     "Steady scalar fields: potentials, steady conduction, manufactured-solution checks."),
    ("heat", "heat", "Transient heat", "views/heat.py", r"\rho c_p\,\partial_t T = \nabla\cdot(k\nabla T) + Q",
     "Temperature evolution with θ-method time stepping and convective boundaries."),
    ("navier_stokes", "ns", "Navier–Stokes", "views/navier_stokes.py",
     r"\rho(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \mu\nabla^2\mathbf{u}",
     "Steady incompressible laminar flow: lid-driven cavity, flow past a cylinder."),
]


def _go(fam, prefix, page, preset_name):
    from components.parameter_forms import FormContext, apply_preset
    ctx = FormContext(prefix)
    apply_preset(ctx, load_presets(fam)[preset_name])
    st.session_state[ctx.k("_initialized")] = True
    st.session_state[ctx.k("_preset")] = preset_name
    st.session_state[f"{prefix}._preset_choice"] = preset_name
    st.session_state["_goto"] = page


cols = st.columns(3, gap="medium")
for col, (fam, prefix, title, page, eq, text) in zip(cols, FAMS):
    with col.container(border=True):
        st.markdown(f"<div class='pl-card-title'>{title}</div>", unsafe_allow_html=True)
        st.latex(eq)
        st.markdown(f"<div class='pl-card-text'>{text}</div>", unsafe_allow_html=True)
        dealii, stub = backends(fam)
        st.caption(("deal.II executable found." if dealii.available else
                    "deal.II executable not built — runs will use the labelled Python stub.")
                   + f"  Stub method: {stub.capabilities['method'].split('(')[0].strip()}.")
        presets = load_presets(fam)
        for name, p in presets.items():
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(p.get("description", ""))
                st.button("Use this preset", key=f"np.{fam}.{name}", on_click=_go, args=(fam, prefix, page, name),
                          width="stretch", icon=":material/arrow_forward:")

goto = st.session_state.pop("_goto", None)
if goto:
    st.switch_page(goto)
