import streamlit as st

from backend.orchestration import runs
from backend.solvers.registry import FAMILIES, backends
from components import illustrations as ill
from components.sidebar import session_id
from components.simulation_viewer import FAMILY_NAMES
from components.theme import chip

st.markdown(f"""
<div class='pl-hero'>
  {ill.hero_mesh()}
  <div class='pl-kicker'>PDE LAB · Interactive finite element simulation platform</div>
  <h1>Explore the Mathematics Behind the Physical World.</h1>
  <p>Configure, execute, and visualize finite element simulations for heat transfer, potential fields,
  and fluid dynamics — all from your browser.</p>
</div>
""", unsafe_allow_html=True)
b1, b2, _ = st.columns([1.2, 1.2, 4])
if b1.button("Start New Simulation", type="primary", icon=":material/play_arrow:", width="stretch"):
    st.switch_page("views/simulation.py")
if b2.button("Explore Equations", icon=":material/menu_book:", width="stretch"):
    st.switch_page("views/documentation.py")

st.write("")
CARDS = [
    ("laplace", "Laplace / Poisson", r"\nabla\cdot(k\nabla u) + f = 0",
     "Study steady-state potential distributions and source-driven physical fields.",
     ["Electric potential", "Scalar fields", "2D colour maps"], ill.card_laplace(), "views/laplace.py"),
    ("heat", "Heat Transfer", r"\rho c_p\,\frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T) + Q",
     "Explore transient heat conduction and temperature propagation through materials.",
     ["Temperature distribution", "Time evolution", "Thermal gradients"], ill.card_heat(), "views/heat.py"),
    ("navier_stokes", "Fluid Dynamics",
     r"\rho(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \mu\nabla^2\mathbf{u},\;\; \nabla\cdot\mathbf{u}=0",
     "Explore fluid velocity, pressure, and incompressible laminar flow.",
     ["Velocity vectors", "Pressure contours", "Flow streamlines"], ill.card_fluid(), "views/navier_stokes.py"),
]
cols = st.columns(3, gap="medium")
for col, (fam, title, eq, text, tags, art, page) in zip(cols, CARDS):
    with col.container(border=True):
        st.markdown(f"<div class='pl-card-art'>{art}</div><div class='pl-card-title'>{title}</div>", unsafe_allow_html=True)
        st.latex(eq)
        st.markdown(f"<div class='pl-card-text'>{text}</div><div class='pl-tags'>"
                    + "".join(f"<span class='pl-side-tag'>{t}</span>" for t in tags) + "</div>", unsafe_allow_html=True)
        dealii, _ = backends(fam)
        st.caption("Backend: deal.II ✓" if dealii.available else "Backend: deal.II not built · Python stub available")
        if st.button("Open Simulation", key=f"open.{fam}", icon=":material/arrow_forward:", width="stretch"):
            st.switch_page(page)

st.write("")
st.markdown("<div class='pl-section-title' style='font-size:1.3rem'>Session overview</div>", unsafe_allow_html=True)
mine = runs.list_runs(session_id())
done = [r for r in mine if r["status"] == "completed"]
failed = [r for r in mine if r["status"] in ("failed", "cancelled")]
available = sum(1 for f in FAMILIES if backends(f)[0].available)
m = st.columns(5)
m[0].metric("Simulations this session", len(mine))
m[1].metric("Completed", len(done))
m[2].metric("Failed / cancelled", len(failed))
m[3].metric("Last simulation", mine[0]["name"][:22] if mine else "—")
m[4].metric("Solver families", f"{len(FAMILIES)}", help=f"deal.II executables built: {available} of {len(FAMILIES)}. "
            "The remaining families run on the labelled Python stub.")
if mine:
    with st.container(border=True):
        st.markdown("<div class='pl-section-title'>Recent activity</div>", unsafe_allow_html=True)
        for r in mine[:5]:
            c = st.columns([3, 2, 2, 1.2], vertical_alignment="center")
            c[0].markdown(f"**{r['name']}**")
            c[1].markdown(FAMILY_NAMES.get(r["family"], r["family"]))
            c[2].markdown(chip(r["status"]), unsafe_allow_html=True)
            if c[3].button("Open", key=f"recent.{r['id']}", width="stretch"):
                st.session_state["results_run"] = r["id"]
                st.switch_page("views/results.py")
else:
    st.caption("No simulations in this session yet. Statistics above reflect this session's actual runs.")

st.write("")
st.markdown("<div class='pl-section-title' style='font-size:1.3rem'>How PDE LAB Works</div>", unsafe_allow_html=True)
steps = [("Define the problem", "Choose an equation family and a geometry; start from a reproducible preset."),
         ("Configure parameters", "Physical properties with units, expressions, boundary and initial conditions."),
         ("Run the solver", "Validated settings become a .prm file for the solver, run in an isolated workspace."),
         ("Visualize results", "Interactive colour maps, contours, vectors, streamlines and time animation."),
         ("Export simulation data", "Download VTU files, logs, the .prm file, configuration JSON, or a ZIP.")]
st.markdown("<div class='pl-steps'>" + "".join(
    f"<div class='pl-step'><div class='pl-step-n'>0{i + 1}</div><div class='pl-step-t'>{t}</div>"
    f"<div class='pl-step-d'>{d}</div></div>" for i, (t, d) in enumerate(steps)) + "</div>", unsafe_allow_html=True)
st.caption("The card illustrations are decorative artwork, not simulation output.")
