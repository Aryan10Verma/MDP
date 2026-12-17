import streamlit as st

from backend.solvers.registry import FAMILIES, backends
from components.sidebar import VERSION
from components.theme import page_header

page_header("Project", "About PDE LAB", "Configure. Simulate. Visualize. Understand.")

c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.markdown("PDE LAB is a multidisciplinary college project that makes selected finite element simulations "
                "accessible through a free web interface — without writing C++, editing parameter files, "
                "recompiling or switching to a separate visualization tool.")
    st.markdown("#### Architecture")
    st.code("Streamlit UI → Python validation & units → .prm generation → solver executable (deal.II C++)\n"
            "            → VTU + diagnostics.json → PyVista loading → Plotly views → downloads", language="text")
    st.markdown("The `.prm` file is the contract between the application and the numerical backend. The Python "
                "side never needs to know how a solver is implemented.")
    st.markdown("#### Scope")
    st.markdown("**In scope:** 2D finite element simulations; Laplace/Poisson with k(x,y) and f(x,y); transient heat "
                "with the θ-method / Crank–Nicolson; steady incompressible Navier–Stokes with Taylor–Hood Q₂/Q₁; "
                "VTU output; isolated run workspaces; Docker deployment.")
    st.markdown("**Out of scope for this cycle:** arbitrary user-defined PDEs, automatic solver derivation, 3D and "
                "CAD import, turbulence, compressible flow, multiphysics, MPI/cluster runs, cloud hosting, "
                "user accounts, native mobile apps.")
    st.markdown("#### Limitations")
    st.warning("This is an educational prototype. Results depend on the model, boundary conditions, mesh, "
               "discretisation and solver settings. Validate against known solutions or benchmarks before "
               "relying on them; it is not intended for production engineering use.")
with c2:
    with st.container(border=True):
        st.markdown(f"**Version** `{VERSION}`")
        st.markdown("**Stack** Streamlit · Python 3.10+ · deal.II 9.5+ (C++) · CMake · PyVista/VTK · Plotly · "
                    "Docker Compose")
        st.markdown("**Solver status**")
        for fam, name in FAMILIES.items():
            d, _ = backends(fam)
            st.markdown(f"- {name}: " + ("deal.II executable found" if d.available else "deal.II not built — Python stub"))
    with st.container(border=True):
        st.markdown("**Roadmap**")
        st.markdown("| Months | Focus |\n|---|---|\n| 1–3 | Core solvers, CMake, parameter handling, VTU |\n"
                    "| 4–6 | Navier–Stokes, Streamlit controls, execution pipeline |\n"
                    "| 7–9 | Interactive visualization, exports |\n| 10–12 | Verification, Docker, documentation |")
    with st.container(border=True):
        st.markdown("**Verification plan** — manufactured solutions with L²/H¹ error norms; analytical heat "
                    "profiles and time-step convergence; Ghia et al. lid-driven cavity data. Nothing is labelled "
                    "verified unless the check has been run.")
