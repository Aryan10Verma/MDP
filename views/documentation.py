import streamlit as st

from components.theme import page_header

page_header("Learning centre", "Documentation", "Theory behind the three solver families and the finite element method.")

t0, t1, t2, t3, t4 = st.tabs(["Finite element method", "Laplace / Poisson", "Heat transfer", "Fluid dynamics",
                              "Using the app"])

with t0:
    st.markdown("### The finite element method in six steps")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1 · Domain discretisation.** The domain Ω is split into non-overlapping cells — here "
                    "quadrilaterals from a structured, optionally refined grid.")
        st.markdown("**2 · Elements and nodes.** On each cell, the unknown is approximated by polynomials. "
                    "Continuous Lagrange elements Q_p place nodes so the approximation is continuous across cells.")
        st.latex(r"u_h(\mathbf{x}) = \sum_{j=1}^{N} U_j\,\varphi_j(\mathbf{x})")
        st.markdown("**3 · Weak formulation.** Multiply the PDE by a test function v and integrate by parts. "
                    "For the Poisson problem:")
        st.latex(r"\int_\Omega k\,\nabla u\cdot\nabla v\,dx = \int_\Omega f\,v\,dx + \int_{\Gamma_N} q\,v\,ds"
                 r"\quad \forall v \in V_0")
        st.markdown("Neumann data enters naturally through the boundary integral; Dirichlet data is imposed on the "
                    "trial space.")
    with c2:
        st.markdown("**4 · Assembly.** Element integrals are evaluated with Gauss quadrature and summed into a "
                    "sparse global system:")
        st.latex(r"A\,U = F, \qquad A_{ij} = \int_\Omega k\,\nabla\varphi_j\cdot\nabla\varphi_i\,dx")
        st.markdown("**5 · Solving.** Linear systems use Krylov methods (CG for symmetric positive definite "
                    "matrices, GMRES otherwise) with a preconditioner, or a sparse direct factorisation. Nonlinear "
                    "problems such as Navier–Stokes are linearised (Picard or Newton) and solved repeatedly.")
        st.markdown("**6 · Post-processing.** Nodal values are written to VTU files; this app reads them with "
                    "PyVista to draw colour maps, contours, vectors and streamlines, and to compute statistics.")
    st.info("Accuracy depends on mesh size h and element degree p. For smooth solutions with Q_p elements, the "
            "error typically behaves like O(h^{p+1}) in the L² norm and O(h^p) in the H¹ semi-norm — which is what "
            "manufactured-solution tests check.")

with t1:
    st.markdown("### Laplace and Poisson equations")
    st.latex(r"-\nabla\cdot\big(k(x,y)\,\nabla u\big) = f(x,y) \quad\text{in }\Omega")
    st.markdown("With f = 0 this is the **Laplace equation**; with constant k it reduces to ∇²u = 0. A nonzero "
                "source gives the **Poisson equation**. Solutions are smooth inside the domain and attain their "
                "extreme values on the boundary when f = 0 (maximum principle).")
    st.markdown("| Interpretation | u | k | f | flux q |\n|---|---|---|---|---|\n"
                "| Electrostatics | potential φ [V] | permittivity ε [F/m] | charge density [C/m³] | surface charge [C/m²] |\n"
                "| Steady conduction | temperature T [K] | conductivity [W/(m·K)] | heat source [W/m³] | heat flux [W/m²] |\n"
                "| Generic | dimensionless | dimensionless | dimensionless | dimensionless |")
    st.markdown("**Boundary conditions**")
    st.latex(r"u = g \;\text{ on } \Gamma_D \qquad\qquad k\,\frac{\partial u}{\partial n} = q \;\text{ on } \Gamma_N")
    st.markdown("At least one Dirichlet boundary is needed: with Neumann conditions everywhere, u is determined only "
                "up to a constant and a solution exists only if the data balance (∫f + ∮q = 0).")
    st.markdown("**Manufactured solution check.** Choosing u = sin(πx)sin(πy) on the unit square gives "
                "f = 2π²sin(πx)sin(πy) with u = 0 on the boundary; the preset of that name lets you compare "
                "the computed maximum with the exact value 1.")

with t2:
    st.markdown("### Transient heat conduction")
    st.latex(r"\rho c_p\,\frac{\partial T}{\partial t} = \nabla\cdot(k\,\nabla T) + Q")
    st.markdown("- **ρ** density [kg/m³] and **cₚ** specific heat [J/(kg·K)]: how much energy a volume stores per "
                "kelvin.\n- **k** thermal conductivity [W/(m·K)]: how easily heat flows.\n"
                "- **Q** volumetric heat generation [W/m³].")
    st.latex(r"\alpha = \frac{k}{\rho c_p}\;[\mathrm{m^2/s}], \qquad t_{diff} \sim \frac{L^2}{\alpha}")
    st.markdown("The thermal diffusivity α sets how quickly temperature changes spread: aluminium "
                "(α ≈ 8.4×10⁻⁵ m²/s) equalises a 10 cm plate in about two minutes, steel (≈1.2×10⁻⁵ m²/s) "
                "takes several times longer.")
    st.markdown("**Initial condition** T(x, y, t₀) is required. **Boundary conditions**: fixed temperature "
                "(Dirichlet), prescribed flux (Neumann), insulated (zero flux), or convection to an ambient "
                "temperature (Robin): −k ∂T/∂n = h(T − T∞).")
    st.markdown("**Time integration: the θ-method.** After FEM discretisation in space, M dT/dt + K T = F. "
                "The θ-method blends the old and new time levels:")
    st.latex(r"(M + \theta\Delta t K)\,T^{n+1} = (M - (1-\theta)\Delta t K)\,T^n + \Delta t\big[\theta F^{n+1} + (1-\theta)F^n\big]")
    st.markdown("θ = 1 is **backward Euler** (first order, strongly damping, unconditionally stable). θ = ½ is "
                "**Crank–Nicolson** (second order, unconditionally stable, but it can show slowly decaying "
                "oscillations when initial and boundary data are discontinuous). θ < ½ is only conditionally stable.")

with t3:
    st.markdown("### Incompressible Navier–Stokes equations")
    st.latex(r"\rho\left(\frac{\partial\mathbf{u}}{\partial t} + \mathbf{u}\cdot\nabla\mathbf{u}\right) = -\nabla p + "
             r"\mu\nabla^2\mathbf{u} + \rho\mathbf{f}, \qquad \nabla\cdot\mathbf{u} = 0")
    st.markdown("- **Momentum conservation**: inertia (left) balances pressure forces, viscous friction and body "
                "forces.\n- **Mass conservation**: ∇·u = 0 says the fluid is incompressible — volume flowing into "
                "any region equals volume flowing out.\n- **Pressure** has no evolution equation of its own; it "
                "acts as the Lagrange multiplier that enforces ∇·u = 0. In closed cavities it is defined only up to "
                "a constant, so its mean is fixed to zero.\n- **Viscosity**: dynamic μ [Pa·s] and kinematic "
                "ν = μ/ρ [m²/s].")
    st.latex(r"Re = \frac{U L}{\nu}")
    st.markdown("The **Reynolds number** compares inertia to viscosity. Lid-driven cavity flow at Re = 100 has one "
                "main vortex near the top; by Re = 1000 the vortex moves toward the centre and corner vortices "
                "strengthen. Steady laminar solutions stop existing beyond a few thousand.")
    st.markdown("**Taylor–Hood elements.** Velocity and pressure must use compatible spaces (inf-sup / LBB "
                "condition). The Q₂/Q₁ pair — biquadratic velocity, bilinear pressure — satisfies it, so no "
                "pressure stabilisation is needed. The planned deal.II solver uses this pair. The Python "
                "development stub uses a different, finite-difference stream-function/vorticity method.")
    st.markdown("**Benchmark.** Ghia, Ghia & Shin (1982) tabulate centreline velocities for the lid-driven cavity "
                "at Re = 100–10 000; the results viewer overlays them for Re = 100, 400 and 1000.")

with t4:
    st.markdown("### Using PDE LAB")
    st.markdown(
        "1. **Choose an equation** on *New Simulation* or from the sidebar, and load a preset.\n"
        "2. **Enter values with units.** Every value is converted to SI before the solver sees it. Temperatures "
        "in °C are converted with the 273.15 K offset; temperature *differences* are not offset.\n"
        "3. **Write expressions** with x, y (metres) and t (seconds, heat only). Allowed: + − * / ^, parentheses, "
        "sin cos tan asin acos atan sinh cosh tanh exp log ln sqrt abs, pi or π. Implicit products like 2x or πx "
        "work. Expressions are parsed by a restricted parser — they are never executed as code.\n"
        "4. **Check the centre panel**: the full mathematical problem, the domain with boundary types and mesh, "
        "and the exact `.prm` file.\n"
        "5. **Run** when the validation panel shows no errors. Progress is shown only when the solver reports it.\n"
        "6. **Explore and export** in the Results Viewer.")
    st.markdown("### Solver backends")
    st.markdown("The application talks to solvers only through the `.prm` file and the output folder. The deal.II "
                "C++ executables are the real backend. Until they are built, a Python **stub** solver implements "
                "the same contract so the interface can be used and tested; every stub run is labelled.")
