# PDE LAB: Interactive PDE Solver

**Configure. Simulate. Visualize. Understand.**

PDE LAB is a multidisciplinary college project that makes selected finite element simulations usable from a browser. You pick a supported PDE, enter parameters with units, set boundary and initial conditions, run a solver, explore the results interactively and download the files.

> **Status (v0.1.0-dev).** The web app, the Python pipeline and the **deal.II Laplace/Poisson and heat solvers** are implemented and tested. The **deal.II Navier–Stokes solver is not written yet**. Until it exists, fluid runs use a clearly labelled Python *stub* solver. See [docs/prm-contract.md](docs/prm-contract.md#status).

## Supported problems

| Family | Equation | Implemented |
|---|---|---|
| Laplace / Poisson | −∇·(k(x,y)∇u) = f(x,y) | deal.II FE_Q(1–3), Dirichlet/Neumann, variable k, adaptive refinement · stub Q1 |
| Transient heat | ρcₚ ∂T/∂t = ∇·(k∇T) + Q | deal.II FE_Q(1–2), θ-method (backward Euler, Crank–Nicolson), Dirichlet/Neumann/insulated/Robin · stub Q1 |
| Navier–Stokes (steady) | ρ(u·∇)u = −∇p + μ∇²u, ∇·u = 0 | stub only: lid-driven cavity, stream-function/vorticity finite differences. Planned deal.II version: Taylor–Hood Q₂/Q₁ |

You configure these supported equations. The app does **not** solve arbitrary user-defined PDEs.

## Quick start

### Local

```bash
pip install -r requirements.txt            # Python 3.10+
# optional, builds the deal.II solvers (needs deal.II ≥ 9.5, e.g. `apt install libdeal.ii-dev cmake g++`)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
streamlit run app.py
```

If the solver executables are missing, the app still works: every family can run on the Python stub, and every stub run is labelled as such. The app looks for executables in `./build`, in `backend/solvers/cpp/build`, in `$PDELAB_SOLVER_DIR` and on `PATH`.

### Docker

```bash
docker compose up --build        # → http://localhost:8501
```

The image is built on Ubuntu 24.04 with the distribution's deal.II 9.5.1. Run workspaces are stored in the `pdelab-runs` volume. *The Dockerfile has not been built yet. Its commands were run natively on Ubuntu 24.04, but not inside a container.*

### Tests and verification

```bash
pytest                                   # 81 tests: units, expressions, validation, pipeline, solvers, every page
python -m backend.verification dealii    # convergence and benchmark tables (docs/verification.md)
```

## Architecture

```text
Browser ─▶ Streamlit pages (views/) ─▶ validation + units + safe expressions (backend/validation)
        ─▶ .prm generator (backend/parameter_generator) ─▶ run coordinator: runs/<id>/ (backend/orchestration)
        ─▶ detached runner (backend/process_manager) ─▶ solver executable (deal.II C++ or Python stub)
        ─▶ output/*.vtu + diagnostics.json ─▶ PyVista loader ─▶ Plotly views + downloads (visualization/)
```

* **The `.prm` file is the contract.** The Python side never needs to know how a solver works inside. See [docs/prm-contract.md](docs/prm-contract.md).
* **Units.** All values are converted to SI before the `.prm` file is written. °C ↔ K uses the 273.15 offset, and temperature differences are not offset.
* **Expressions** go through a restricted recursive-descent parser with allowlisted variables and functions. Nothing typed by a user is ever passed to `eval`. The same parse tree produces the KaTeX preview, the muParser string for deal.II and the numpy function used for validation.
* **Runs** are isolated in `runs/<id>/`, with `run.json`, `config.json`, `parameters.prm`, logs, `diagnostics.json` and `output/`. Each solver runs in a detached process, so the UI never blocks. Each session allows one active run.
* **Capabilities.** The forms only offer what the selected backend implements. That list comes from `backend/solvers/cpp/capabilities.json` and the stub registry.

```text
app.py                     entry point (navigation, theme, sidebar)
views/                     pages: home, simulation, laplace, heat, navier_stokes, results, history, documentation, about
components/                forms, unit selector, expression editor, previews, run panel, result viewer, theme
backend/validation/        units, expressions, typed configs, validation
backend/parameter_generator/  .prm writer/reader
backend/orchestration/     run workspaces, status, downloads
backend/process_manager/   detached solver runner
backend/solvers/cpp/       deal.II solvers + capabilities.json
backend/solvers/stub/      Python development solvers (same contract)
backend/verification.py    manufactured-solution / benchmark checks
visualization/             PyVista loading, Plotly field views, charts
configurations/default/    reproducible presets
tests/                     pytest suite
```

## For the solver team

To add the Navier–Stokes solver, create `backend/solvers/cpp/navier_stokes/navier_stokes_solver.cc`. Read the `Navier-Stokes` section described in the contract, and write `output/solution.vtu` with `velocity` and `pressure` plus `diagnostics.json`. CMake picks the file up automatically, and the app switches the default backend to it once the executable exists. `laplace/` and `heat/` are working examples that use the shared helpers in `common/prm_contract.h`.

## Limitations

This is an educational prototype. Results depend on the model, the boundary conditions, the mesh, the discretisation and the solver settings. Validate them against known solutions or benchmarks before relying on them. The scope is 2D rectangles (plus a cylinder channel once the deal.II fluid solver exists). The app runs on a single node, has no user accounts and is not meant for production engineering use.

## License

No license has been chosen yet. Add a `LICENSE` file to set the terms for reuse and redistribution.
