# Solver contract (version 1.0)

The web app and the numerical solvers only meet at the file system. Any executable that follows this contract can be plugged in, whether it's a deal.II program, the Python stub or something else.

## Invocation

```
<executable> parameters.prm
```

* The working directory is the run workspace `runs/<run_id>/`. All relative paths below are relative to it.
* The solver's **stdout** goes to `solver.log` and **stderr** to `solver.err.log`.
* **Exit code 0** means success. Any other code marks the run failed. If `diagnostics.json` contains an `"error"` string, the UI shows that string to the user.
* **Progress (optional):** print lines of the form `PROGRESS 0.4200` (a fraction from 0 to 1). The UI shows a progress bar only when these lines exist; it never invents percentages.
* The runner stops a solver after `PDELAB_RUN_TIMEOUT` seconds (default 1800).

## parameters.prm

The file uses the deal.II `ParameterHandler` format. **Every value is in SI units.** Function-valued entries use the subsection layout of `Functions::ParsedFunction<2>`, so the C++ side can call `ParsedFunction::declare_parameters` / `parse_parameters` directly:

```
subsection Source
  set Function constants  = pi=3.141592653589793
  set Function expression = 2*pi^2*sin(pi*x)*sin(pi*y)
  set Variable names      = x,y,t
end
```

Expressions use muParser syntax (`^` for powers, `ln` for the natural log). Coordinates `x, y` are in metres and `t` is in seconds. Unit conversions are already applied. For example, a wall at 200 °C arrives as `1.0*(200) + 273.15`.

Boundary ids follow `GridGenerator::subdivided_hyper_rectangle(..., colorize = true)`: **left = 0, right = 1, bottom = 2, top = 3**.

### Common sections (every problem)

| Section / entry | Meaning |
|---|---|
| `Contract version`, `Problem`, `Run name` | top-level metadata; `Problem` ∈ `laplace`, `heat`, `navier_stokes` |
| `Geometry`: `Origin x`, `Origin y`, `Width`, `Height` | rectangle [m] |
| `Mesh`: `Subdivisions x/y`, `Global refinement`, `Finite element degree`, `Adaptive refinement`, `Maximum refinement level` | initial grid, then `refine_global(Global refinement)` |
| `Linear solver`: `Solver` (CG \| GMRES \| Direct), `Preconditioner`, `Max iterations`, `Relative tolerance`, `Absolute tolerance` | stop when ‖r‖ ≤ max(atol, rtol·‖b‖) |
| `Output`: `Output directory` (= `output`), `Base name` (= `solution`), `Snapshot interval`, `Diagnostics file` (= `diagnostics.json`) | where results go |

### `Laplace` (−∇·(k∇u) = f)

`Problem type`, `Physical model`, `Coefficient` (function), `Source` (function), and `Boundary conditions` → `Left`/`Right`/`Bottom`/`Top`, each with `Boundary id`, `Type` (Dirichlet \| Neumann) and `Value` (function). Dirichlet sets u = g. Neumann sets k ∂u/∂n = q, where n is the outward normal.

### `Heat` (ρcₚ ∂T/∂t = ∇·(k∇T) + Q)

`Density`, `Specific heat`, `Thermal conductivity`, `Thermal diffusivity`, `Source` (function of x, y, t) and `Initial temperature` (function). Each boundary has a `Type`:

* `Dirichlet` with `Value`: T = g
* `Neumann` / `Insulated` with `Value`: k ∂T/∂n = q, the heat flux into the domain
* `Robin` with `Heat transfer coefficient` and `Ambient temperature`: −k ∂T/∂n = h(T − T∞)

`Time stepping` holds `Initial time`, `Final time`, `Time step`, `Number of steps` (a whole number, checked by the app), `Method` and `Theta`. The scheme is (M + θΔtA)Tⁿ⁺¹ = (M − (1−θ)ΔtA)Tⁿ + Δt[θFⁿ⁺¹ + (1−θ)Fⁿ].

### `Navier-Stokes` (steady, incompressible)

`Preset` (Lid-driven cavity \| Flow past a cylinder), `Density`, `Dynamic viscosity`, `Kinematic viscosity`, `Reynolds number`, `Reference velocity`, `Reference length`, and an optional `Cylinder` subsection (`Center x`, `Center y`, `Radius`). Each boundary has a `Type` (No-slip wall \| Moving wall \| Inlet \| Outlet (do-nothing)) plus `Velocity x` and `Velocity y`. `Pressure` holds `Reference` (Zero mean \| Outlet pressure) and `Value`. `Nonlinear solver` holds `Method` (Newton \| Picard), `Max iterations` and `Tolerance`.

## Outputs

| File | Required content |
|---|---|
| `output/solution.vtu` (Laplace, Navier–Stokes) | point data `u`; or `velocity` (3 components, z = 0) and `pressure` |
| `output/solution-NNNN.vtu` + `output/solution.pvd` (heat) | point data `T`; the PVD `timestep` attribute holds the time in seconds |
| `diagnostics.json` | see below |

```json
{
  "backend": "dealii",
  "solver": "laplace",
  "method": "FE_Q(1) continuous Galerkin, deal.II 9.5.1",
  "converged": true,
  "n_cells": 4096, "n_dofs": 4225,
  "linear_solver": {"type": "CG", "preconditioner": "SSOR", "iterations": 63, "relative_residual": 3e-11},
  "fields": [{"name": "u", "type": "scalar", "unit": "V"}],
  "statistics": {"min": 0.0, "max": 10.0, "mean": 5.0},
  "outputs": ["output/solution.vtu"],
  "runtime_s": 0.21
}
```

Heat also writes `time_steps`, `time_history` (one `{step, time, min, max, mean}` per step) and `snapshots` (`{time, file}`). Navier–Stokes also writes `reynolds` and `nonlinear` (`method`, `iterations`, `final_residual`, `history: [{iteration, residual}]`). On failure, write `"converged": false` and an `"error"` message, then exit with a non-zero code.

The app only shows fields that exist in the VTU files. It reads the units from `fields`.

## Capabilities

`backend/solvers/cpp/capabilities.json` lists what each deal.II executable supports: boundary types, element degrees, solvers, preconditioners, presets and limits. The forms only offer those options. **Update it whenever a solver gains or loses a feature.** The stub's capabilities are in `backend/solvers/registry.py`.

## Status

| Family | deal.II executable | Python stub |
|---|---|---|
| Laplace / Poisson | `laplace_solver`: built and verified (see verification.md) | Q1 FEM |
| Heat | `heat_solver`: built and verified | Q1 FEM + θ-method |
| Navier–Stokes | **not written yet** (planned: Taylor–Hood Q₂/Q₁, Newton/Picard, UMFPACK) | stream-function/vorticity finite differences, cavity only |
