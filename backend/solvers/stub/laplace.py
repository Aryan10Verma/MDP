"""STUB Laplace/Poisson solver: -div(k grad u) = f, Q1 FEM. Usage: python -m backend.solvers.stub.laplace parameters.prm"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from backend.solvers.stub.common import (
    SIDES, Grid, LinearSolveError, LinearSolver, Q1, fn, log, progress, reduce_dirichlet,
    write_diagnostics, write_vtu,
)

FIELD_UNITS = {"Generic (dimensionless)": "1", "Electrostatic potential": "V", "Steady heat conduction": "K"}


def main(argv):
    from backend.solvers.stub.common import load_prm
    t_start = time.perf_counter()
    prm = load_prm(argv)
    lp = prm["Laplace"]
    out = Path(prm["Output"]["Output directory"])
    diag_path = Path(prm["Output"]["Diagnostics file"])
    log("PDE LAB STUB solver (Python Q1 FEM) — not deal.II")
    if int(prm["Mesh"]["Finite element degree"]) != 1:
        log("ERROR: the stub supports only Q1 elements")
        return 3
    grid = Grid.from_prm(prm)
    fe = Q1(grid)
    log(f"Mesh: {grid.nx} x {grid.ny} cells, {grid.n_nodes} dofs")

    k = fn(lp["Coefficient"])
    f = fn(lp["Source"])
    A = fe.stiffness(k(fe.qx, fe.qy))
    b = fe.load(f(fe.qx, fe.qy))
    progress(0.2)

    fixed, values = [], []
    bc = lp["Boundary conditions"]
    for side in SIDES:
        s = bc[side]
        g = fn(s["Value"])
        if s["Type"] == "Neumann":
            b += fe.boundary_load(side, g)
    for side in SIDES:          # Dirichlet last so it wins at shared corners
        s = bc[side]
        if s["Type"] == "Dirichlet":
            nodes = grid.side_nodes(side)
            fixed.append(nodes)
            values.append(fn(s["Value"])(grid.x[nodes], grid.y[nodes]))
    if not fixed:
        log("ERROR: at least one Dirichlet boundary is required")
        return 3
    fixed_all = np.concatenate(fixed)
    vals_all = np.concatenate(values)
    # keep last assignment per node
    _, idx = np.unique(fixed_all[::-1], return_index=True)
    fixed_u = fixed_all[::-1][idx]
    vals_u = vals_all[::-1][idx]

    Aff, bf, free = reduce_dirichlet(A, b, fixed_u, vals_u)
    ls = prm["Linear solver"]
    log(f"Linear solver: {ls['Solver']} / preconditioner {ls['Preconditioner']}")
    try:
        solver = LinearSolver(Aff, ls, symmetric=True)
        uf = solver.solve(bf)
    except LinearSolveError as e:
        log(f"ERROR: {e}")
        write_diagnostics(diag_path, {"solver": "laplace", "converged": False, "error": str(e),
                                      "n_dofs": int(grid.n_nodes), "n_cells": int(grid.n_cells),
                                      "runtime_s": time.perf_counter() - t_start})
        return 4
    progress(0.8)
    u = np.zeros(grid.n_nodes)
    u[fixed_u] = vals_u
    u[free] = uf
    log(f"Solved in {solver.last_iterations} iterations, relative residual {solver.last_residual:.3e}")

    write_vtu(out / "solution.vtu", grid, {"u": u})
    area = grid.lx * grid.ly
    unit = FIELD_UNITS.get(lp.get("Physical model", ""), "1")
    write_diagnostics(diag_path, {
        "solver": "laplace",
        "method": "Q1 FEM (Python stub)",
        "converged": True,
        "n_cells": int(grid.n_cells),
        "n_dofs": int(grid.n_nodes),
        "linear_solver": {"type": ls["Solver"], "preconditioner": ls["Preconditioner"],
                          "iterations": int(solver.last_iterations),
                          "relative_residual": solver.last_residual},
        "fields": [{"name": "u", "type": "scalar", "unit": unit}],
        "statistics": {"min": float(u.min()), "max": float(u.max()), "mean": fe.integrate(u) / area},
        "outputs": ["output/solution.vtu"],
        "runtime_s": time.perf_counter() - t_start,
    })
    progress(1.0)
    log("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
