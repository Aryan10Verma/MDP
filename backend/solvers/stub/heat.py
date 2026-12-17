"""STUB transient heat solver: rho c_p dT/dt = div(k grad T) + Q, Q1 FEM + theta method.

(M + θΔt A) T^{n+1} = (M - (1-θ)Δt A) T^n + Δt [θ F^{n+1} + (1-θ) F^n]
with A = K + R (stiffness + Robin boundary mass), M = ρ c_p mass matrix.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from backend.solvers.stub.common import (
    SIDES, Grid, LinearSolveError, LinearSolver, Q1, fn, fn_is_time_dependent, load_prm, log,
    progress, reduce_dirichlet, write_diagnostics, write_pvd, write_vtu,
)


def main(argv):
    t_start = time.perf_counter()
    prm = load_prm(argv)
    hp = prm["Heat"]
    ts = prm["Time stepping"]
    out = Path(prm["Output"]["Output directory"])
    diag_path = Path(prm["Output"]["Diagnostics file"])
    every = int(prm["Output"]["Snapshot interval"])
    log("PDE LAB STUB solver (Python Q1 FEM, θ-method) — not deal.II")
    grid = Grid.from_prm(prm)
    fe = Q1(grid)
    rho, cp, kc = float(hp["Density"]), float(hp["Specific heat"]), float(hp["Thermal conductivity"])
    t0, dt, n_steps = float(ts["Initial time"]), float(ts["Time step"]), int(ts["Number of steps"])
    theta = float(ts["Theta"])
    log(f"Mesh: {grid.nx} x {grid.ny} cells, {grid.n_nodes} dofs; {n_steps} steps of {dt:g} s, θ = {theta:g}")

    M = fe.mass(rho * cp)
    A = fe.stiffness(kc)
    q_src = fn(hp["Source"])
    src_t = fn_is_time_dependent(hp["Source"])
    bc = hp["Boundary conditions"]
    flux_terms, dirichlet = [], []
    for side in SIDES:
        s = bc[side]
        if s["Type"] in ("Neumann", "Insulated"):
            flux_terms.append((side, fn(s["Value"]), 1.0))
        elif s["Type"] == "Robin":
            h = float(s["Heat transfer coefficient"])
            A = A + fe.boundary_mass(side, h)
            flux_terms.append((side, fn(s["Ambient temperature"]), h))
    for side in SIDES:
        if bc[side]["Type"] == "Dirichlet":
            dirichlet.append((grid.side_nodes(side), fn(bc[side]["Value"])))

    def F(t):
        v = fe.load(q_src(fe.qx, fe.qy, t))
        for side, g, scale in flux_terms:
            v = v + scale * fe.boundary_load(side, g, t)
        return v

    def dirichlet_values(t):
        nodes, vals = [], []
        for n, g in dirichlet:
            nodes.append(n)
            vals.append(g(grid.x[n], grid.y[n], t))
        if not nodes:
            return np.array([], int), np.array([])
        na, va = np.concatenate(nodes)[::-1], np.concatenate(vals)[::-1]
        _, idx = np.unique(na, return_index=True)
        return na[idx], va[idx]

    T = fn(hp["Initial temperature"])(grid.x, grid.y, t0)
    lhs = (M + theta * dt * A).tocsr()
    rhs_mat = (M - (1 - theta) * dt * A).tocsr()
    fixed, _ = dirichlet_values(t0)
    mask = np.ones(grid.n_nodes, bool)
    mask[fixed] = False
    free = np.nonzero(mask)[0]
    ls = prm["Linear solver"]
    try:
        solver = LinearSolver(lhs[free][:, free], ls, symmetric=True)
    except LinearSolveError as e:
        log(f"ERROR: {e}")
        return 4

    area = grid.lx * grid.ly
    history = []
    snapshots = []

    def record(step, t):
        history.append({"step": step, "time": t, "min": float(T.min()), "max": float(T.max()),
                        "mean": fe.integrate(T) / area})

    def snapshot(step, t):
        name = f"solution-{len(snapshots):04d}.vtu"
        write_vtu(out / name, grid, {"T": T}, time=t)
        snapshots.append((t, name))

    record(0, t0)
    snapshot(0, t0)
    F_old = F(t0)
    const_F = not src_t and all(not fn_is_time_dependent(bc[s]["Value"]) for s in SIDES
                                if bc[s]["Type"] in ("Neumann", "Insulated")) \
        and all(not fn_is_time_dependent(bc[s]["Ambient temperature"]) for s in SIDES
                if bc[s]["Type"] == "Robin")
    max_res = 0.0
    try:
        for n in range(1, n_steps + 1):
            t = t0 + n * dt
            F_new = F_old if const_F else F(t)
            b = rhs_mat @ T + dt * (theta * F_new + (1 - theta) * F_old)
            fixed, vals = dirichlet_values(t)
            Aff, bf, free_n = reduce_dirichlet(lhs, b, fixed, vals)
            Tn = np.empty_like(T)
            Tn[fixed] = vals
            Tn[free_n] = solver.solve(bf, x0=T[free_n])
            max_res = max(max_res, solver.last_residual)
            T = Tn
            F_old = F_new
            if not np.all(np.isfinite(T)):
                raise LinearSolveError(f"Temperature became non-finite at step {n} (t = {t:g} s).")
            record(n, t)
            if n % every == 0 or n == n_steps:
                snapshot(n, t)
            if n % max(1, n_steps // 100) == 0:
                progress(n / n_steps)
                log(f"step {n}/{n_steps}  t = {t:.6g} s  T in [{T.min():.4g}, {T.max():.4g}] K")
    except LinearSolveError as e:
        log(f"ERROR: {e}")
        write_diagnostics(diag_path, {"solver": "heat", "converged": False, "error": str(e),
                                      "time_history": history, "runtime_s": time.perf_counter() - t_start})
        return 4

    write_pvd(out / "solution.pvd", snapshots)
    write_diagnostics(diag_path, {
        "solver": "heat",
        "method": f"Q1 FEM + θ-method, θ = {theta:g} (Python stub)",
        "converged": True,
        "n_cells": int(grid.n_cells),
        "n_dofs": int(grid.n_nodes),
        "time_steps": n_steps,
        "linear_solver": {"type": ls["Solver"], "preconditioner": ls["Preconditioner"],
                          "iterations_total": int(solver.total_iterations),
                          "iterations_per_step": solver.total_iterations / max(n_steps, 1),
                          "max_relative_residual": max_res},
        "fields": [{"name": "T", "type": "scalar", "unit": "K"}],
        "time_history": history,
        "snapshots": [{"time": t, "file": f"output/{f}"} for t, f in snapshots],
        "outputs": ["output/solution.pvd"] + [f"output/{f}" for _, f in snapshots],
        "runtime_s": time.perf_counter() - t_start,
    })
    progress(1.0)
    log("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
