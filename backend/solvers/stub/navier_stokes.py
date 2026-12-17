"""STUB steady incompressible Navier–Stokes solver for enclosed wall-driven flows.

NOT the planned Taylor–Hood Q2/Q1 FEM. Stream-function/vorticity formulation on
a uniform node grid:

    lap(psi) = -omega,        u.grad(omega) = nu lap(omega)
    u = d(psi)/dy,  v = -d(psi)/dx

Walls carry psi = 0 (no flow through any boundary); wall vorticity from Thom's
formula. Picard iteration with first-order upwind convection made second-order
by deferred correction. Pressure is recovered afterwards from
grad p = mu lap(u) - rho (u.grad)u by solving the weak Poisson problem
(grad p, grad q) = (G, grad q) with zero mean.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from backend.solvers.stub.common import (
    Grid, Q1, load_prm, log, progress, write_diagnostics, write_vtu,
)


def _lap_1d(n, h):
    """Second-difference matrix on n interior nodes (Dirichlet ends)."""
    return sp.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]) / h ** 2


def main(argv):
    t_start = time.perf_counter()
    prm = load_prm(argv)
    ns = prm["Navier-Stokes"]
    out = Path(prm["Output"]["Output directory"])
    diag_path = Path(prm["Output"]["Diagnostics file"])
    log("PDE LAB STUB solver (Python stream-function/vorticity FD) — not deal.II, not Taylor–Hood")
    if ns["Preset"] != "Lid-driven cavity":
        log("ERROR: the stub supports only enclosed wall-driven flows (lid-driven cavity)")
        return 3
    grid = Grid.from_prm(prm)
    nx, ny, hx, hy = grid.nx, grid.ny, grid.hx, grid.hy
    rho, mu = float(ns["Density"]), float(ns["Dynamic viscosity"])
    nu = mu / rho
    bc = ns["Boundary conditions"]
    wall = {}
    for side in ("Left", "Right", "Bottom", "Top"):
        t = bc[side]["Type"]
        if t not in ("No-slip wall", "Moving wall"):
            log(f"ERROR: boundary type '{t}' is not supported by the stub")
            return 3
        wall[side] = (float(bc[side]["Velocity x"]), float(bc[side]["Velocity y"]))
    nl = ns["Nonlinear solver"]
    max_it, tol = int(nl["Max iterations"]), float(nl["Tolerance"])
    log(f"Grid {nx} x {ny}, nu = {nu:.4g} m²/s, Re = {float(ns['Reynolds number']):.4g}")

    mi, mj = nx - 1, ny - 1                     # interior nodes in x, y
    N = mi * mj
    Ix, Iy = sp.identity(mi), sp.identity(mj)
    L = (sp.kron(Iy, _lap_1d(mi, hx)) + sp.kron(_lap_1d(mj, hy), Ix)).tocsc()

    psi = np.zeros((ny + 1, nx + 1))
    omega = np.zeros((ny + 1, nx + 1))

    def wall_vorticity(psi, omega):
        U_b, U_t = wall["Bottom"][0], wall["Top"][0]
        V_l, V_r = wall["Left"][1], wall["Right"][1]
        omega[0, :] = -2 * psi[1, :] / hy ** 2 + 2 * U_b / hy
        omega[-1, :] = -2 * psi[-2, :] / hy ** 2 - 2 * U_t / hy
        omega[:, 0] = -2 * psi[:, 1] / hx ** 2 - 2 * V_l / hx
        omega[:, -1] = -2 * psi[:, -2] / hx ** 2 + 2 * V_r / hx
        # corners: average of the two adjoining wall formulas is not needed by the
        # 5-point stencil; set to the mean of neighbours for clean output.
        for (j, i), (a, b) in {(0, 0): ((0, 1), (1, 0)), (0, -1): ((0, -2), (1, -1)),
                               (-1, 0): ((-1, 1), (-2, 0)), (-1, -1): ((-1, -2), (-2, -1))}.items():
            omega[j, i] = 0.5 * (omega[a] + omega[b])

    def velocities(psi):
        u = np.zeros_like(psi)
        v = np.zeros_like(psi)
        u[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2 * hy)
        v[:, 1:-1] = -(psi[:, 2:] - psi[:, :-2]) / (2 * hx)
        u[0, :], u[-1, :] = wall["Bottom"][0], wall["Top"][0]
        v[:, 0], v[:, -1] = wall["Left"][1], wall["Right"][1]
        return u, v

    idx = np.arange(N).reshape(mj, mi)

    def transport_matrix(u_in, v_in):
        """Upwind convection - nu * Laplacian on interior nodes, plus boundary coupling."""
        up, um = np.maximum(u_in, 0), np.minimum(u_in, 0)
        vp, vm = np.maximum(v_in, 0), np.minimum(v_in, 0)
        diag = (up - um) / hx + (vp - vm) / hy + 2 * nu / hx ** 2 + 2 * nu / hy ** 2
        west = -up / hx - nu / hx ** 2
        east = um / hx - nu / hx ** 2
        south = -vp / hy - nu / hy ** 2
        north = vm / hy - nu / hy ** 2
        rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
        for coef, dj, di in ((west, 0, -1), (east, 0, 1), (south, -1, 0), (north, 1, 0)):
            jj, ii = np.meshgrid(np.arange(mj), np.arange(mi), indexing="ij")
            tj, ti = jj + dj, ii + di
            inside = (tj >= 0) & (tj < mj) & (ti >= 0) & (ti < mi)
            rows.append(idx[inside])
            cols.append(idx[tj[inside], ti[inside]])
            vals.append(coef[inside])
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        return A, (west, east, south, north)

    def boundary_rhs(om, coefs):
        west, east, south, north = coefs
        b = np.zeros((mj, mi))
        b[:, 0] -= west[:, 0] * om[1:-1, 0]
        b[:, -1] -= east[:, -1] * om[1:-1, -1]
        b[0, :] -= south[0, :] * om[0, 1:-1]
        b[-1, :] -= north[-1, :] * om[-1, 1:-1]
        return b

    def correction(om, u_in, v_in):
        """(upwind - central) convection applied to the previous iterate (deferred correction)."""
        ox_c = (om[1:-1, 2:] - om[1:-1, :-2]) / (2 * hx)
        oy_c = (om[2:, 1:-1] - om[:-2, 1:-1]) / (2 * hy)
        ox_u = np.where(u_in > 0, (om[1:-1, 1:-1] - om[1:-1, :-2]) / hx, (om[1:-1, 2:] - om[1:-1, 1:-1]) / hx)
        oy_u = np.where(v_in > 0, (om[1:-1, 1:-1] - om[:-2, 1:-1]) / hy, (om[2:, 1:-1] - om[1:-1, 1:-1]) / hy)
        return u_in * (ox_u - ox_c) + v_in * (oy_u - oy_c)

    # Coupled Picard step: for frozen velocities solve
    #   C(u) omega - nu lap(omega) = DC correction,   lap(psi) + omega = 0
    # together, with Thom's wall vorticity written implicitly in terms of the
    # adjacent interior psi. This avoids the slow/unstable lagged-boundary iteration.
    jj, ii = np.meshgrid(np.arange(mj), np.arange(mi), indexing="ij")
    I_N = sp.identity(N, format="csc")
    U_b, U_t = wall["Bottom"][0], wall["Top"][0]
    V_l, V_r = wall["Left"][1], wall["Right"][1]
    relax = 0.8
    history = []
    converged = False
    it = 0
    for it in range(1, max_it + 1):
        wall_vorticity(psi, omega)
        u, v = velocities(psi)
        ui, vi = u[1:-1, 1:-1], v[1:-1, 1:-1]
        A, (west, east, south, north) = transport_matrix(ui, vi)
        # implicit Thom coupling: wall omega = -2 psi_adj / h^2 + const
        c = np.zeros((mj, mi))
        r = np.zeros((mj, mi))
        c[:, 0] += west[:, 0] * (-2 / hx ** 2)
        r[:, 0] -= west[:, 0] * (-2 * V_l / hx)
        c[:, -1] += east[:, -1] * (-2 / hx ** 2)
        r[:, -1] -= east[:, -1] * (2 * V_r / hx)
        c[0, :] += south[0, :] * (-2 / hy ** 2)
        r[0, :] -= south[0, :] * (2 * U_b / hy)
        c[-1, :] += north[-1, :] * (-2 / hy ** 2)
        r[-1, :] -= north[-1, :] * (-2 * U_t / hy)
        B = sp.diags(c.ravel(), format="csc")
        S = sp.bmat([[A, B], [I_N, L]], format="csc")
        rhs = np.concatenate([(r + correction(omega, ui, vi)).ravel(), np.zeros(N)])
        sol = spla.spsolve(S, rhs)
        om_old = omega[1:-1, 1:-1].copy()
        psi_old = psi[1:-1, 1:-1].copy()
        omega[1:-1, 1:-1] = relax * sol[:N].reshape(mj, mi) + (1 - relax) * om_old
        psi[1:-1, 1:-1] = relax * sol[N:].reshape(mj, mi) + (1 - relax) * psi_old
        d_om = np.linalg.norm(omega[1:-1, 1:-1] - om_old) / max(np.linalg.norm(omega[1:-1, 1:-1]), 1e-300)
        d_psi = np.linalg.norm(psi[1:-1, 1:-1] - psi_old) / max(np.linalg.norm(psi[1:-1, 1:-1]), 1e-300)
        res = max(d_om, d_psi)
        history.append({"iteration": it, "residual": float(res)})
        if not np.isfinite(res):
            break
        if it % 5 == 0 or res < tol or it == 1:
            log(f"Picard iteration {it}: relative update {res:.3e}")
            progress(min(0.95, np.log10(max(res, tol)) / np.log10(tol)) if res < 1 else 0.0)
        if res < tol:
            converged = True
            break

    wall_vorticity(psi, omega)
    u, v = velocities(psi)
    if not converged:
        msg = (f"Picard iteration did not converge in {it} iterations (last relative update "
               f"{history[-1]['residual']:.3e}). Try more iterations, a finer mesh, or a lower Re.")
        log(f"ERROR: {msg}")
        write_diagnostics(diag_path, {"solver": "navier_stokes", "converged": False, "error": msg,
                                      "nonlinear": {"method": "Picard", "iterations": it, "history": history},
                                      "runtime_s": time.perf_counter() - t_start})
        return 5

    # ---- pressure recovery: (grad p, grad q) = (G, grad q),  G = mu lap(u) - rho (u.grad)u
    oy, ox = np.gradient(omega, hy, hx, edge_order=2)
    uy, ux = np.gradient(u, hy, hx, edge_order=2)
    vy, vx = np.gradient(v, hy, hx, edge_order=2)
    Gx = mu * (-oy) - rho * (u * ux + v * uy)
    Gy = mu * ox - rho * (u * vx + v * vy)
    fe = Q1(grid)
    Kp = fe.stiffness(1.0)
    bp = fe.gradient_load(fe.interpolate_to_q(Gx.ravel()), fe.interpolate_to_q(Gy.ravel()))
    # zero-mean constraint through a Lagrange multiplier (pure Neumann problem)
    w = fe.load(np.ones_like(fe.qx))
    Kb = sp.bmat([[Kp, sp.csr_matrix(w[:, None])], [sp.csr_matrix(w[None, :]), None]]).tocsc()
    p = spla.spsolve(Kb, np.append(bp, 0.0))[:-1]
    area = grid.lx * grid.ly
    p -= fe.integrate(p) / area

    speed = np.hypot(u, v)
    j, i = np.unravel_index(np.argmin(psi), psi.shape)
    vel3 = np.column_stack([u.ravel(), v.ravel(), np.zeros(u.size)])
    write_vtu(out / "solution.vtu", grid, {
        "velocity": vel3, "pressure": p, "vorticity": omega.ravel(), "stream_function": psi.ravel(),
    })
    write_diagnostics(diag_path, {
        "solver": "navier_stokes",
        "method": "Stream-function/vorticity finite differences, Picard + deferred correction (Python stub)",
        "converged": True,
        "n_cells": int(grid.n_cells),
        "n_dofs": int(2 * grid.n_nodes),
        "reynolds": float(ns["Reynolds number"]),
        "nonlinear": {"method": "Picard", "iterations": it, "final_residual": history[-1]["residual"],
                      "history": history},
        "linear_solver": {"type": "Direct (SuperLU)", "iterations_per_solve": 1},
        "fields": [{"name": "velocity", "type": "vector", "unit": "m/s"},
                   {"name": "pressure", "type": "scalar", "unit": "Pa"},
                   {"name": "vorticity", "type": "scalar", "unit": "1/s"},
                   {"name": "stream_function", "type": "scalar", "unit": "m²/s"}],
        "statistics": {"max_speed": float(speed.max()), "mean_speed": fe.integrate(speed.ravel()) / area,
                       "pressure_min": float(p.min()), "pressure_max": float(p.max()),
                       "psi_min": float(psi.min()),
                       "primary_vortex_center": [float(grid.X[j, i]), float(grid.Y[j, i])]},
        "outputs": ["output/solution.vtu"],
        "runtime_s": time.perf_counter() - t_start,
    })
    progress(1.0)
    log("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
