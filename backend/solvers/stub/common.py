"""Shared machinery for the Python STUB solvers.

These solvers exist so the interface, the .prm contract and the visualization
can be developed and tested before the deal.II executables are ready. They
read the same .prm file and write the same output layout as the C++ solvers
are required to (docs/prm-contract.md). Every file they write is marked with
backend = "stub".

Q1 finite elements on a structured quadrilateral mesh, 2x2 Gauss quadrature.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from backend.parameter_generator.prm import parse_prm
from backend.validation import expressions as ex

SIDES = ("Left", "Right", "Bottom", "Top")


def log(msg: str):
    print(msg, flush=True)


def progress(frac: float):
    print(f"PROGRESS {min(max(frac, 0.0), 1.0):.4f}", flush=True)


def load_prm(argv: list[str]) -> dict:
    if len(argv) < 2:
        print("usage: <solver> parameters.prm", file=sys.stderr)
        sys.exit(2)
    return parse_prm(Path(argv[1]).read_text(encoding="utf-8"))


def fn(section: dict):
    """Compile a ParsedFunction subsection to a numpy callable f(x, y, t)."""
    expr = ex.parse(section["Function expression"], ("x", "y", "t"))
    return lambda x, y, t=0.0: expr(x=np.asarray(x, float), y=np.asarray(y, float),
                                    t=np.full(np.shape(x), float(t)))


def fn_is_time_dependent(section: dict) -> bool:
    return "t" in ex.parse(section["Function expression"], ("x", "y", "t")).used_variables


# ------------------------------------------------------------------ mesh
@dataclass
class Grid:
    x0: float
    y0: float
    lx: float
    ly: float
    nx: int  # cells
    ny: int

    def __post_init__(self):
        self.hx = self.lx / self.nx
        self.hy = self.ly / self.ny
        xs = self.x0 + self.hx * np.arange(self.nx + 1)
        ys = self.y0 + self.hy * np.arange(self.ny + 1)
        X, Y = np.meshgrid(xs, ys)          # shape (ny+1, nx+1)
        self.X, self.Y = X, Y
        self.x = X.ravel()
        self.y = Y.ravel()
        self.n_nodes = self.x.size
        i, j = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        n0 = (j * (self.nx + 1) + i).ravel()
        # counter-clockwise (VTK_QUAD ordering)
        self.cells = np.stack([n0, n0 + 1, n0 + self.nx + 2, n0 + self.nx + 1], axis=1)
        self.n_cells = len(self.cells)

    def side_nodes(self, side: str) -> np.ndarray:
        idx = np.arange(self.n_nodes).reshape(self.ny + 1, self.nx + 1)
        return {"Left": idx[:, 0], "Right": idx[:, -1], "Bottom": idx[0, :], "Top": idx[-1, :]}[side]

    def side_edges(self, side: str) -> tuple[np.ndarray, float]:
        nodes = self.side_nodes(side)
        h = self.hy if side in ("Left", "Right") else self.hx
        return np.stack([nodes[:-1], nodes[1:]], axis=1), h

    @classmethod
    def from_prm(cls, prm: dict) -> "Grid":
        g, m = prm["Geometry"], prm["Mesh"]
        r = int(m["Global refinement"])
        return cls(float(g["Origin x"]), float(g["Origin y"]), float(g["Width"]), float(g["Height"]),
                   int(m["Subdivisions x"]) * 2 ** r, int(m["Subdivisions y"]) * 2 ** r)


# reference Q1 element on [-1,1]^2, nodes ordered CCW from (-1,-1)
_GP = np.array([-1.0, 1.0]) / np.sqrt(3.0)
_QP = np.array([(a, b) for b in _GP for a in _GP])          # 4 points, weights 1
_SIGNS = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)


def _shape(xi, eta):
    return 0.25 * (1 + _SIGNS[:, 0] * xi) * (1 + _SIGNS[:, 1] * eta)


def _dshape(xi, eta):
    dxi = 0.25 * _SIGNS[:, 0] * (1 + _SIGNS[:, 1] * eta)
    deta = 0.25 * _SIGNS[:, 1] * (1 + _SIGNS[:, 0] * xi)
    return dxi, deta


class Q1:
    """Vectorised Q1 assembly on a Grid (all cells are identical rectangles)."""

    def __init__(self, grid: Grid):
        self.g = grid
        hx, hy = grid.hx, grid.hy
        self.detJ = hx * hy / 4.0
        self.N = np.array([_shape(*q) for q in _QP])                      # (4q, 4i)
        d = [_dshape(*q) for q in _QP]
        self.dNdx = np.array([dx * 2 / hx for dx, _ in d])                 # (4q, 4i)
        self.dNdy = np.array([dy * 2 / hy for _, dy in d])
        corner = np.stack([grid.x[grid.cells[:, 0]], grid.y[grid.cells[:, 0]]], axis=1)
        self.qx = corner[:, :1] + (_QP[:, 0][None, :] + 1) * hx / 2        # (cells, 4q)
        self.qy = corner[:, 1:] + (_QP[:, 1][None, :] + 1) * hy / 2
        rows = np.repeat(grid.cells, 4, axis=1)
        cols = np.tile(grid.cells, (1, 4))
        self.rows, self.cols = rows.ravel(), cols.ravel()

    def _assemble(self, local: np.ndarray) -> sp.csr_matrix:
        n = self.g.n_nodes
        return sp.coo_matrix((local.ravel(), (self.rows, self.cols)), shape=(n, n)).tocsr()

    def stiffness(self, k_q: np.ndarray | float = 1.0) -> sp.csr_matrix:
        k_q = np.broadcast_to(np.asarray(k_q, float), self.qx.shape)
        G = (np.einsum("qi,qj->qij", self.dNdx, self.dNdx) +
             np.einsum("qi,qj->qij", self.dNdy, self.dNdy)) * self.detJ
        return self._assemble(np.einsum("cq,qij->cij", k_q, G))

    def mass(self, c: float = 1.0) -> sp.csr_matrix:
        Mq = np.einsum("qi,qj->ij", self.N, self.N) * self.detJ * c
        return self._assemble(np.broadcast_to(Mq, (self.g.n_cells, 4, 4)).copy())

    def load(self, f_q: np.ndarray) -> np.ndarray:
        f_q = np.broadcast_to(np.asarray(f_q, float), self.qx.shape)
        local = np.einsum("cq,qi->ci", f_q, self.N) * self.detJ
        return np.bincount(self.g.cells.ravel(), local.ravel(), minlength=self.g.n_nodes)

    def gradient_load(self, gx_q: np.ndarray, gy_q: np.ndarray) -> np.ndarray:
        """Assemble int G . grad(phi_i) for a vector field given at quadrature points."""
        local = (np.einsum("cq,qi->ci", gx_q, self.dNdx) + np.einsum("cq,qi->ci", gy_q, self.dNdy)) * self.detJ
        return np.bincount(self.g.cells.ravel(), local.ravel(), minlength=self.g.n_nodes)

    def interpolate_to_q(self, nodal: np.ndarray) -> np.ndarray:
        return nodal[self.g.cells] @ self.N.T                           # (cells, 4q)

    # -------- boundary integrals with 2-point Gauss on edges
    def boundary_load(self, side: str, func, t: float = 0.0) -> np.ndarray:
        edges, h = self.g.side_edges(side)
        xa, ya = self.g.x[edges[:, 0]], self.g.y[edges[:, 0]]
        xb, yb = self.g.x[edges[:, 1]], self.g.y[edges[:, 1]]
        out = np.zeros(self.g.n_nodes)
        for s in _GP:
            wa, wb = (1 - s) / 2, (1 + s) / 2
            val = func(wa * xa + wb * xb, wa * ya + wb * yb, t) * h / 2
            np.add.at(out, edges[:, 0], val * wa)
            np.add.at(out, edges[:, 1], val * wb)
        return out

    def boundary_mass(self, side: str, c: float) -> sp.csr_matrix:
        edges, h = self.g.side_edges(side)
        local = c * h / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
        rows = np.repeat(edges, 2, axis=1).ravel()
        cols = np.tile(edges, (1, 2)).ravel()
        data = np.tile(local.ravel(), len(edges))
        n = self.g.n_nodes
        return sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()

    def integrate(self, nodal: np.ndarray) -> float:
        return float(self.interpolate_to_q(nodal).sum() * self.detJ)


# ------------------------------------------------------------------ linear solve
class LinearSolveError(RuntimeError):
    pass


class LinearSolver:
    def __init__(self, A: sp.csr_matrix, settings: dict, symmetric: bool = True):
        self.A = A.tocsc() if settings["Solver"] == "Direct" else A.tocsr()
        self.s = settings
        self.kind = settings["Solver"]
        self.lu = None
        self.M = None
        if self.kind == "Direct":
            self.lu = spla.splu(self.A)
        else:
            prec = settings["Preconditioner"]
            if prec == "Jacobi":
                d = self.A.diagonal()
                self.M = spla.LinearOperator(self.A.shape, matvec=lambda v: v / d)
            elif prec == "ILU":
                ilu = spla.spilu(self.A.tocsc(), drop_tol=1e-5, fill_factor=10)
                self.M = spla.LinearOperator(self.A.shape, matvec=ilu.solve)
            if self.kind == "CG" and not symmetric:
                raise LinearSolveError("CG requires a symmetric matrix; choose GMRES or Direct.")
        self.total_iterations = 0
        self.last_iterations = 0
        self.last_residual = 0.0

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
        bnorm = np.linalg.norm(b)
        if bnorm == 0:
            self.last_iterations, self.last_residual = 0, 0.0
            return np.zeros_like(b)
        if self.lu is not None:
            x = self.lu.solve(b)
            it = 1
        else:
            count = [0]

            def cb(_):
                count[0] += 1
            kw = dict(rtol=float(self.s["Relative tolerance"]), atol=float(self.s["Absolute tolerance"]),
                      maxiter=int(self.s["Max iterations"]), M=self.M, x0=x0)
            if self.kind == "CG":
                x, info = spla.cg(self.A, b, callback=cb, **kw)
            else:
                x, info = spla.gmres(self.A, b, callback=cb, callback_type="pr_norm", restart=50, **kw)
            it = count[0]
            if info > 0:
                res = np.linalg.norm(b - self.A @ x) / bnorm
                raise LinearSolveError(
                    f"{self.kind} did not converge in {self.s['Max iterations']} iterations "
                    f"(relative residual {res:.3e}). Increase the iteration limit, loosen the "
                    f"tolerance, or use a stronger preconditioner.")
            if info < 0:
                raise LinearSolveError(f"{self.kind} failed (breakdown, info={info}).")
        self.last_iterations = it
        self.total_iterations += it
        self.last_residual = float(np.linalg.norm(b - self.A @ x) / bnorm)
        return x


def reduce_dirichlet(A: sp.csr_matrix, b: np.ndarray, fixed: np.ndarray, values: np.ndarray):
    """Eliminate Dirichlet dofs. Returns (A_ff, b_f, free_index)."""
    n = A.shape[0]
    mask = np.ones(n, bool)
    mask[fixed] = False
    free = np.nonzero(mask)[0]
    ud = np.zeros(n)
    ud[fixed] = values
    rhs = b - A @ ud
    return A[free][:, free], rhs[free], free


# ------------------------------------------------------------------ output
def write_vtu(path: Path, grid: Grid, point_data: dict[str, np.ndarray], time: float | None = None):
    import pyvista as pv
    pts = np.column_stack([grid.x, grid.y, np.zeros(grid.n_nodes)])
    cells = np.hstack([np.full((grid.n_cells, 1), 4), grid.cells]).ravel()
    ug = pv.UnstructuredGrid(cells, np.full(grid.n_cells, pv.CellType.QUAD, dtype=np.uint8), pts)
    for k, v in point_data.items():
        ug.point_data[k] = np.asarray(v, dtype=np.float64)
    ug.field_data["PDELAB_backend"] = np.array(["stub"])
    if time is not None:
        ug.field_data["TIME"] = np.array([time])
    path.parent.mkdir(parents=True, exist_ok=True)
    ug.save(str(path), binary=True)


def write_pvd(path: Path, entries: list[tuple[float, str]]):
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">', '  <Collection>']
    for t, f in entries:
        lines.append(f'    <DataSet timestep="{t!r}" group="" part="0" file="{f}"/>')
    lines += ['  </Collection>', '</VTKFile>']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_diagnostics(path: Path, data: dict):
    data = {"backend": "stub", **data}
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t
