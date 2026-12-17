"""Numerical verification of solver backends through the real .prm contract.

    python -m backend.verification [stub|dealii]

Each check builds a configuration from the presets, runs the solver executable
in a temporary run directory exactly as the app does, and compares the output
with an exact solution or benchmark:

* Laplace/Poisson: manufactured solution u = sin(πx) sin(πy); L² and H¹ errors on
  a sequence of meshes and the observed convergence rates (Q1: expect 2 and 1).
* Heat: decay of the fundamental mode, T − 300 = 100 e^{−2απ²t/L²} sin sin;
  error at t_end for decreasing Δt (Crank–Nicolson: expect order 2 in time).
* Navier–Stokes: lid-driven cavity centreline velocities vs Ghia et al. (1982).
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from backend.parameter_generator.prm import generate
from backend.solvers.registry import ROOT, get_backend
from backend.validation.validate import VALIDATORS

PRESETS = ROOT / "configurations" / "default"


def _preset(family: str, name: str) -> dict:
    return copy.deepcopy(json.loads((PRESETS / f"{family}.json").read_text(encoding="utf-8"))[name])


def run_solver(family: str, raw: dict, kind: str = "stub") -> Path:
    backend = get_backend(family, kind)
    cfg, issues = VALIDATORS[family](raw, backend)
    if cfg is None:
        raise RuntimeError("invalid configuration: " + "; ".join(i.message for i in issues.errors))
    d = Path(tempfile.mkdtemp(prefix=f"pdelab-verify-{family}-"))
    (d / "output").mkdir()
    (d / "parameters.prm").write_text(generate(cfg, d.name), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run(backend.command + ["parameters.prm"], cwd=d, env=env, capture_output=True, text=True,
                       timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"solver failed ({r.returncode}): {r.stdout[-800:]} {r.stderr[-800:]}")
    return d


def _q1_errors(vtu: Path, exact, grad_exact, field="u"):
    """L2 and H1-seminorm errors of a Q1 field on a structured quad mesh, 3x3 Gauss per cell."""
    import pyvista as pv
    m = pv.read(str(vtu))
    pts = np.asarray(m.points)[:, :2]
    uh = np.asarray(m.point_data[field])
    cells = m.cells.reshape(-1, 5)[:, 1:]
    g = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)])
    w = np.array([5 / 9, 8 / 9, 5 / 9])
    signs = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
    l2 = h1 = 0.0
    P = pts[cells]                               # (c, 4, 2)
    hx = (P[:, 1, 0] - P[:, 0, 0])
    hy = (P[:, 3, 1] - P[:, 0, 1])
    U = uh[cells]
    for a, wa in zip(g, w):
        for b, wb in zip(g, w):
            N = 0.25 * (1 + signs[:, 0] * a) * (1 + signs[:, 1] * b)
            dNa = 0.25 * signs[:, 0] * (1 + signs[:, 1] * b)
            dNb = 0.25 * signs[:, 1] * (1 + signs[:, 0] * a)
            x = P[:, 0, 0] + (a + 1) / 2 * hx
            y = P[:, 0, 1] + (b + 1) / 2 * hy
            det = hx * hy / 4
            e = U @ N - exact(x, y)
            gx = (U @ dNa) * 2 / hx - grad_exact(x, y)[0]
            gy = (U @ dNb) * 2 / hy - grad_exact(x, y)[1]
            l2 += np.sum(wa * wb * det * e ** 2)
            h1 += np.sum(wa * wb * det * (gx ** 2 + gy ** 2))
    return math.sqrt(l2), math.sqrt(h1), len(cells)


def laplace_convergence(kind="stub", refinements=(1, 2, 3, 4)) -> list[dict]:
    raw = _preset("laplace", "Poisson — manufactured solution")
    raw["mesh"]["nx"] = raw["mesh"]["ny"] = 4
    raw["solver"].update({"solver": "CG", "preconditioner": "Jacobi" if kind == "stub" else "SSOR",
                          "rtol": 1e-12, "max_iter": 20000})
    exact = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)  # noqa: E731
    grad = lambda x, y: (np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),  # noqa: E731
                         np.pi * np.sin(np.pi * x) * np.cos(np.pi * y))
    rows = []
    for r in refinements:
        raw["mesh"]["refine"] = r
        d = run_solver("laplace", raw, kind)
        l2, h1, n = _q1_errors(d / "output" / "solution.vtu", exact, grad)
        rows.append({"cells": n, "h": 1 / (4 * 2 ** r), "L2": l2, "H1": h1})
    for a, b in zip(rows, rows[1:]):
        b["rate_L2"] = math.log(a["L2"] / b["L2"]) / math.log(a["h"] / b["h"])
        b["rate_H1"] = math.log(a["H1"] / b["H1"]) / math.log(a["h"] / b["h"])
    return rows


def heat_decay(kind="stub", dts=(1.0, 0.5, 0.25), method="Crank–Nicolson") -> list[dict]:
    """Temporal convergence on a fixed mesh (vs a Δt/16 reference) and error vs the analytical mode decay."""
    import pyvista as pv
    raw = _preset("heat", "Aluminium plate — cooling hot spot")
    raw["time"].update({"t_end": 10, "snapshot_every": 100_000, "method": method,
                        "theta": 0.5 if method == "Crank–Nicolson" else 1.0})
    raw["mesh"].update({"nx": 8, "ny": 8, "refine": 3})
    alpha = 205 / (2700 * 900)
    L = 0.1

    def final(dt):
        raw["time"]["dt"] = dt
        d = run_solver("heat", raw, kind)
        diag = json.loads((d / "diagnostics.json").read_text())
        m = pv.read(str(d / diag["snapshots"][-1]["file"]))
        return np.asarray(m.points)[:, :2], np.asarray(m.point_data["T"])

    pts, ref = final(min(dts) / 16)
    exact = 300 + 100 * math.exp(-2 * alpha * (math.pi / L) ** 2 * 10) * \
        np.sin(np.pi * pts[:, 0] / L) * np.sin(np.pi * pts[:, 1] / L)
    rows = []
    for dt in dts:
        _, T = final(dt)
        rows.append({"dt": dt, "time_error_K": float(np.max(np.abs(T - ref))),
                     "error_vs_exact_K": float(np.max(np.abs(T - exact)))})
    rows.append({"dt": min(dts) / 16, "time_error_K": 0.0, "error_vs_exact_K": float(np.max(np.abs(ref - exact))),
                 "reference": True})
    return rows


def cavity_vs_ghia(kind="stub", re=100, refine=2) -> dict:
    import pyvista as pv
    from visualization.plotting import GHIA_U, GHIA_Y
    raw = _preset("navier_stokes", "Lid-driven cavity — Re 100")
    raw["mu"]["value"] = 1.0 / re
    raw["mesh"]["refine"] = refine
    d = run_solver("navier_stokes", raw, kind)
    m = pv.read(str(d / "output" / "solution.vtu"))
    y = np.array(GHIA_Y)
    probe = pv.PolyData(np.column_stack([np.full_like(y, 0.5), y, 0 * y])).sample(m)
    u = np.asarray(probe["velocity"])[:, 0]
    err = np.abs(u - np.array(GHIA_U[re]))
    return {"re": re, "cells_per_side": 16 * 2 ** refine, "max_abs_error": float(err.max()),
            "mean_abs_error": float(err.mean())}


def main(argv):
    kind = argv[1] if len(argv) > 1 else "stub"
    print(f"Verification — backend: {kind}\n")
    for fam in ("laplace", "heat"):
        if not get_backend(fam, kind).available:
            print(f"{fam}: {kind} solver not available — skipped")
            return
    print("Laplace/Poisson manufactured solution (Q1)")
    print(f"{'cells':>8} {'h':>10} {'L2 error':>12} {'rate':>6} {'H1 error':>12} {'rate':>6}")
    for r in laplace_convergence(kind):
        print(f"{r['cells']:>8} {r['h']:>10.5f} {r['L2']:>12.4e} {r.get('rate_L2', float('nan')):>6.2f} "
              f"{r['H1']:>12.4e} {r.get('rate_H1', float('nan')):>6.2f}")
    print("\nHeat: fundamental-mode decay, Crank–Nicolson, t_end = 10 s, 64x64 Q1 mesh")
    rows = heat_decay(kind)
    prev = None
    for r in rows:
        if r.get("reference"):
            print(f"  reference dt = {r['dt']:g}: error vs analytical {r['error_vs_exact_K']:.3e} K (spatial error floor)")
            continue
        rate = "" if prev is None else f"  rate {math.log(prev['time_error_K'] / r['time_error_K']) / math.log(prev['dt'] / r['dt']):.2f}"
        print(f"  dt = {r['dt']:<5g} time error = {r['time_error_K']:.3e} K{rate}   vs analytical = {r['error_vs_exact_K']:.3e} K")
        prev = r
    print("\nNavier–Stokes lid-driven cavity vs Ghia et al. (1982), u on x = 0.5")
    if not get_backend("navier_stokes", kind).available:
        print(f"  skipped: {kind} Navier–Stokes solver not available")
        return
    for re, ref in ((100, 2), (400, 3)):
        r = cavity_vs_ghia(kind, re, ref)
        print(f"  Re = {re:<5} {r['cells_per_side']}² cells  max |Δu/U| = {r['max_abs_error']:.4f}  "
              f"mean = {r['mean_abs_error']:.4f}")


if __name__ == "__main__":
    main(sys.argv)
