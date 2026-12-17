"""Solver registry: which executables exist and what each one supports.

The UI only offers options listed in the selected backend's capabilities, so a
form can never ask a solver for something it does not implement.

* "dealii" entries describe the C++ executables built from backend/solvers/cpp.
  Their capabilities live in backend/solvers/cpp/capabilities.json so the
  solver team can update them alongside the C++ code. A deal.II backend is
  only *available* when its executable is found.
* "stub" entries are the Python development solvers in backend/solvers/stub.
  Their output is real computation, but not deal.II, and every run, file and
  screen produced with them is labelled STUB.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP_DIR = Path(__file__).resolve().parent / "cpp"

FAMILIES = {
    "laplace": "Laplace / Poisson",
    "heat": "Transient heat",
    "navier_stokes": "Incompressible Navier–Stokes",
}

STUB_CAPABILITIES = {
    "laplace": {
        "method": "Q1 continuous Galerkin FEM on a structured quadrilateral mesh (Python/SciPy)",
        "boundary_types": ["Dirichlet", "Neumann"],
        "variable_coefficient": True,
        "fe_degrees": [1],
        "linear_solvers": ["CG", "GMRES", "Direct"],
        "preconditioners": ["None", "Jacobi", "ILU"],
        "incompatible": [["CG", "ILU", "SciPy's ILU is not symmetric, so CG may fail with it. Use Jacobi with CG, or GMRES with ILU."]],
        "adaptive_refinement": False,
        "max_dofs": 300_000,
    },
    "heat": {
        "method": "Q1 continuous Galerkin FEM + θ-method time stepping (Python/SciPy)",
        "boundary_types": ["Dirichlet", "Neumann", "Insulated", "Robin"],
        "variable_coefficient": False,
        "fe_degrees": [1],
        "time_methods": ["Backward Euler", "Crank–Nicolson", "θ-method"],
        "linear_solvers": ["CG", "GMRES", "Direct"],
        "preconditioners": ["None", "Jacobi", "ILU"],
        "incompatible": [["CG", "ILU", "SciPy's ILU is not symmetric, so CG may fail with it. Use Jacobi with CG, or GMRES with ILU."]],
        "adaptive_refinement": False,
        "max_dofs": 150_000,
        "max_steps": 5_000,
    },
    "navier_stokes": {
        "method": ("Finite-difference stream-function/vorticity solver with deferred-correction "
                   "upwinding (Python/SciPy). NOT Taylor–Hood FEM."),
        "presets": ["Lid-driven cavity"],
        "boundary_types": ["No-slip wall", "Moving wall"],
        "wall_velocity": "tangential",
        "nonlinear_methods": ["Picard"],
        "linear_solvers": ["Direct"],
        "preconditioners": ["None"],
        "steady_only": True,
        "max_cells_per_side": 256,
        "max_reynolds": 2000,
    },
}


@dataclass
class SolverBackend:
    family: str
    kind: str                     # "dealii" | "stub"
    label: str
    command: list[str] | None     # None when unavailable
    capabilities: dict = field(default_factory=dict)
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.command is not None

    @property
    def is_stub(self) -> bool:
        return self.kind == "stub"


def _dealii_caps() -> dict:
    path = CPP_DIR / "capabilities.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _find_executable(name: str) -> str | None:
    dirs = [os.environ.get("PDELAB_SOLVER_DIR", ""), str(ROOT / "build"), str(CPP_DIR / "build")]
    for d in dirs:
        if d:
            p = Path(d) / name
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return shutil.which(name)


def backends(family: str) -> list[SolverBackend]:
    caps = _dealii_caps().get(family, {})
    exe_name = caps.get("executable", f"{family}_solver")
    exe = _find_executable(exe_name)
    dealii = SolverBackend(
        family, "dealii", "deal.II (C++)",
        [exe] if exe else None,
        caps,
        "" if exe else (f"Executable '{exe_name}' not found. Build backend/solvers/cpp or set "
                        f"PDELAB_SOLVER_DIR."),
    )
    stub = SolverBackend(
        family, "stub", "Python stub (development)",
        [sys.executable, "-m", f"backend.solvers.stub.{family}"],
        STUB_CAPABILITIES[family],
    )
    return [dealii, stub]


def get_backend(family: str, kind: str) -> SolverBackend:
    for b in backends(family):
        if b.kind == kind:
            return b
    raise KeyError(kind)


def default_backend(family: str) -> SolverBackend:
    """Prefer a built deal.II solver; otherwise the labelled stub."""
    dealii, stub = backends(family)
    return dealii if dealii.available else stub
