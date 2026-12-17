"""Typed run configurations. All physical values are stored in SI units.

The raw form values (with the user's units) are kept alongside in
`RunConfig.inputs` so a run can be reproduced and reopened in the UI.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SIDES = ("left", "right", "bottom", "top")
# deal.II GridGenerator::subdivided_hyper_rectangle(..., colorize = true) boundary ids
BOUNDARY_IDS = {"left": 0, "right": 1, "bottom": 2, "top": 3}


@dataclass
class FieldSpec:
    """A scalar function of (x, y[, t]) entered by the user."""
    source: str                 # expression exactly as typed
    unit: str                   # unit the user typed it in
    quantity: str               # key in units.QUANTITIES
    latex: str                  # LaTeX of the expression as typed
    muparser_si: str            # muParser string returning SI values (x, y in m, t in s)
    constant_si: float | None = None   # set when the expression has no variables


@dataclass
class Domain:
    x0: float
    y0: float
    lx: float
    ly: float
    display_unit: str = "m"


@dataclass
class Mesh:
    nx: int
    ny: int
    global_refinement: int
    fe_degree: int = 1
    adaptive: bool = False
    max_refinement: int = 0

    @property
    def cells_x(self) -> int:
        return self.nx * 2 ** self.global_refinement

    @property
    def cells_y(self) -> int:
        return self.ny * 2 ** self.global_refinement

    @property
    def n_cells(self) -> int:
        return self.cells_x * self.cells_y

    def scalar_dofs(self, degree: int | None = None) -> int:
        p = degree or self.fe_degree
        return (p * self.cells_x + 1) * (p * self.cells_y + 1)


@dataclass
class LinearSolver:
    solver: str
    preconditioner: str
    max_iterations: int
    relative_tolerance: float
    absolute_tolerance: float


@dataclass
class Boundary:
    type: str
    value: FieldSpec | None = None         # Dirichlet value or Neumann flux
    h: float | None = None                  # Robin heat-transfer coefficient (SI)
    ambient: FieldSpec | None = None        # Robin ambient temperature
    velocity: tuple[float, float] | None = None   # Navier–Stokes (SI)
    velocity_unit: str | None = None


@dataclass
class LaplaceProblem:
    problem: Literal["Laplace", "Poisson"]
    model: str
    coefficient: FieldSpec
    source: FieldSpec
    boundaries: dict[str, Boundary]


@dataclass
class HeatProblem:
    density: float
    specific_heat: float
    conductivity: float
    diffusivity: float
    source: FieldSpec
    initial: FieldSpec
    boundaries: dict[str, Boundary]
    t0: float
    t_end: float
    dt: float
    n_steps: int
    method: str
    theta: float
    snapshot_every: int
    time_unit: str
    temperature_unit: str


@dataclass
class NavierStokesProblem:
    preset: str
    density: float
    dynamic_viscosity: float
    kinematic_viscosity: float
    boundaries: dict[str, Boundary]
    cylinder: dict | None
    pressure_mode: str
    pressure_value: float
    nonlinear_method: str
    nonlinear_max_iterations: int
    nonlinear_tolerance: float
    velocity_scale: float
    length_scale: float
    reynolds: float


@dataclass
class RunConfig:
    family: str
    backend: str                  # "dealii" | "stub"
    name: str
    domain: Domain
    mesh: Mesh
    linear_solver: LinearSolver
    problem: LaplaceProblem | HeatProblem | NavierStokesProblem
    inputs: dict = field(default_factory=dict)
    estimates: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["problem_type"] = type(self.problem).__name__
        return d
