"""Write and read deal.II ParameterHandler (.prm) files.

The .prm file is the contract between the Python application and the solver
executables. Its layout is documented in docs/prm-contract.md. Function-valued
entries use the subsection layout of dealii::Functions::ParsedFunction<dim>
("Function constants", "Function expression", "Variable names") so the C++
side can call ParsedFunction::declare_parameters / parse_parameters directly.

All values are SI. Coordinates in expressions are in metres, time in seconds.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

from backend.validation.config import (
    BOUNDARY_IDS, SIDES, FieldSpec, HeatProblem, LaplaceProblem, NavierStokesProblem, RunConfig,
)

CONTRACT_VERSION = "1.0"
PI = repr(math.pi)


class _Writer:
    def __init__(self):
        self.lines: list[str] = []
        self.depth = 0

    def comment(self, text: str = ""):
        self.lines.append("  " * self.depth + ("# " + text if text else "#"))

    def blank(self):
        self.lines.append("")

    def set(self, key: str, value):
        if isinstance(value, bool):
            value = "true" if value else "false"
        elif isinstance(value, float):
            value = repr(value)
        self.lines.append("  " * self.depth + f"set {key} = {value}")

    def sub(self, name: str):
        w = self

        class _Ctx:
            def __enter__(self_inner):
                w.lines.append("  " * w.depth + f"subsection {name}")
                w.depth += 1

            def __exit__(self_inner, *a):
                w.depth -= 1
                w.lines.append("  " * w.depth + "end")
        return _Ctx()

    def function(self, name: str, spec: FieldSpec, note: str = ""):
        with self.sub(name):
            if note:
                self.comment(note)
            self.comment(f"user input: {spec.source} [{spec.unit}] -> SI")
            self.set("Function constants", f"pi={PI}")
            self.set("Function expression", spec.muparser_si)
            self.set("Variable names", "x,y,t")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _header(w: _Writer, cfg: RunConfig, run_id: str):
    w.comment("=" * 70)
    w.comment(f"PDE LAB parameter file — contract version {CONTRACT_VERSION}")
    w.comment(f"Run: {run_id}   Name: {cfg.name}")
    w.comment(f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    w.comment("All quantities in SI units. Expression variables: x, y [m], t [s].")
    w.comment("Boundary ids follow GridGenerator::subdivided_hyper_rectangle(colorize=true):")
    w.comment("  left = 0, right = 1, bottom = 2, top = 3")
    w.comment("=" * 70)
    w.blank()
    w.set("Contract version", CONTRACT_VERSION)
    w.set("Problem", cfg.family)
    w.set("Run name", cfg.name.replace("\n", " ").replace("#", ""))
    w.blank()


def _common(w: _Writer, cfg: RunConfig):
    d, m, s = cfg.domain, cfg.mesh, cfg.linear_solver
    with w.sub("Geometry"):
        w.set("Origin x", d.x0)
        w.set("Origin y", d.y0)
        w.set("Width", d.lx)
        w.set("Height", d.ly)
    w.blank()
    with w.sub("Mesh"):
        w.set("Subdivisions x", m.nx)
        w.set("Subdivisions y", m.ny)
        w.set("Global refinement", m.global_refinement)
        w.set("Finite element degree", m.fe_degree)
        w.set("Adaptive refinement", m.adaptive)
        w.set("Maximum refinement level", m.max_refinement)
    w.blank()
    with w.sub("Linear solver"):
        w.set("Solver", s.solver)
        w.set("Preconditioner", s.preconditioner)
        w.set("Max iterations", s.max_iterations)
        w.set("Relative tolerance", s.relative_tolerance)
        w.set("Absolute tolerance", s.absolute_tolerance)
    w.blank()


def _output(w: _Writer, every: int = 1):
    with w.sub("Output"):
        w.set("Output directory", "output")
        w.set("Base name", "solution")
        w.set("Snapshot interval", every)
        w.set("Diagnostics file", "diagnostics.json")


def generate(cfg: RunConfig, run_id: str) -> str:
    w = _Writer()
    _header(w, cfg, run_id)
    _common(w, cfg)
    p = cfg.problem
    if isinstance(p, LaplaceProblem):
        with w.sub("Laplace"):
            w.set("Problem type", p.problem)
            w.set("Physical model", p.model)
            w.comment("-div(k grad u) = f")
            w.function("Coefficient", p.coefficient)
            w.function("Source", p.source)
            with w.sub("Boundary conditions"):
                for side in SIDES:
                    b = p.boundaries[side]
                    with w.sub(side.capitalize()):
                        w.set("Boundary id", BOUNDARY_IDS[side])
                        w.set("Type", b.type)
                        note = "u = g" if b.type == "Dirichlet" else "k grad(u).n = q  (n: outward normal)"
                        w.function("Value", b.value, note)
        w.blank()
        _output(w)
    elif isinstance(p, HeatProblem):
        with w.sub("Heat"):
            w.comment("rho c_p dT/dt = div(k grad T) + Q")
            w.set("Density", p.density)
            w.set("Specific heat", p.specific_heat)
            w.set("Thermal conductivity", p.conductivity)
            w.set("Thermal diffusivity", p.diffusivity)
            w.function("Source", p.source)
            w.function("Initial temperature", p.initial)
            with w.sub("Boundary conditions"):
                for side in SIDES:
                    b = p.boundaries[side]
                    with w.sub(side.capitalize()):
                        w.set("Boundary id", BOUNDARY_IDS[side])
                        w.set("Type", b.type)
                        if b.type == "Dirichlet":
                            w.function("Value", b.value, "T = g")
                        elif b.type in ("Neumann", "Insulated"):
                            w.function("Value", b.value, "k grad(T).n = q  (heat flux INTO the domain)")
                        elif b.type == "Robin":
                            w.comment("-k grad(T).n = h (T - T_ambient)")
                            w.set("Heat transfer coefficient", b.h)
                            w.function("Ambient temperature", b.ambient)
        w.blank()
        with w.sub("Time stepping"):
            w.set("Initial time", p.t0)
            w.set("Final time", p.t_end)
            w.set("Time step", p.dt)
            w.set("Number of steps", p.n_steps)
            w.set("Method", p.method)
            w.set("Theta", float(p.theta))
        w.blank()
        _output(w, p.snapshot_every)
    elif isinstance(p, NavierStokesProblem):
        with w.sub("Navier-Stokes"):
            w.comment("rho (u.grad)u = -grad p + mu lap u,  div u = 0   (steady)")
            w.set("Preset", p.preset)
            w.set("Density", p.density)
            w.set("Dynamic viscosity", p.dynamic_viscosity)
            w.set("Kinematic viscosity", p.kinematic_viscosity)
            w.set("Reynolds number", float(p.reynolds))
            w.set("Reference velocity", float(p.velocity_scale))
            w.set("Reference length", float(p.length_scale))
            if p.cylinder:
                with w.sub("Cylinder"):
                    w.set("Center x", p.cylinder["cx"])
                    w.set("Center y", p.cylinder["cy"])
                    w.set("Radius", p.cylinder["r"])
            with w.sub("Boundary conditions"):
                for side in SIDES:
                    b = p.boundaries[side]
                    with w.sub(side.capitalize()):
                        w.set("Boundary id", BOUNDARY_IDS[side])
                        w.set("Type", b.type)
                        vx, vy = b.velocity or (0.0, 0.0)
                        w.set("Velocity x", float(vx))
                        w.set("Velocity y", float(vy))
            with w.sub("Pressure"):
                w.set("Reference", p.pressure_mode)
                w.set("Value", float(p.pressure_value))
            with w.sub("Nonlinear solver"):
                w.set("Method", p.nonlinear_method)
                w.set("Max iterations", p.nonlinear_max_iterations)
                w.set("Tolerance", p.nonlinear_tolerance)
        w.blank()
        _output(w)
    return w.text()


# ------------------------------------------------------------------ reader
def parse_prm(text: str) -> dict:
    """Parse a ParameterHandler file into nested dicts of strings."""
    root: dict = {}
    stack = [root]
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("subsection "):
            name = line[len("subsection "):].strip()
            stack[-1].setdefault(name, {})
            stack.append(stack[-1][name])
        elif line == "end":
            if len(stack) == 1:
                raise ValueError(f"line {lineno}: 'end' without subsection")
            stack.pop()
        elif line.startswith("set "):
            key, _, value = line[4:].partition("=")
            stack[-1][key.strip()] = value.strip()
        else:
            raise ValueError(f"line {lineno}: cannot parse '{raw}'")
    if len(stack) != 1:
        raise ValueError("unterminated subsection")
    return root
