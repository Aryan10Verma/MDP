"""Turn raw form values into a validated RunConfig.

Every check produces an Issue tied to the form key it concerns so the UI can
show the message next to the field. Nothing here changes what the user typed:
if a value is unusable, it is rejected with an explanation, never adjusted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.solvers.registry import SolverBackend
from backend.validation import expressions as ex
from backend.validation import units as U
from backend.validation.config import (
    SIDES, Boundary, Domain, FieldSpec, HeatProblem, LaplaceProblem, LinearSolver, Mesh,
    NavierStokesProblem, RunConfig,
)


@dataclass
class Issue:
    key: str
    message: str
    level: str = "error"   # "error" | "warning"


class Issues(list):
    def error(self, key: str, msg: str):
        self.append(Issue(key, msg, "error"))

    def warn(self, key: str, msg: str):
        self.append(Issue(key, msg, "warning"))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self if i.level == "warning"]

    def for_key(self, key: str) -> list[Issue]:
        return [i for i in self if i.key == key]


# ------------------------------------------------------------------ helpers
def _num(raw, key, issues: Issues, *, name: str, positive=False, nonneg=False,
         lo=None, hi=None, integer=False) -> float | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        issues.error(key, f"{name} is required.")
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        issues.error(key, f"{name} must be a number.")
        return None
    if not math.isfinite(v):
        issues.error(key, f"{name} must be finite.")
        return None
    if integer and not float(v).is_integer():
        issues.error(key, f"{name} must be a whole number.")
        return None
    if positive and v <= 0:
        issues.error(key, f"{name} must be greater than zero.")
        return None
    if nonneg and v < 0:
        issues.error(key, f"{name} cannot be negative.")
        return None
    if lo is not None and v < lo:
        issues.error(key, f"{name} must be at least {lo:g}.")
        return None
    if hi is not None and v > hi:
        issues.error(key, f"{name} must be at most {hi:g}.")
        return None
    return int(v) if integer else v


def _quantity_si(raw: dict, key: str, quantity: str, issues: Issues, name: str, **kw) -> float | None:
    v = _num(raw.get("value"), key, issues, name=name, **kw)
    if v is None:
        return None
    unit = raw.get("unit") or U.QUANTITIES[quantity].si_symbol
    try:
        si = U.to_si(v, quantity, unit)
    except U.UnitError as e:
        issues.error(key, str(e))
        return None
    if quantity == "temperature" and si <= 0:
        issues.error(key, f"{name} must be above absolute zero (got {si:g} K).")
        return None
    return si


def _field(text, unit, quantity, key, issues: Issues, domain: tuple | None, *,
           variables=("x", "y"), name="Expression", t_values=(0.0,)) -> FieldSpec | None:
    try:
        U.QUANTITIES[quantity].unit(unit)
    except U.UnitError as e:
        issues.error(key, str(e))
        return None
    except KeyError:
        issues.error(key, f"Unknown quantity '{quantity}'.")
        return None
    try:
        p = ex.parse(str(text), variables)
    except ex.ExpressionError as e:
        issues.error(key, f"{name}: {e}")
        return None
    if domain is not None:
        msg = ex.sample_check(p, domain, t_values)
        if msg:
            issues.error(key, f"{name}: {msg}")
            return None
    scale, offset = U.scale_offset(quantity, unit)
    const = None
    if p.is_constant:
        const = p.constant_value() * scale + offset
    return FieldSpec(source=p.source, unit=unit, quantity=quantity, latex=p.latex,
                     muparser_si=ex.scaled_muparser(p, scale, offset), constant_si=const)


def _field_range(spec: FieldSpec, domain, variables, t_values=(0.0,), n=31):
    p = ex.parse(spec.source, variables)
    x0, y0, lx, ly = domain
    xs, ys = np.meshgrid(np.linspace(x0, x0 + lx, n), np.linspace(y0, y0 + ly, n))
    scale, offset = U.scale_offset(spec.quantity, spec.unit)
    vals = []
    for t in t_values:
        env = {"x": xs, "y": ys}
        if "t" in variables:
            env["t"] = np.full_like(xs, t)
        vals.append(p(**env) * scale + offset)
    arr = np.concatenate([v.ravel() for v in vals])
    return float(arr.min()), float(arr.max())


def _domain(raw: dict, issues: Issues) -> Domain | None:
    unit = raw.get("unit", "m")
    ok = True
    vals = {}
    for k, name, kw in (("x0", "Origin x", {}), ("y0", "Origin y", {}),
                        ("lx", "Width Lx", {"positive": True}), ("ly", "Height Ly", {"positive": True})):
        v = _num(raw.get(k), f"domain.{k}", issues, name=name, **kw)
        if v is None:
            ok = False
        else:
            vals[k] = U.to_si(v, "length", unit)
    if not ok:
        return None
    aspect = max(vals["lx"], vals["ly"]) / min(vals["lx"], vals["ly"])
    if aspect > 50:
        issues.warn("domain.lx", f"Aspect ratio {aspect:.0f}:1 is extreme; elements will be highly "
                                 f"stretched unless subdivisions are chosen to match.")
    return Domain(vals["x0"], vals["y0"], vals["lx"], vals["ly"], unit)


def _mesh(raw: dict, issues: Issues, caps: dict, domain: Domain | None) -> Mesh | None:
    nx = _num(raw.get("nx"), "mesh.nx", issues, name="Subdivisions in X", integer=True, lo=1, hi=512)
    ny = _num(raw.get("ny"), "mesh.ny", issues, name="Subdivisions in Y", integer=True, lo=1, hi=512)
    r = _num(raw.get("refine"), "mesh.refine", issues, name="Global refinement", integer=True, lo=0, hi=10)
    deg = _num(raw.get("degree", 1), "mesh.degree", issues, name="Element degree", integer=True, lo=1, hi=4)
    if None in (nx, ny, r, deg):
        return None
    degrees = caps.get("fe_degrees")
    if degrees and deg not in degrees:
        issues.error("mesh.degree", f"Element degree {deg} is not supported by this solver "
                                    f"(supported: {', '.join(map(str, degrees))}).")
    adaptive = bool(raw.get("adaptive", False))
    if adaptive and not caps.get("adaptive_refinement"):
        issues.error("mesh.adaptive", "Adaptive refinement is not implemented by the selected solver.")
    max_ref = int(raw.get("max_refinement", 0) or 0)
    m = Mesh(nx, ny, r, deg, adaptive, max_ref)
    if domain is not None:
        hx, hy = domain.lx / m.cells_x, domain.ly / m.cells_y
        ar = max(hx, hy) / min(hx, hy)
        if ar > 10:
            issues.warn("mesh.nx", f"Cells have aspect ratio {ar:.1f}:1. Choose subdivisions "
                                   f"proportional to the domain size for better accuracy.")
    return m


def _linear_solver(raw: dict, issues: Issues, caps: dict) -> LinearSolver | None:
    solver = raw.get("solver")
    prec = raw.get("preconditioner")
    if solver not in caps.get("linear_solvers", []):
        issues.error("solver.solver", f"Linear solver '{solver}' is not supported by the selected backend.")
    if prec not in caps.get("preconditioners", []):
        issues.error("solver.preconditioner", f"Preconditioner '{prec}' is not supported by the selected backend.")
    for a, b, why in caps.get("incompatible", []):
        if solver == a and prec == b:
            issues.error("solver.preconditioner", f"{a} with {b} is not supported: {why}")
    if solver == "Direct" and prec not in (None, "None", "Identity"):
        issues.warn("solver.preconditioner", "A direct solver ignores the preconditioner.")
    it = _num(raw.get("max_iter"), "solver.max_iter", issues, name="Maximum iterations",
              integer=True, lo=1, hi=1_000_000)
    rtol = _num(raw.get("rtol"), "solver.rtol", issues, name="Relative tolerance", positive=True, hi=0.5)
    atol = _num(raw.get("atol"), "solver.atol", issues, name="Absolute tolerance", nonneg=True)
    if None in (it, rtol, atol):
        return None
    return LinearSolver(solver, prec, it, rtol, atol)


def _check_backend(backend: SolverBackend, issues: Issues):
    if not backend.available:
        issues.error("backend", f"The {backend.label} backend is not available: {backend.reason}")


def _dof_check(dofs: int, caps: dict, issues: Issues, key="mesh.refine"):
    limit = caps.get("max_dofs")
    if limit and dofs > limit:
        issues.error(key, f"About {dofs:,} degrees of freedom exceeds this solver's limit of "
                          f"{limit:,}. Reduce subdivisions or refinement.")
    elif limit and dofs > 0.5 * limit:
        issues.warn(key, f"About {dofs:,} degrees of freedom — the run may take a while and use "
                         f"significant memory.")


def domain_tuple(d: Domain) -> tuple[float, float, float, float]:
    return (d.x0, d.y0, d.lx, d.ly)


# ------------------------------------------------------------------ Laplace / Poisson
def validate_laplace(raw: dict, backend: SolverBackend) -> tuple[RunConfig | None, Issues]:
    issues = Issues()
    caps = backend.capabilities
    _check_backend(backend, issues)
    name = (raw.get("name") or "").strip()
    if not name:
        issues.error("name", "Give the simulation a name.")
    model = raw.get("model")
    if model not in U.SCALAR_MODELS:
        issues.error("model", "Choose a physical interpretation.")
        return None, issues
    qs = U.SCALAR_MODELS[model]
    domain = _domain(raw.get("domain", {}), issues)
    dt = domain_tuple(domain) if domain else None
    mesh = _mesh(raw.get("mesh", {}), issues, caps, domain)
    lin = _linear_solver(raw.get("solver", {}), issues, caps)
    problem = raw.get("problem")

    c = raw.get("coefficient", {})
    if c.get("mode") == "expression" and not caps.get("variable_coefficient"):
        issues.error("coefficient", "The selected solver does not support a spatially varying coefficient.")
    coef = _field(c.get("value"), c.get("unit"), qs["k"], "coefficient", issues, dt,
                  name="Coefficient k")
    if coef is not None and dt is not None:
        kmin, _ = _field_range(coef, dt, ("x", "y"))
        if kmin <= 0:
            issues.error("coefficient", f"Coefficient must be strictly positive in the whole domain "
                                        f"(minimum found: {kmin:g}). The problem is not elliptic otherwise.")
    if c.get("mode") == "constant" and coef is not None and coef.constant_si is None:
        issues.error("coefficient", "A constant coefficient cannot depend on x or y. "
                                    "Switch to 'Spatial expression'.")

    s = raw.get("source", {})
    mode = s.get("mode", "zero")
    if problem == "Laplace" and mode != "zero":
        issues.error("source", "The Laplace equation has no source term. Choose 'Poisson' to use f ≠ 0.")
    text = "0" if mode == "zero" else s.get("value")
    src = _field(text, s.get("unit"), qs["f"], "source", issues, dt, name="Source f")
    if src is not None and mode == "constant" and src.constant_si is None:
        issues.error("source", "A constant source cannot depend on x or y. Switch to 'Spatial expression'.")
    if problem == "Poisson" and src is not None and src.constant_si == 0:
        issues.warn("source", "Source is zero, so this Poisson problem is a Laplace problem.")

    bcs: dict[str, Boundary] = {}
    for side in SIDES:
        b = raw.get("bc", {}).get(side, {})
        t = b.get("type")
        key = f"bc.{side}"
        if t not in caps.get("boundary_types", []):
            issues.error(key, f"Boundary type '{t}' is not supported by the selected solver.")
            continue
        q = qs["u"] if t == "Dirichlet" else qs["q"]
        spec = _field(b.get("value"), b.get("unit"), q, key, issues, dt,
                      name=f"{side.capitalize()} boundary value")
        if spec is not None and q == "temperature" and dt is not None:
            lo, _ = _field_range(spec, dt, ("x", "y"))
            if lo <= 0:
                issues.error(key, f"{side.capitalize()} boundary temperature falls to {lo:g} K, below absolute zero.")
        bcs[side] = Boundary(type=t, value=spec)
    if len(bcs) == 4 and all(b.type == "Neumann" for b in bcs.values()):
        issues.error("bc.left", "All four boundaries are Neumann: the solution is then only defined "
                                "up to a constant and may not exist. Set at least one boundary to Dirichlet.")
    if mesh:
        _dof_check(mesh.scalar_dofs(), caps, issues)
    if issues.errors:
        return None, issues
    cfg = RunConfig(
        family="laplace", backend=backend.kind, name=name, domain=domain, mesh=mesh,
        linear_solver=lin,
        problem=LaplaceProblem(problem, model, coef, src, bcs),
        inputs=raw,
        estimates={"cells": mesh.n_cells, "dofs": mesh.scalar_dofs()},
    )
    return cfg, issues


# ------------------------------------------------------------------ Heat
THETA = {"Backward Euler": 1.0, "Crank–Nicolson": 0.5}


def validate_heat(raw: dict, backend: SolverBackend) -> tuple[RunConfig | None, Issues]:
    issues = Issues()
    caps = backend.capabilities
    _check_backend(backend, issues)
    name = (raw.get("name") or "").strip()
    if not name:
        issues.error("name", "Give the simulation a name.")
    domain = _domain(raw.get("domain", {}), issues)
    dt_dom = domain_tuple(domain) if domain else None
    mesh = _mesh(raw.get("mesh", {}), issues, caps, domain)
    lin = _linear_solver(raw.get("solver", {}), issues, caps)

    rho = _quantity_si(raw.get("rho", {}), "rho", "density", issues, "Density ρ", positive=True)
    cp = _quantity_si(raw.get("cp", {}), "cp", "specific_heat", issues, "Specific heat cₚ", positive=True)
    k = _quantity_si(raw.get("k", {}), "k", "thermal_conductivity", issues, "Conductivity k", positive=True)
    alpha = k / (rho * cp) if None not in (rho, cp, k) else None

    tm = raw.get("time", {})
    tunit = tm.get("unit", "s")
    t0 = _num(tm.get("t0"), "time.t0", issues, name="Initial time", nonneg=True)
    t1 = _num(tm.get("t_end"), "time.t_end", issues, name="Final time", positive=True)
    dts = _num(tm.get("dt"), "time.dt", issues, name="Time step Δt", positive=True)
    n_steps = None
    if None not in (t0, t1, dts):
        t0, t1, dts = (U.to_si(v, "time", tunit) for v in (t0, t1, dts))
        if t1 <= t0:
            issues.error("time.t_end", "Final time must be after the initial time.")
        else:
            n = (t1 - t0) / dts
            if abs(n - round(n)) > 1e-9 * max(1.0, n):
                lo, hi = math.floor(n), math.ceil(n)
                sug = [f"{U.from_si((t1 - t0) / m, 'time', tunit):.6g} {tunit}" for m in (lo, hi) if m >= 1]
                issues.error("time.dt", f"(t_end − t₀)/Δt = {n:.6g} is not a whole number of steps. "
                                        f"Use Δt = {' or '.join(sug)}, or change the end time.")
            else:
                n_steps = int(round(n))
                if n_steps > caps.get("max_steps", 10**9):
                    issues.error("time.dt", f"{n_steps:,} steps exceeds this solver's limit of "
                                            f"{caps['max_steps']:,}. Increase Δt or shorten the run.")
    method = tm.get("method")
    if method not in caps.get("time_methods", []):
        issues.error("time.method", f"Time method '{method}' is not supported by the selected solver.")
    theta = THETA.get(method)
    if method == "θ-method":
        theta = _num(tm.get("theta"), "time.theta", issues, name="θ", lo=0.0, hi=1.0)
        if theta is not None and theta < 0.5:
            issues.warn("time.theta", "θ < 0.5 is only conditionally stable: the solution can blow up "
                                      "unless Δt is very small.")
    if theta == 0.5 and n_steps:
        issues.warn("time.method", "Crank–Nicolson can show non-physical oscillations with "
                                   "discontinuous initial/boundary data. Backward Euler damps them.")
    snap = _num(tm.get("snapshot_every"), "time.snapshot_every", issues, name="Snapshot frequency",
                integer=True, lo=1)
    if snap and n_steps and (n_steps // snap + 1) > 400:
        issues.warn("time.snapshot_every", f"{n_steps // snap + 1} snapshots will be written; "
                                           f"consider a larger snapshot interval.")
    if alpha and mesh and domain and dts and theta is not None and theta < 0.5:
        h = min(domain.lx / mesh.cells_x, domain.ly / mesh.cells_y)
        limit = h * h / (4 * alpha * (1 - 2 * theta)) if theta < 0.5 else math.inf
        if dts > limit:
            issues.error("time.dt", f"For θ = {theta:g} this Δt exceeds the stability limit "
                                    f"≈ {limit:.3g} s for this mesh.")

    times = (t0 or 0.0, ((t0 or 0) + (t1 or 0)) / 2, t1 or 0.0)
    s = raw.get("source", {})
    mode = s.get("mode", "zero")
    src = _field("0" if mode == "zero" else s.get("value"), s.get("unit"), "volumetric_heat",
                 "source", issues, dt_dom, variables=("x", "y", "t"), name="Heat source Q", t_values=times)
    ini = raw.get("initial", {})
    tunit_T = ini.get("unit", "K")
    if ini.get("mode") == "uniform":
        ini_text = ini.get("value")
    else:
        ini_text = ini.get("value")
    init = _field(ini_text, tunit_T, "temperature", "initial", issues, dt_dom, name="Initial temperature")
    if init is not None and dt_dom:
        tmin, _ = _field_range(init, dt_dom, ("x", "y"))
        if tmin <= 0:
            issues.error("initial", f"Initial temperature falls to {tmin:g} K, below absolute zero.")
    if init is not None and ini.get("mode") == "uniform" and init.constant_si is None:
        issues.error("initial", "A uniform temperature cannot depend on x or y. Choose 'Spatial expression'.")

    bcs: dict[str, Boundary] = {}
    for side in SIDES:
        b = raw.get("bc", {}).get(side, {})
        t = b.get("type")
        key = f"bc.{side}"
        if t not in caps.get("boundary_types", []):
            issues.error(key, f"Boundary type '{t}' is not supported by the selected solver.")
            continue
        label = f"{side.capitalize()} boundary"
        if t == "Dirichlet":
            spec = _field(b.get("value"), b.get("unit"), "temperature", key, issues, dt_dom,
                          variables=("x", "y", "t"), name=label, t_values=times)
            if spec is not None and dt_dom:
                lo, _ = _field_range(spec, dt_dom, ("x", "y", "t"), times)
                if lo <= 0:
                    issues.error(key, f"{label}: temperature falls to {lo:g} K, below absolute zero.")
            bcs[side] = Boundary(t, value=spec)
        elif t == "Neumann":
            spec = _field(b.get("value"), b.get("unit"), "heat_flux", key, issues, dt_dom,
                          variables=("x", "y", "t"), name=label, t_values=times)
            bcs[side] = Boundary(t, value=spec)
        elif t == "Insulated":
            bcs[side] = Boundary(t, value=_field("0", "W/m²", "heat_flux", key, issues, None))
        elif t == "Robin":
            h = _quantity_si(b.get("h", {}), key, "heat_transfer_coeff", issues,
                             f"{label} heat-transfer coefficient h", positive=True)
            amb = b.get("ambient", {})
            spec = _field(amb.get("value"), amb.get("unit"), "temperature", key, issues, dt_dom,
                          variables=("x", "y", "t"), name=f"{label} ambient temperature", t_values=times)
            bcs[side] = Boundary(t, h=h, ambient=spec)
    if mesh:
        _dof_check(mesh.scalar_dofs(), caps, issues)
    if issues.errors:
        return None, issues
    cfg = RunConfig(
        family="heat", backend=backend.kind, name=name, domain=domain, mesh=mesh, linear_solver=lin,
        problem=HeatProblem(rho, cp, k, alpha, src, init, bcs, t0, t1, dts, n_steps, method, theta,
                            snap, tunit, tunit_T),
        inputs=raw,
        estimates={"cells": mesh.n_cells, "dofs": mesh.scalar_dofs(), "steps": n_steps,
                   "snapshots": n_steps // snap + 1 + (1 if n_steps % snap else 0)},
    )
    return cfg, issues


# ------------------------------------------------------------------ Navier–Stokes
def validate_navier_stokes(raw: dict, backend: SolverBackend) -> tuple[RunConfig | None, Issues]:
    issues = Issues()
    caps = backend.capabilities
    _check_backend(backend, issues)
    name = (raw.get("name") or "").strip()
    if not name:
        issues.error("name", "Give the simulation a name.")
    preset = raw.get("preset")
    if preset not in caps.get("presets", []):
        issues.error("preset", f"'{preset}' is not supported by the selected solver.")
    domain = _domain(raw.get("domain", {}), issues)
    mesh = _mesh(raw.get("mesh", {}), issues, {**caps, "fe_degrees": None}, domain)
    if mesh:
        mesh.fe_degree = 2
        lim = caps.get("max_cells_per_side")
        if lim and max(mesh.cells_x, mesh.cells_y) > lim:
            issues.error("mesh.refine", f"{max(mesh.cells_x, mesh.cells_y)} cells per side exceeds this "
                                        f"solver's limit of {lim}. Reduce subdivisions or refinement.")
    lin = _linear_solver(raw.get("solver", {}), issues, caps)
    rho = _quantity_si(raw.get("rho", {}), "rho", "density", issues, "Density ρ", positive=True)
    mu = _quantity_si(raw.get("mu", {}), "mu", "dynamic_viscosity", issues, "Dynamic viscosity μ",
                      positive=True)
    nu = mu / rho if None not in (rho, mu) else None

    bcs: dict[str, Boundary] = {}
    speeds = []
    for side in SIDES:
        b = raw.get("bc", {}).get(side, {})
        t = b.get("type")
        key = f"bc.{side}"
        if t not in caps.get("boundary_types", []):
            issues.error(key, f"Boundary type '{t}' is not supported by the selected solver.")
            continue
        vel = None
        if t in ("Moving wall", "Inlet"):
            unit = b.get("unit", "m/s")
            ux = _num(b.get("ux", 0), key, issues, name="Velocity x-component")
            uy = _num(b.get("uy", 0), key, issues, name="Velocity y-component")
            if ux is None or uy is None:
                continue
            vel = (U.to_si(ux, "velocity", unit), U.to_si(uy, "velocity", unit))
            normal_comp = vel[0] if side in ("left", "right") else vel[1]
            tangential_comp = vel[1] if side in ("left", "right") else vel[0]
            if t == "Moving wall" and normal_comp != 0:
                issues.error(key, "A moving wall can only slide along itself: the normal velocity "
                                  "component must be zero (it would otherwise inject or remove fluid).")
            if t == "Inlet" and normal_comp == 0:
                issues.error(key, "Inlet velocity must have a component normal to the boundary.")
            if t == "Inlet":
                inward = normal_comp > 0 if side in ("left", "bottom") else normal_comp < 0
                if not inward:
                    issues.error(key, "Inlet velocity points out of the domain. Flip its sign.")
            if t == "Moving wall" and tangential_comp == 0:
                issues.warn(key, "Moving wall has zero velocity — this is the same as a no-slip wall.")
            speeds.append(math.hypot(*vel))
            bcs[side] = Boundary(t, velocity=vel, velocity_unit=unit)
        else:
            bcs[side] = Boundary(t, velocity=(0.0, 0.0) if t == "No-slip wall" else None)
    types = [b.type for b in bcs.values()]
    complete = len(bcs) == 4
    if complete and preset == "Flow past a cylinder" and ("Inlet" not in types or "Outlet (do-nothing)" not in types):
        issues.error("bc.left", "Flow past a cylinder needs one inlet and one outlet boundary.")
    if complete and "Outlet (do-nothing)" in types and "Inlet" not in types:
        issues.error("bc.right", "An outlet without an inlet: no fluid enters the domain.")
    if complete and "Inlet" in types and "Outlet (do-nothing)" not in types:
        issues.error("bc.right", "An inlet needs an outlet; otherwise mass cannot be conserved.")
    if len(bcs) == 4 and not speeds:
        issues.warn("bc.top", "No boundary drives the flow: the solution will be fluid at rest.")

    cyl = None
    if preset == "Flow past a cylinder" and domain:
        c = raw.get("cylinder", {})
        unit = domain.display_unit
        cx = _num(c.get("cx"), "cylinder", issues, name="Cylinder centre x")
        cy = _num(c.get("cy"), "cylinder", issues, name="Cylinder centre y")
        r = _num(c.get("r"), "cylinder", issues, name="Cylinder radius", positive=True)
        if None not in (cx, cy, r):
            cx, cy, r = (U.to_si(v, "length", unit) for v in (cx, cy, r))
            if (cx - r <= domain.x0 or cx + r >= domain.x0 + domain.lx or
                    cy - r <= domain.y0 or cy + r >= domain.y0 + domain.ly):
                issues.error("cylinder", "The cylinder must lie strictly inside the domain.")
            cyl = {"cx": cx, "cy": cy, "r": r}

    p = raw.get("pressure", {})
    pmode = p.get("mode", "Zero mean")
    pval = 0.0
    if pmode == "Outlet pressure":
        if complete and "Outlet (do-nothing)" not in types:
            issues.error("pressure", "An outlet pressure needs an outlet boundary. Use 'Zero mean' for enclosed flows.")
        v = _quantity_si({"value": p.get("value"), "unit": p.get("unit", "Pa")}, "pressure", "pressure",
                         issues, "Outlet pressure")
        pval = v if v is not None else 0.0
    elif "Outlet (do-nothing)" in types:
        issues.error("pressure", "With an outlet, pressure is fixed by the outlet condition. Choose 'Outlet pressure'.")

    nl = raw.get("nonlinear", {})
    nmethod = nl.get("method")
    if nmethod not in caps.get("nonlinear_methods", []):
        issues.error("nonlinear.method", f"Nonlinear method '{nmethod}' is not supported by the selected solver.")
    nmax = _num(nl.get("max_iter"), "nonlinear.max_iter", issues, name="Max nonlinear iterations",
                integer=True, lo=1, hi=100_000)
    ntol = _num(nl.get("tol"), "nonlinear.tol", issues, name="Nonlinear tolerance", positive=True, hi=0.1)

    U_ref = max(speeds) if speeds else 0.0
    L_ref = (2 * cyl["r"] if cyl else (domain.lx if domain else 0.0))
    re = U_ref * L_ref / nu if nu else 0.0
    if nu and re > caps.get("max_reynolds", math.inf):
        issues.error("mu", f"Re = {re:,.0f} exceeds the {caps['max_reynolds']:,} this steady solver "
                           f"supports. Steady laminar solutions may not exist at high Re.")
    elif re > 1000 and mesh and max(mesh.cells_x, mesh.cells_y) < 128:
        issues.warn("mesh.refine", f"Re = {re:,.0f} needs a fine mesh (≥128 cells per side) to resolve "
                                   f"boundary layers and secondary vortices.")
    if issues.errors:
        return None, issues
    n = mesh.cells_x * mesh.cells_y
    th_dofs = 2 * (2 * mesh.cells_x + 1) * (2 * mesh.cells_y + 1) + (mesh.cells_x + 1) * (mesh.cells_y + 1)
    cfg = RunConfig(
        family="navier_stokes", backend=backend.kind, name=name, domain=domain, mesh=mesh, linear_solver=lin,
        problem=NavierStokesProblem(preset, rho, mu, nu, bcs, cyl, pmode, pval, nmethod, nmax, ntol,
                                    U_ref, L_ref, re),
        inputs=raw,
        estimates={"cells": n, "dofs": th_dofs if backend.kind == "dealii" else 2 * (mesh.cells_x + 1) * (mesh.cells_y + 1),
                   "reynolds": re},
    )
    return cfg, issues


VALIDATORS = {"laplace": validate_laplace, "heat": validate_heat, "navier_stokes": validate_navier_stokes}
