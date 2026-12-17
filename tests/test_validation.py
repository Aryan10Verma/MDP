import copy
import json

import pytest

from backend.parameter_generator.prm import generate, parse_prm
from backend.solvers.registry import ROOT, get_backend
from backend.validation.validate import VALIDATORS

PRESETS = {f: json.loads((ROOT / "configurations" / "default" / f"{f}.json").read_text(encoding="utf-8"))
           for f in ("laplace", "heat", "navier_stokes")}
STUB_OK = [(f, n) for f, d in PRESETS.items() for n in d if n != "Flow past a cylinder — Re 20"]


def raw(f, n):
    return copy.deepcopy(PRESETS[f][n])


@pytest.mark.parametrize("family,name", STUB_OK)
def test_presets_valid_for_stub(family, name):
    cfg, issues = VALIDATORS[family](raw(family, name), get_backend(family, "stub"))
    assert cfg is not None, [i.message for i in issues.errors]


def test_cylinder_preset_rejected_by_stub_but_valid_contract():
    r = raw("navier_stokes", "Flow past a cylinder — Re 20")
    cfg, issues = VALIDATORS["navier_stokes"](r, get_backend("navier_stokes", "stub"))
    assert cfg is None and any(i.key == "preset" for i in issues.errors)
    # against the deal.II capabilities the only error is the missing executable (if not built)
    b = get_backend("navier_stokes", "dealii")
    cfg, issues = VALIDATORS["navier_stokes"](r, b)
    assert {i.key for i in issues.errors} <= {"backend"}


def keys(family, r, kind="stub"):
    _, issues = VALIDATORS[family](r, get_backend(family, kind))
    return {i.key for i in issues.errors}


def test_non_integer_steps_rejected():
    r = raw("heat", "Aluminium plate — cooling hot spot")
    r["time"]["dt"] = 0.7
    assert "time.dt" in keys("heat", r)


def test_laplace_with_source_rejected():
    r = raw("laplace", "Poisson — manufactured solution")
    r["problem"] = "Laplace"
    assert "source" in keys("laplace", r)


def test_all_neumann_rejected():
    r = raw("laplace", "Electrostatics — parallel plates")
    for s in r["bc"].values():
        s.update(type="Neumann", value="0", unit="C/m²")
    assert "bc.left" in keys("laplace", r)


def test_nonpositive_coefficient_rejected():
    r = raw("laplace", "Poisson — manufactured solution")
    r["coefficient"] = {"mode": "expression", "value": "x - 0.5", "unit": "1"}
    assert "coefficient" in keys("laplace", r)


def test_below_absolute_zero_rejected():
    r = raw("heat", "Steel bar — heated edge with convection")
    r["initial"] = {"mode": "uniform", "value": "-300", "unit": "°C"}
    assert "initial" in keys("heat", r)


def test_cg_with_ilu_rejected_for_stub():
    r = raw("laplace", "Poisson — manufactured solution")
    r["solver"]["preconditioner"] = "ILU"
    assert "solver.preconditioner" in keys("laplace", r)


def test_moving_wall_normal_velocity_rejected():
    r = raw("navier_stokes", "Lid-driven cavity — Re 100")
    r["bc"]["top"]["uy"] = 0.5
    assert "bc.top" in keys("navier_stokes", r)


def test_reynolds_limit():
    r = raw("navier_stokes", "Lid-driven cavity — Re 100")
    r["mu"]["value"] = 1e-5
    assert "mu" in keys("navier_stokes", r)


def test_units_converted_to_si_in_prm():
    r = raw("heat", "Steel bar — heated edge with convection")
    cfg, _ = VALIDATORS["heat"](r, get_backend("heat", "stub"))
    prm = parse_prm(generate(cfg, "t"))
    assert float(prm["Geometry"]["Width"]) == pytest.approx(0.05)          # 5 cm
    assert float(prm["Time stepping"]["Time step"]) == pytest.approx(15.0)  # 0.25 min
    assert int(prm["Time stepping"]["Number of steps"]) == 40
    left = prm["Heat"]["Boundary conditions"]["Left"]
    assert left["Boundary id"] == "0" and left["Type"] == "Dirichlet"
    assert "273.15" in left["Value"]["Function expression"]                # 200 °C -> K
    assert prm["Heat"]["Boundary conditions"]["Right"]["Type"] == "Robin"


def test_user_values_never_altered():
    r = raw("heat", "Aluminium plate — cooling hot spot")
    before = json.dumps(r, sort_keys=True)
    VALIDATORS["heat"](r, get_backend("heat", "stub"))
    assert json.dumps(r, sort_keys=True) == before
