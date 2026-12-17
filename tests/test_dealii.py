"""Checks of the deal.II executables through the .prm contract. Skipped when they are not built."""
import json
import math

import pytest

from backend import verification as V
from backend.solvers.registry import get_backend


def _need(family):
    if not get_backend(family, "dealii").available:
        pytest.skip(f"deal.II {family} solver not built")


def test_dealii_laplace_rates():
    _need("laplace")
    rows = V.laplace_convergence("dealii", refinements=(1, 2, 3))
    assert rows[-1]["rate_L2"] == pytest.approx(2.0, abs=0.1)
    assert rows[-1]["rate_H1"] == pytest.approx(1.0, abs=0.1)


def test_dealii_heat_crank_nicolson_order():
    _need("heat")
    rows = [r for r in V.heat_decay("dealii", dts=(1.0, 0.5)) if not r.get("reference")]
    rate = math.log(rows[0]["time_error_K"] / rows[1]["time_error_K"]) / math.log(2)
    assert rate == pytest.approx(2.0, abs=0.15)


@pytest.mark.parametrize("family,preset", [("heat", "Steel bar — heated edge with convection"),
                                           ("laplace", "Electrostatics — parallel plates")])
def test_dealii_agrees_with_stub(family, preset):
    _need(family)
    raw = V._preset(family, preset)
    res = {}
    for kind in ("stub", "dealii"):
        d = V.run_solver(family, raw, kind)
        diag = json.loads((d / "diagnostics.json").read_text())
        res[kind] = diag["time_history"][-1] if family == "heat" else diag["statistics"]
    for key in ("min", "max", "mean"):
        assert res["dealii"][key] == pytest.approx(res["stub"][key], rel=1e-7, abs=1e-9)
