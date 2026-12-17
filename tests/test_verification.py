"""Numerical verification of the Python stub (the same checks run against deal.II with `python -m backend.verification dealii`)."""
import pytest

from backend import verification as V


def test_laplace_manufactured_solution_rates():
    rows = V.laplace_convergence("stub", refinements=(1, 2, 3))
    assert rows[-1]["rate_L2"] == pytest.approx(2.0, abs=0.1)
    assert rows[-1]["rate_H1"] == pytest.approx(1.0, abs=0.1)


def test_heat_crank_nicolson_second_order_in_time():
    rows = [r for r in V.heat_decay("stub", dts=(1.0, 0.5)) if not r.get("reference")]
    import math
    rate = math.log(rows[0]["time_error_K"] / rows[1]["time_error_K"]) / math.log(2)
    assert rate == pytest.approx(2.0, abs=0.15)


def test_cavity_re100_matches_ghia():
    r = V.cavity_vs_ghia("stub", 100, refine=2)
    assert r["max_abs_error"] < 0.02
