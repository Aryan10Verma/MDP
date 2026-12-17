
import numpy as np
import pytest

from backend.validation import expressions as ex


@pytest.mark.parametrize("src,x,y,val", [
    ("sin(πx)*sin(πy)", 0.5, 0.5, 1.0),
    ("x * y", 2, 3, 6),
    ("1000", 0, 0, 1000),
    ("5 * exp(-x^2-y^2)", 0, 0, 5),
    ("300 + 100 sin(πx)sin(πy)", 0.5, 0.5, 400),
    ("(x+1)(y+1)", 1, 2, 6),
    ("2x^2", 3, 0, 18),
    ("-x^2", 3, 0, -9),
    ("2^3^2", 0, 0, 512),
    ("x**2 + log(1)", 2, 0, 4),
])
def test_evaluate(src, x, y, val):
    p = ex.parse(src)
    assert p(x=np.array([x], float), y=np.array([y], float))[0] == pytest.approx(val)


@pytest.mark.parametrize("bad", ["", "foo(x)", "x+", "sin x", "t*x", "__import__('os')", "x,y", "a.b", "x;y",
                                 "lambda: 1", "exp(1, 2)", "[1]"])
def test_rejects(bad):
    with pytest.raises(ex.ExpressionError):
        ex.parse(bad)


def test_time_variable_only_when_allowed():
    assert ex.parse("t*x", ("x", "y", "t")).used_variables == {"t", "x"}


def test_muparser_roundtrip_matches():
    rng = np.random.default_rng(0)
    for src in ["sin(pi*x)*sin(pi*y)", "-x^2 + 3/(1+y)", "exp(-(x-0.5)^2/0.01)", "2^-x", "-(x+y)^2"]:
        p = ex.parse(src)
        q = ex.parse(p.muparser)          # muParser output is itself valid input
        X, Y = rng.random(20), rng.random(20)
        assert np.allclose(p(x=X, y=Y), q(x=X, y=Y))


def test_scaled_muparser_applies_offset():
    p = ex.parse("20 + x")
    s = ex.scaled_muparser(p, 1.0, 273.15)
    assert ex.parse(s)(x=np.array([0.0]), y=np.array([0.0]))[0] == pytest.approx(293.15)


def test_latex_contains_pi_and_sin():
    tex = ex.parse("sin(πx)").latex
    assert r"\pi" in tex and r"\sin" in tex


def test_sample_check_detects_singularity():
    p = ex.parse("1/(x-0.5)")
    assert ex.sample_check(p, (0, 0, 1, 1)) is not None
    assert ex.sample_check(ex.parse("1/(x+1)"), (0, 0, 1, 1)) is None
