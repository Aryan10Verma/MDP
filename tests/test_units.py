import pytest

from backend.validation import units as U


@pytest.mark.parametrize("v,q,u,si", [
    (100, "length", "cm", 1.0), (1000, "length", "mm", 1.0), (1, "time", "min", 60.0),
    (1, "pressure", "kPa", 1000.0), (2, "time", "h", 7200.0), (5, "velocity", "mm/s", 0.005),
    (1, "density", "g/cm³", 1000.0), (1, "dynamic_viscosity", "mPa·s", 1e-3),
])
def test_linear_conversions(v, q, u, si):
    assert U.to_si(v, q, u) == pytest.approx(si)


def test_celsius_uses_offset_not_scale():
    assert U.to_si(0, "temperature", "°C") == pytest.approx(273.15)
    assert U.to_si(100, "temperature", "°C") == pytest.approx(373.15)
    assert U.from_si(300, "temperature", "°C") == pytest.approx(26.85)
    # differences are not offset
    assert U.to_si(10, "temperature_difference", "°C") == pytest.approx(10)


def test_unknown_unit_rejected():
    with pytest.raises(U.UnitError):
        U.to_si(1, "length", "ft")


@pytest.mark.parametrize("model", [m for m in U.SCALAR_MODELS if m != "Generic (dimensionless)"])
def test_scalar_models_dimensionally_consistent(model):
    # the generic model is non-dimensional by definition (lengths enter as plain numbers)
    assert U.model_is_consistent(model)


def test_dimension_labels():
    assert U.QUANTITIES["velocity"].dimension_label == "L·T⁻¹"
