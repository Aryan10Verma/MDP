"""Unit definitions and conversion to SI.

Every physical quantity has a dimension vector over the SI base units
(m, kg, s, K, A). A unit is a linear map to SI: value_SI = scale * value + offset.
Only temperature units carry an offset (°C -> K), and the offset is applied
only to absolute temperatures, never to temperature differences.
"""
from __future__ import annotations

from dataclasses import dataclass

# Dimension vectors: (length, mass, time, temperature, current)
Dim = tuple[int, int, int, int, int]


@dataclass(frozen=True)
class Unit:
    symbol: str
    scale: float
    offset: float = 0.0


@dataclass(frozen=True)
class Quantity:
    key: str
    name: str
    si_symbol: str
    dim: Dim
    units: tuple[Unit, ...]

    def unit(self, symbol: str) -> Unit:
        for u in self.units:
            if u.symbol == symbol:
                return u
        raise UnitError(f"'{symbol}' is not a valid unit for {self.name}. "
                        f"Choose one of: {', '.join(u.symbol for u in self.units)}.")

    @property
    def symbols(self) -> list[str]:
        return [u.symbol for u in self.units]

    @property
    def dimension_label(self) -> str:
        return dimension_string(self.dim)


class UnitError(ValueError):
    pass


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def dimension_string(dim: Dim) -> str:
    names = ("L", "M", "T", "Θ", "I")
    parts = []
    for n, p in zip(names, dim):
        if p == 1:
            parts.append(n)
        elif p != 0:
            parts.append(n + str(p).translate(_SUP))
    return "·".join(parts) if parts else "dimensionless"


def _q(key, name, si, dim, units):
    return Quantity(key, name, si, dim, tuple(Unit(*u) for u in units))


QUANTITIES: dict[str, Quantity] = {q.key: q for q in [
    _q("length", "Length", "m", (1, 0, 0, 0, 0),
       [("m", 1.0), ("cm", 1e-2), ("mm", 1e-3), ("μm", 1e-6)]),
    _q("time", "Time", "s", (0, 0, 1, 0, 0),
       [("s", 1.0), ("ms", 1e-3), ("min", 60.0), ("h", 3600.0)]),
    _q("temperature", "Temperature", "K", (0, 0, 0, 1, 0),
       [("K", 1.0, 0.0), ("°C", 1.0, 273.15)]),
    _q("temperature_difference", "Temperature difference", "K", (0, 0, 0, 1, 0),
       [("K", 1.0), ("°C", 1.0)]),
    _q("velocity", "Velocity", "m/s", (1, 0, -1, 0, 0),
       [("m/s", 1.0), ("cm/s", 1e-2), ("mm/s", 1e-3)]),
    _q("density", "Density", "kg/m³", (-3, 1, 0, 0, 0), [("kg/m³", 1.0), ("g/cm³", 1e3)]),
    _q("dynamic_viscosity", "Dynamic viscosity", "Pa·s", (-1, 1, -1, 0, 0),
       [("Pa·s", 1.0), ("mPa·s", 1e-3)]),
    _q("kinematic_viscosity", "Kinematic viscosity", "m²/s", (2, 0, -1, 0, 0),
       [("m²/s", 1.0), ("cSt", 1e-6)]),
    _q("thermal_conductivity", "Thermal conductivity", "W/(m·K)", (1, 1, -3, -1, 0),
       [("W/(m·K)", 1.0)]),
    _q("specific_heat", "Specific heat capacity", "J/(kg·K)", (2, 0, -2, -1, 0),
       [("J/(kg·K)", 1.0), ("kJ/(kg·K)", 1e3)]),
    _q("volumetric_heat", "Volumetric heat generation", "W/m³", (-1, 1, -3, 0, 0),
       [("W/m³", 1.0), ("kW/m³", 1e3), ("MW/m³", 1e6)]),
    _q("pressure", "Pressure", "Pa", (-1, 1, -2, 0, 0),
       [("Pa", 1.0), ("kPa", 1e3), ("MPa", 1e6)]),
    _q("potential", "Electric potential", "V", (2, 1, -3, 0, -1), [("V", 1.0), ("mV", 1e-3)]),
    _q("heat_flux", "Heat flux", "W/m²", (0, 1, -3, 0, 0), [("W/m²", 1.0), ("kW/m²", 1e3)]),
    _q("heat_transfer_coeff", "Heat transfer coefficient", "W/(m²·K)", (0, 1, -3, -1, 0),
       [("W/(m²·K)", 1.0)]),
    _q("thermal_diffusivity", "Thermal diffusivity", "m²/s", (2, 0, -1, 0, 0),
       [("m²/s", 1.0), ("mm²/s", 1e-6)]),
    _q("permittivity", "Permittivity", "F/m", (-3, -1, 4, 0, 2), [("F/m", 1.0)]),
    _q("charge_density", "Charge density", "C/m³", (-3, 0, 1, 0, 1), [("C/m³", 1.0)]),
    _q("surface_charge", "Surface charge density", "C/m²", (-2, 0, 1, 0, 1), [("C/m²", 1.0)]),
    _q("dimensionless", "Dimensionless", "1", (0, 0, 0, 0, 0), [("1", 1.0)]),
]}


def to_si(value: float, quantity: str, unit: str) -> float:
    """Convert a value in `unit` to SI for the given quantity."""
    q = QUANTITIES[quantity]
    u = q.unit(unit)
    return value * u.scale + u.offset


def from_si(value: float, quantity: str, unit: str) -> float:
    q = QUANTITIES[quantity]
    u = q.unit(unit)
    return (value - u.offset) / u.scale


def scale_offset(quantity: str, unit: str) -> tuple[float, float]:
    u = QUANTITIES[quantity].unit(unit)
    return u.scale, u.offset


def check_dimension(expected: Dim, actual: Dim, what: str) -> None:
    if expected != actual:
        raise UnitError(f"{what}: dimension {dimension_string(actual)} does not match "
                        f"the expected {dimension_string(expected)}.")


def mul_dim(*dims: Dim) -> Dim:
    return tuple(sum(d[i] for d in dims) for i in range(5))  # type: ignore[return-value]


def div_dim(a: Dim, b: Dim) -> Dim:
    return tuple(x - y for x, y in zip(a, b))  # type: ignore[return-value]


# Physical models for the scalar Laplace/Poisson field. Each model fixes the
# units of u, k, f and the Neumann flux so the equation -div(k grad u) = f is
# dimensionally consistent: [k][u]/L^2 == [f] and [k][u]/L == [q].
SCALAR_MODELS = {
    "Generic (dimensionless)": dict(u="dimensionless", k="dimensionless", f="dimensionless",
                                    q="dimensionless", u_label="u", k_label="k"),
    "Electrostatic potential": dict(u="potential", k="permittivity", f="charge_density",
                                    q="surface_charge", u_label="φ", k_label="ε"),
    "Steady heat conduction": dict(u="temperature", k="thermal_conductivity", f="volumetric_heat",
                                   q="heat_flux", u_label="T", k_label="k"),
}


def model_is_consistent(model: str) -> bool:
    m = SCALAR_MODELS[model]
    L = QUANTITIES["length"].dim
    ku = mul_dim(QUANTITIES[m["k"]].dim, QUANTITIES[m["u"]].dim)
    return (div_dim(ku, mul_dim(L, L)) == QUANTITIES[m["f"]].dim
            and div_dim(ku, L) == QUANTITIES[m["q"]].dim)
