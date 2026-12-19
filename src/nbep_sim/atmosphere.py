"""VLEO neutral atmosphere model for nbep-membrane-sim.

All quantities are in SI units unless noted.

Design notes
------------
The density table below is a clean, documented log-linear interpolation table
anchored at 150, 200, 250 and 300 km for moderate solar activity (F10.7 = 150
SFU). It is an engineering surrogate: it approximates total mass density and a
representative N2/O2/O mix that shifts toward atomic oxygen with altitude.
It is *not* NRLMSISE-00 and should be replaced with an optional NRLMSISE-00
integration before flight analysis.

The F10.7 scaling factor is a simple multiplier applied to the tabulated
densities:

    density(F10.7) = density(150 SFU) * (F10.7 / 150)

This is a first-order approximation; real thermospheric density responds to
solar activity non-linearly and with a lag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from nbep_sim.constants import MU_E, N_A, R_E


@dataclass(frozen=True)
class AtmosphereState:
    """Neutral atmosphere state at a given altitude.

    Parameters
    ----------
    altitude_km:
        Altitude above Earth's surface in km.
    temperature_k:
        Neutral temperature in K.
    total_density_kg_m3:
        Total neutral mass density in kg/m^3.
    number_densities_m3:
        Species number densities in m^-3, keys ``"N2"``, ``"O2"``, ``"O"``.
    mass_fractions:
        Species mass fractions, keys ``"N2"``, ``"O2"``, ``"O"``, summing to 1.0.
    mean_molar_mass_kg_mol:
        Mixture mean molar mass in kg/mol.
    """

    altitude_km: float
    temperature_k: float
    total_density_kg_m3: float
    number_densities_m3: dict[str, float]
    mass_fractions: dict[str, float]
    mean_molar_mass_kg_mol: float


# --- Log-linear atmosphere table (moderate solar activity, F10.7 = 150 SFU) ---
#
# Each row: altitude_km, temperature_k, total_density_kg_m3,
#           mass fractions (N2, O2, O)
_ATMOSPHERE_TABLE: tuple[tuple[float, float, float, tuple[float, float, float]], ...] = (
    (150.0, 900.0, 2.5e-10, (0.78, 0.21, 0.01)),
    (200.0, 950.0, 2.5e-11, (0.60, 0.25, 0.15)),
    (250.0, 1000.0, 3.0e-12, (0.20, 0.15, 0.65)),
    (300.0, 1050.0, 5.0e-13, (0.05, 0.05, 0.90)),
)

_SPECIES = ("N2", "O2", "O")
_MOLAR_MASS_KG_MOL = {"N2": 0.028014, "O2": 0.031998, "O": 0.015999}


def orbital_velocity_m_s(altitude_km: float) -> float:
    """Circular orbital velocity at the given altitude.

    Parameters
    ----------
    altitude_km:
        Altitude above Earth's surface in km.

    Returns
    -------
    float
        Orbital velocity in m/s.
    """
    radius_m = R_E + altitude_km * 1000.0
    return math.sqrt(MU_E / radius_m)


def _bracket(
    table: tuple[tuple[float, ...], ...], altitude_km: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the two table rows bracketing ``altitude_km``."""
    for i in range(len(table) - 1):
        if table[i][0] <= altitude_km <= table[i + 1][0]:
            return table[i], table[i + 1]
    raise ValueError(
        f"altitude_km={altitude_km} outside valid range 150.0-300.0"
    )


def _log_linear(
    x0: float, y0: float, x1: float, y1: float, x: float
) -> float:
    """Log-linear interpolation of ``y`` at ``x`` between two anchor points."""
    return math.exp(
        math.log(y0) + (math.log(y1) - math.log(y0)) * (x - x0) / (x1 - x0)
    )


def _interp_mass_fractions(
    x0: float, f0: tuple[float, float, float], x1: float, f1: tuple[float, float, float], x: float
) -> tuple[float, float, float]:
    """Linear interpolation of mass fractions between two anchor points."""
    t = (x - x0) / (x1 - x0)
    return tuple(f0[i] + t * (f1[i] - f0[i]) for i in range(3))


def get_atmosphere(
    altitude_km: float, solar_flux_f107: float = 150.0
) -> AtmosphereState:
    """Return the neutral atmosphere state at ``altitude_km``.

    Parameters
    ----------
    altitude_km:
        Altitude in km, must be in [150.0, 300.0].
    solar_flux_f107:
        Solar radio flux in SFU. Applied as a simple density multiplier
        ``F10.7 / 150`` (engineering approximation; see module docstring).

    Returns
    -------
    AtmosphereState
        The atmosphere state at the given altitude.

    Raises
    ------
    ValueError
        If ``altitude_km`` is outside [150.0, 300.0].
    """
    if not 150.0 <= altitude_km <= 300.0:
        raise ValueError(
            f"altitude_km={altitude_km} outside valid range 150.0-300.0"
        )
    if solar_flux_f107 <= 0:
        raise ValueError(f"solar_flux_f107={solar_flux_f107} must be positive")

    # Bracket the altitude in the anchor table.
    (x0, t0, rho0, f0), (x1, t1, rho1, f1) = _bracket(_ATMOSPHERE_TABLE, altitude_km)

    # Log-linear interpolation of total density and temperature.
    rho = _log_linear(x0, rho0, x1, rho1, altitude_km)
    temperature = t0 + (t1 - t0) * (altitude_km - x0) / (x1 - x0)

    # Linearly interpolated mass fractions, renormalized to sum to 1.0.
    mass_fracs = _interp_mass_fractions(x0, f0, x1, f1, altitude_km)
    mass_frac_sum = sum(mass_fracs)
    mass_fractions = {
        name: mass_fracs[i] / mass_frac_sum for i, name in enumerate(_SPECIES)
    }

    # Number densities from mass density and mass fractions:
    # n_i = (rho * w_i) / (M_i / N_A)
    number_densities: dict[str, float] = {}
    for name, w in mass_fractions.items():
        number_densities[name] = (rho * w) / (_MOLAR_MASS_KG_MOL[name] / N_A)

    # Mean molar mass of the mixture (kg/mol): 1 / M_mean = sum(w_i / M_i).
    inv_mean_molar_mass = sum(
        w / _MOLAR_MASS_KG_MOL[name] for name, w in mass_fractions.items()
    )
    mean_molar_mass = 1.0 / inv_mean_molar_mass

    # Apply F10.7 density scaling to total density and number densities.
    f107_factor = solar_flux_f107 / 150.0
    total_density = rho * f107_factor
    number_densities = {name: n * f107_factor for name, n in number_densities.items()}

    return AtmosphereState(
        altitude_km=altitude_km,
        temperature_k=temperature,
        total_density_kg_m3=total_density,
        number_densities_m3=number_densities,
        mass_fractions=mass_fractions,
        mean_molar_mass_kg_mol=mean_molar_mass,
    )
