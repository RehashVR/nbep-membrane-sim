"""Free-molecular intake model for nbep-membrane-sim.

All quantities are in SI units unless noted.

Design notes
------------
The intake model treats the residual atmosphere in the free-molecular regime
appropriate to VLEO. Ram-to-static compression of the captured flow is treated
as ideal (no losses): the feed total pressure is taken as the ram dynamic
pressure times the intake compression ratio. This is a simplifying assumption
that overestimates real feed pressure; a loss factor can be added later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from nbep_sim.atmosphere import AtmosphereState, orbital_velocity_m_s
from nbep_sim.config import IntakeConfig, OrbitConfig
from nbep_sim.constants import N2, O2, R_U, O


@dataclass(frozen=True)
class IntakeState:
    """State of the free-molecular intake at the membrane feed side.

    Parameters
    ----------
    orbital_velocity_m_s:
        Satellite orbital velocity in m/s.
    speed_ratios:
        Per-species molecular speed ratio ``S = v_orb / sqrt(2 R_U T / M)``,
        keys ``"N2"``, ``"O2"``, ``"O"``.
    incoming_mass_flow_kg_s:
        Total mass flow impinging on the intake in kg/s.
    captured_mass_flow_kg_s:
        Captured mass flow after collection efficiency in kg/s.
    species_mass_flows_kg_s:
        Per-species captured mass flow in kg/s, keys ``"N2"``, ``"O2"``, ``"O"``.
    species_partial_pressures_pa:
        Per-species partial pressure at the membrane feed side (after
        compression) in Pa, keys ``"N2"``, ``"O2"``, ``"O"``.
    total_feed_pressure_pa:
        Total feed pressure at the membrane feed side in Pa.
    ram_pressure_pa:
        Dynamic / ram pressure ``0.5 * rho * v_orb^2`` in Pa.
    """

    orbital_velocity_m_s: float
    speed_ratios: dict[str, float]
    incoming_mass_flow_kg_s: float
    captured_mass_flow_kg_s: float
    species_mass_flows_kg_s: dict[str, float]
    species_partial_pressures_pa: dict[str, float]
    total_feed_pressure_pa: float
    ram_pressure_pa: float


def molecular_speed_ratio(
    v_orb_m_s: float, temperature_k: float, molar_mass_kg_mol: float
) -> float:
    """Molecular speed ratio for a species.

    Parameters
    ----------
    v_orb_m_s:
        Orbital velocity in m/s.
    temperature_k:
        Neutral temperature in K.
    molar_mass_kg_mol:
        Species molar mass in kg/mol.

    Returns
    -------
    float
        Speed ratio ``S = v_orb / sqrt(2 * R_U * T / M)``.
    """
    most_probable_speed = math.sqrt(2.0 * R_U * temperature_k / molar_mass_kg_mol)
    return v_orb_m_s / most_probable_speed


def compute_intake(
    orbit: OrbitConfig, intake: IntakeConfig, atmo: AtmosphereState
) -> IntakeState:
    """Compute the free-molecular intake state.

    Parameters
    ----------
    orbit:
        Orbit configuration.
    intake:
        Intake configuration.
    atmo:
        Atmosphere state at the orbit altitude.

    Returns
    -------
    IntakeState
        The intake state at the membrane feed side.
    """
    v_orb = orbital_velocity_m_s(orbit.altitude_km)
    rho = atmo.total_density_kg_m3

    # Incoming and captured mass flow.
    m_dot_in = rho * v_orb * intake.capture_area_m2
    m_dot_cap = m_dot_in * intake.collection_efficiency

    # Per-species captured mass flow using mass fractions.
    species_mass_flows = {
        name: m_dot_cap * w for name, w in atmo.mass_fractions.items()
    }

    # Ram / dynamic pressure.
    ram_pressure = 0.5 * rho * v_orb**2

    # Compressed feed total pressure (ideal ram-to-static compression).
    total_feed_pressure = ram_pressure * intake.compression_ratio

    # Per-species feed partial pressure from mole fractions of number density.
    total_number_density = sum(atmo.number_densities_m3.values())
    mole_fractions = {
        name: n / total_number_density
        for name, n in atmo.number_densities_m3.items()
    }
    species_partial_pressures = {
        name: total_feed_pressure * x for name, x in mole_fractions.items()
    }

    # Per-species speed ratios.
    _molar_mass = {
        "N2": N2.molar_mass_kg_mol,
        "O2": O2.molar_mass_kg_mol,
        "O": O.molar_mass_kg_mol,
    }
    speed_ratios = {
        name: molecular_speed_ratio(v_orb, atmo.temperature_k, _molar_mass[name])
        for name in ("N2", "O2", "O")
    }

    return IntakeState(
        orbital_velocity_m_s=v_orb,
        speed_ratios=speed_ratios,
        incoming_mass_flow_kg_s=m_dot_in,
        captured_mass_flow_kg_s=m_dot_cap,
        species_mass_flows_kg_s=species_mass_flows,
        species_partial_pressures_pa=species_partial_pressures,
        total_feed_pressure_pa=total_feed_pressure,
        ram_pressure_pa=ram_pressure,
    )
