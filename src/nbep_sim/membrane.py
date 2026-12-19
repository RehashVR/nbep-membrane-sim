"""CNT selective membrane separation module for nbep-membrane-sim.

All quantities are in SI units unless noted.

Design notes
------------
Permeance is expressed in GPU (1 GPU = 1e-6 cm^3(STP)/(cm^2·s·cmHg)) and
converted to SI via GPU_TO_SI = 3.348e-10 mol/(m^2·s·Pa).

The driving pressure model is a first-order engineering approximation:

    delta_p_i = max(p_i_feed - p_permeate * x_i_feed, 0)

i.e. the permeate-side back-pressure on each species is scaled by that
species' feed mole fraction. This is a surrogate pending a full
solution-diffusion / stage-cut model.

Mass conservation is enforced by capping each species' ideal permeate mass
flow at its feed captured mass flow; any clamp sets is_mass_limited = True.
"""

from __future__ import annotations

from dataclasses import dataclass

from nbep_sim.config import MembraneConfig
from nbep_sim.constants import N2, O2, O
from nbep_sim.intake import IntakeState

#: Conversion factor: 1 GPU = 3.348e-10 mol / (m^2 · s · Pa).
#:
#: Derived from 1 GPU = 1e-6 cm^3(STP)/(cm^2·s·cmHg), using molar volume at
#: STP (22.414 L/mol) and the cmHg-to-Pa conversion.
GPU_TO_SI: float = 3.348e-10

_SPECIES = ("N2", "O2", "O")
_MOLAR_MASS_KG_MOL = {
    "N2": N2.molar_mass_kg_mol,
    "O2": O2.molar_mass_kg_mol,
    "O": O.molar_mass_kg_mol,
}


@dataclass(frozen=True)
class MembraneState:
    """Results of the CNT selective-membrane separation.

    Parameters
    ----------
    species_permeance_si:
        Per-species permeance in mol/(m^2·s·Pa), keys ``"N2"``, ``"O2"``, ``"O"``.
    species_driving_pressure_pa:
        Per-species driving pressure delta_p in Pa, keys ``"N2"``, ``"O2"``, ``"O"``.
    species_molar_flux_mol_m2_s:
        Per-species molar flux J_i in mol/(m^2·s), keys ``"N2"``, ``"O2"``, ``"O"``.
    species_permeate_mass_flow_kg_s:
        Per-species permeate mass flow in kg/s, mass-conservation capped at the
        feed captured mass flow, keys ``"N2"``, ``"O2"``, ``"O"``.
    total_permeate_mass_flow_kg_s:
        Total permeate mass flow in kg/s.
    permeate_mole_fractions:
        Per-species permeate mole fractions, keys ``"N2"``, ``"O2"``, ``"O"``.
        Empty dict (all zeros) if total permeate flow is zero.
    permeate_mass_fractions:
        Per-species permeate mass fractions, keys ``"N2"``, ``"O2"``, ``"O"``.
        Empty dict (all zeros) if total permeate flow is zero.
    n2_purity_mole_fraction:
        N2 mole fraction in the permeate, 0.0 if total permeate flow is zero.
    n2_purity_mass_fraction:
        N2 mass fraction in the permeate, 0.0 if total permeate flow is zero.
    n2_recovery_ratio:
        Permeate N2 mass flow / feed captured N2 mass flow, 0.0 if feed N2 is 0.
    pressure_drop_pa:
        Feed-side total pressure minus membrane permeate pressure, floored at 0.
    is_mass_limited:
        True if any species' ideal permeate mass flow was clamped to its feed
        captured mass flow for mass conservation.
    """

    species_permeance_si: dict[str, float]
    species_driving_pressure_pa: dict[str, float]
    species_molar_flux_mol_m2_s: dict[str, float]
    species_permeate_mass_flow_kg_s: dict[str, float]
    total_permeate_mass_flow_kg_s: float
    permeate_mole_fractions: dict[str, float]
    permeate_mass_fractions: dict[str, float]
    n2_purity_mole_fraction: float
    n2_purity_mass_fraction: float
    n2_recovery_ratio: float
    pressure_drop_pa: float
    is_mass_limited: bool


def compute_membrane(
    membrane: MembraneConfig, intake: IntakeState
) -> MembraneState:
    """Compute CNT selective-membrane separation performance.

    Parameters
    ----------
    membrane:
        Membrane configuration (permeance, selectivities, permeate pressure,
        active area).
    intake:
        Intake state providing feed partial pressures and captured mass flows.

    Returns
    -------
    MembraneState
        The membrane separation results.
    """
    # --- Permeances in SI ---------------------------------------------------
    p_n2_si = membrane.n2_permeance_gpu * GPU_TO_SI
    p_o2_si = p_n2_si / membrane.selectivity_n2_o2
    p_o_si = p_n2_si / membrane.selectivity_n2_o
    species_permeance_si = {
        "N2": p_n2_si,
        "O2": p_o2_si,
        "O": p_o_si,
    }

    # --- Feed mole fractions from partial pressures ------------------------
    total_feed_pressure = intake.total_feed_pressure_pa
    if total_feed_pressure > 0:
        feed_mole_fractions = {
            name: intake.species_partial_pressures_pa[name] / total_feed_pressure
            for name in _SPECIES
        }
    else:
        feed_mole_fractions = {name: 0.0 for name in _SPECIES}

    # --- Driving pressure (first-order approximation) ----------------------
    p_permeate = membrane.permeate_pressure_pa
    species_driving_pressure_pa: dict[str, float] = {}
    species_molar_flux_mol_m2_s: dict[str, float] = {}
    species_mass_flow_ideal_kg_s: dict[str, float] = {}
    for name in _SPECIES:
        p_i_feed = intake.species_partial_pressures_pa[name]
        # First-order approximation: permeate back-pressure scaled by feed mole fraction.
        delta_p = max(p_i_feed - p_permeate * feed_mole_fractions[name], 0.0)
        species_driving_pressure_pa[name] = delta_p

        j_i = species_permeance_si[name] * delta_p
        species_molar_flux_mol_m2_s[name] = j_i

        m_dot_ideal_i = j_i * membrane.active_area_m2 * _MOLAR_MASS_KG_MOL[name]
        species_mass_flow_ideal_kg_s[name] = m_dot_ideal_i

    # --- Mass-conservation cap --------------------------------------------
    species_permeate_mass_flow_kg_s: dict[str, float] = {}
    is_mass_limited = False
    for name in _SPECIES:
        feed_cap = intake.species_mass_flows_kg_s[name]
        m_dot_perm_i = min(species_mass_flow_ideal_kg_s[name], feed_cap)
        if m_dot_perm_i < species_mass_flow_ideal_kg_s[name]:
            is_mass_limited = True
        species_permeate_mass_flow_kg_s[name] = max(m_dot_perm_i, 0.0)

    total_permeate_mass_flow = sum(species_permeate_mass_flow_kg_s.values())

    # --- Permeate composition ----------------------------------------------
    if total_permeate_mass_flow > 0:
        permeate_mole_fractions: dict[str, float] = {}
        permeate_mass_fractions: dict[str, float] = {}
        total_moles_perm = sum(
            species_permeate_mass_flow_kg_s[name] / _MOLAR_MASS_KG_MOL[name]
            for name in _SPECIES
        )
        for name in _SPECIES:
            permeate_mole_fractions[name] = (
                species_permeate_mass_flow_kg_s[name] / _MOLAR_MASS_KG_MOL[name]
            ) / total_moles_perm
            permeate_mass_fractions[name] = (
                species_permeate_mass_flow_kg_s[name] / total_permeate_mass_flow
            )
        n2_purity_mole_fraction = permeate_mole_fractions["N2"]
        n2_purity_mass_fraction = permeate_mass_fractions["N2"]
    else:
        permeate_mole_fractions = {name: 0.0 for name in _SPECIES}
        permeate_mass_fractions = {name: 0.0 for name in _SPECIES}
        n2_purity_mole_fraction = 0.0
        n2_purity_mass_fraction = 0.0

    # --- N2 recovery ratio -------------------------------------------------
    feed_n2_mass_flow = intake.species_mass_flows_kg_s["N2"]
    if feed_n2_mass_flow > 0:
        n2_recovery_ratio = (
            species_permeate_mass_flow_kg_s["N2"] / feed_n2_mass_flow
        )
    else:
        n2_recovery_ratio = 0.0

    # --- Pressure drop -----------------------------------------------------
    pressure_drop_pa = max(total_feed_pressure - p_permeate, 0.0)

    return MembraneState(
        species_permeance_si=species_permeance_si,
        species_driving_pressure_pa=species_driving_pressure_pa,
        species_molar_flux_mol_m2_s=species_molar_flux_mol_m2_s,
        species_permeate_mass_flow_kg_s=species_permeate_mass_flow_kg_s,
        total_permeate_mass_flow_kg_s=total_permeate_mass_flow,
        permeate_mole_fractions=permeate_mole_fractions,
        permeate_mass_fractions=permeate_mass_fractions,
        n2_purity_mole_fraction=n2_purity_mole_fraction,
        n2_purity_mass_fraction=n2_purity_mass_fraction,
        n2_recovery_ratio=n2_recovery_ratio,
        pressure_drop_pa=pressure_drop_pa,
        is_mass_limited=is_mass_limited,
    )
