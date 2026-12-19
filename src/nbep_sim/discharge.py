"""Paschen breakdown and discharge power module for nbep-membrane-sim.

All quantities are in SI units unless noted.

Design notes
------------
The Paschen curve used here is the standard Townsend form:

    V_bd = B * p * d / (ln(A * p * d) - ln(ln(1 + 1 / gamma_se)))

with N2 constants converted from textbook values
A = 12 (cm·Torr)^-1, B = 342 V/(cm·Torr) (Lieberman & Lichtenberg / Raizer)
using 1 cm·Torr = 1.33322 m·Pa, giving A = 9.0 (m·Pa)^-1 and
B = 256.5 V/(m·Pa).

Below the Paschen asymptote (pd <= ln(1 + 1/gamma_se)/A) the denominator is
non-positive and breakdown is forbidden: paschen_breakdown_voltage returns
None. The Stoletow minimum occurs at pd_min = (e/A) * ln(1 + 1/gamma_se)
where the denominator equals 1, so v_min = B * pd_min.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from nbep_sim.config import DischargeConfig, MembraneConfig
from nbep_sim.constants import G_0, N2, GasSpecies
from nbep_sim.membrane import MembraneState


@dataclass(frozen=True)
class DischargeState:
    """Results of the Paschen breakdown / discharge power evaluation.

    Parameters
    ----------
    chamber_pressure_pa:
        Discharge chamber pressure in Pa (taken as the membrane permeate
        pressure).
    pd_product_pa_m:
        Pressure-distance product p*d in Pa·m.
    min_pd_paschen_pa_m:
        Stoletow minimum pd product in Pa·m (below this, breakdown is
        forbidden / to the left of the Paschen minimum).
    breakdown_voltage_v:
        Paschen breakdown voltage in V, or None if pd is at/below the
        Paschen asymptote where breakdown is forbidden.
    min_breakdown_voltage_v:
        Stoletow minimum breakdown voltage in V.
    can_ignite:
        True if breakdown_voltage_v is not None and applied voltage meets or
        exceeds it.
    jet_power_w:
        Jet kinetic power 0.5 * m_dot_perm * (Isp * g_0)^2 in W.
    required_input_power_w:
        Required electrical input power jet_power / thruster_efficiency in W.
    is_power_feasible:
        True if required_input_power_w <= max_power_w.
    is_discharge_feasible:
        True if can_ignite and is_power_feasible and permeate flow > 0.
    status_note:
        Short human-readable reason if infeasible, else "OK".
    """

    chamber_pressure_pa: float
    pd_product_pa_m: float
    min_pd_paschen_pa_m: float
    breakdown_voltage_v: float | None
    min_breakdown_voltage_v: float
    can_ignite: bool
    jet_power_w: float
    required_input_power_w: float
    is_power_feasible: bool
    is_discharge_feasible: bool
    status_note: str


def paschen_breakdown_voltage(
    pressure_pa: float, gap_m: float, species: GasSpecies = N2
) -> float | None:
    """Paschen breakdown voltage for a species at pressure*gap.

    Parameters
    ----------
    pressure_pa:
        Pressure in Pa.
    gap_m:
        Electrode gap in m.
    species:
        Gas species providing A, B, and gamma_se (defaults to N2).

    Returns
    -------
    float | None
        Breakdown voltage in V, or None if pd <= 0 or the denominator is
        non-positive (at/below the Paschen asymptote, breakdown forbidden).
    """
    pd = pressure_pa * gap_m
    if pd <= 0:
        return None

    a = species.paschen_a_per_m_pa
    b = species.paschen_b_v_per_m_pa
    gamma = species.gamma_se

    c = math.log(math.log(1.0 + 1.0 / gamma))
    denom = math.log(a * pd) - c
    if denom <= 0:
        return None

    return (b * pd) / denom


def paschen_minimum(species: GasSpecies = N2) -> tuple[float, float]:
    """Analytical Stoletow minimum of the Paschen curve.

    Parameters
    ----------
    species:
        Gas species providing A, B, and gamma_se (defaults to N2).

    Returns
    -------
    tuple[float, float]
        (pd_min in Pa·m, v_min in V). At pd_min the Paschen denominator
        equals 1, so v_min = B * pd_min.
    """
    a = species.paschen_a_per_m_pa
    b = species.paschen_b_v_per_m_pa
    gamma = species.gamma_se

    pd_min = (math.e / a) * math.log(1.0 + 1.0 / gamma)
    v_min = b * pd_min
    return pd_min, v_min


def compute_discharge(
    discharge: DischargeConfig,
    membrane_cfg: MembraneConfig,
    membrane_state: MembraneState,
    species: GasSpecies = N2,
) -> DischargeState:
    """Evaluate Paschen breakdown feasibility and discharge power.

    Parameters
    ----------
    discharge:
        Discharge configuration (gap, voltage, max power, efficiency, Isp).
    membrane_cfg:
        Membrane configuration (provides chamber/permeate pressure).
    membrane_state:
        Membrane state (provides total permeate mass flow).
    species:
        Discharge gas species (defaults to N2).

    Returns
    -------
    DischargeState
        Breakdown and power feasibility assessment.
    """
    chamber_pressure = membrane_cfg.permeate_pressure_pa
    pd = chamber_pressure * discharge.electrode_gap_m

    breakdown_voltage = paschen_breakdown_voltage(
        chamber_pressure, discharge.electrode_gap_m, species
    )
    pd_min, v_min = paschen_minimum(species)

    m_dot_perm = membrane_state.total_permeate_mass_flow_kg_s
    exhaust_velocity = discharge.specific_impulse_s * G_0
    jet_power = 0.5 * m_dot_perm * exhaust_velocity**2
    required_input_power = jet_power / discharge.thruster_efficiency

    reasons: list[str] = []
    can_ignite = (
        breakdown_voltage is not None
        and discharge.applied_voltage_v >= breakdown_voltage
    )
    if breakdown_voltage is None:
        reasons.append("below Paschen asymptote: breakdown forbidden")
    elif discharge.applied_voltage_v < breakdown_voltage:
        reasons.append(
            f"applied voltage {discharge.applied_voltage_v:.1f} V below "
            f"breakdown {breakdown_voltage:.1f} V"
        )

    is_power_feasible = required_input_power <= discharge.max_power_w
    if not is_power_feasible:
        reasons.append(
            f"required power {required_input_power:.1f} W exceeds "
            f"max {discharge.max_power_w:.1f} W"
        )

    flow_positive = m_dot_perm > 0.0
    is_discharge_feasible = can_ignite and is_power_feasible and flow_positive
    if not flow_positive:
        reasons.append("zero permeate mass flow")

    status_note = "OK" if is_discharge_feasible else "; ".join(reasons)

    return DischargeState(
        chamber_pressure_pa=chamber_pressure,
        pd_product_pa_m=pd,
        min_pd_paschen_pa_m=pd_min,
        breakdown_voltage_v=breakdown_voltage,
        min_breakdown_voltage_v=v_min,
        can_ignite=can_ignite,
        jet_power_w=jet_power,
        required_input_power_w=required_input_power,
        is_power_feasible=is_power_feasible,
        is_discharge_feasible=is_discharge_feasible,
        status_note=status_note,
    )
