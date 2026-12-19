"""End-to-end propulsion chain coupling for nbep-membrane-sim.

Couples the atmosphere, intake, membrane, and discharge modules into a single
simulation that evaluates thrust versus atmospheric drag for a VLEO
air-breathing electric-propulsion concept.

All quantities are in SI units unless noted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from nbep_sim.atmosphere import AtmosphereState, get_atmosphere
from nbep_sim.config import (
    DischargeConfig,
    OrbitConfig,
    SimConfig,
)
from nbep_sim.constants import G_0
from nbep_sim.discharge import DischargeState, compute_discharge
from nbep_sim.intake import IntakeState, compute_intake
from nbep_sim.membrane import MembraneState, compute_membrane


@dataclass(frozen=True)
class PropulsionState:
    """Thrust-versus-drag assessment for the coupled intake/membrane/discharge.

    Parameters
    ----------
    drag_force_n:
        Atmospheric drag force in N (0.5 * rho * v_orb^2 * Cd * A_frontal).
    thrust_n:
        Actual thrust in N (ideal thrust if discharge is feasible, else 0.0).
    ideal_thrust_n:
        Ideal thrust in N (m_dot_perm * Isp * g_0), regardless of feasibility.
    net_force_n:
        Net force in N (thrust_n - drag_force_n).
    thrust_to_drag_ratio:
        Thrust-to-drag ratio, 0.0 if drag is zero.
    is_mission_feasible:
        True if the discharge is feasible and actual thrust meets/exceeds drag.
    """

    drag_force_n: float
    thrust_n: float
    ideal_thrust_n: float
    net_force_n: float
    thrust_to_drag_ratio: float
    is_mission_feasible: bool


@dataclass(frozen=True)
class SimulationResult:
    """Full output of a nbep-membrane-sim run.

    Parameters
    ----------
    config:
        Input configuration.
    atmosphere:
        Atmosphere state at the orbit altitude.
    intake:
        Free-molecular intake state.
    membrane:
        Membrane separation state.
    discharge:
        Discharge breakdown and power state.
    propulsion:
        Thrust-versus-drag propulsion state.
    """

    config: SimConfig
    atmosphere: AtmosphereState
    intake: IntakeState
    membrane: MembraneState
    discharge: DischargeState
    propulsion: PropulsionState

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a JSON-serializable dict."""
        return {
            "config": self.config.model_dump(),
            "atmosphere": asdict(self.atmosphere),
            "intake": asdict(self.intake),
            "membrane": asdict(self.membrane),
            "discharge": asdict(self.discharge),
            "propulsion": asdict(self.propulsion),
        }


def compute_propulsion(
    orbit: OrbitConfig,
    discharge_cfg: DischargeConfig,
    atmo: AtmosphereState,
    intake: IntakeState,
    membrane: MembraneState,
    discharge: DischargeState,
) -> PropulsionState:
    """Compute thrust-versus-drag for the coupled chain.

    Parameters
    ----------
    orbit:
        Orbit configuration (drag coefficient, frontal area).
    discharge_cfg:
        Discharge configuration (specific impulse).
    atmo:
        Atmosphere state (density, orbital velocity context).
    intake:
        Intake state (orbital velocity).
    membrane:
        Membrane state (permeate mass flow).
    discharge:
        Discharge state (feasibility flag).

    Returns
    -------
    PropulsionState
        Thrust-versus-drag assessment.
    """
    v_orb = intake.orbital_velocity_m_s
    rho = atmo.total_density_kg_m3

    drag_force = (
        0.5 * rho * v_orb**2 * orbit.drag_coefficient * orbit.satellite_frontal_area_m2
    )

    m_dot_perm = membrane.total_permeate_mass_flow_kg_s
    exhaust_velocity = discharge_cfg.specific_impulse_s * G_0
    ideal_thrust = m_dot_perm * exhaust_velocity

    thrust = ideal_thrust if discharge.is_discharge_feasible else 0.0
    net_force = thrust - drag_force

    thrust_to_drag = thrust / drag_force if drag_force > 0.0 else 0.0
    is_mission_feasible = (
        discharge.is_discharge_feasible and thrust >= drag_force
    )

    return PropulsionState(
        drag_force_n=drag_force,
        thrust_n=thrust,
        ideal_thrust_n=ideal_thrust,
        net_force_n=net_force,
        thrust_to_drag_ratio=thrust_to_drag,
        is_mission_feasible=is_mission_feasible,
    )


def run_simulation(cfg: SimConfig) -> SimulationResult:
    """Run the full atmosphere -> intake -> membrane -> discharge -> propulsion chain.

    Parameters
    ----------
    cfg:
        Validated simulation configuration.

    Returns
    -------
    SimulationResult
        Complete coupled simulation result.
    """
    atmo = get_atmosphere(cfg.orbit.altitude_km, cfg.orbit.solar_flux_f107)
    intake = compute_intake(cfg.orbit, cfg.intake, atmo)
    membrane_state = compute_membrane(cfg.membrane, intake)
    discharge_state = compute_discharge(
        cfg.discharge, cfg.membrane, membrane_state
    )
    propulsion = compute_propulsion(
        cfg.orbit, cfg.discharge, atmo, intake, membrane_state, discharge_state
    )

    return SimulationResult(
        config=cfg,
        atmosphere=atmo,
        intake=intake,
        membrane=membrane_state,
        discharge=discharge_state,
        propulsion=propulsion,
    )
