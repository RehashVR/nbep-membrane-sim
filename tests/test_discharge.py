"""Tests for the Paschen breakdown and discharge power module."""

import math
from pathlib import Path

from nbep_sim.atmosphere import get_atmosphere
from nbep_sim.config import (
    DischargeConfig,
    MembraneConfig,
    SimConfig,
)
from nbep_sim.constants import N2
from nbep_sim.discharge import (
    compute_discharge,
    paschen_breakdown_voltage,
    paschen_minimum,
)
from nbep_sim.intake import compute_intake
from nbep_sim.membrane import MembraneState, compute_membrane

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_vleo.yaml"
_SPECIES = ("N2", "O2", "O")


def _default_chain():
    """Build (cfg, atmo, intake, membrane, membrane_state) from default YAML."""
    cfg = SimConfig.from_yaml(CONFIG_PATH)
    atmo = get_atmosphere(cfg.orbit.altitude_km, cfg.orbit.solar_flux_f107)
    intake = compute_intake(cfg.orbit, cfg.intake, atmo)
    membrane_state = compute_membrane(cfg.membrane, intake)
    return cfg, atmo, intake, membrane_state


def test_paschen_minimum_positive_realistic():
    """paschen_minimum(N2) returns positive (pd_min, v_min) in realistic range."""
    pd_min, v_min = paschen_minimum(N2)
    assert pd_min > 0
    assert 200.0 < v_min < 400.0, f"v_min={v_min:.1f} V not in realistic 200-400 V range"


def test_breakdown_none_below_asymptote():
    """paschen_breakdown_voltage returns None below the Paschen asymptote."""
    pd_min, _ = paschen_minimum(N2)
    # Asymptote pd_a = ln(1 + 1/gamma) / A
    gamma = N2.gamma_se
    pd_asymptote = math.log(1.0 + 1.0 / gamma) / N2.paschen_a_per_m_pa
    assert pd_asymptote < pd_min, "asymptote should be below the minimum"

    # Pressure*gap below asymptote -> None
    assert paschen_breakdown_voltage(1.0, pd_asymptote * 0.5, N2) is None
    assert paschen_breakdown_voltage(0.0, 0.001, N2) is None
    assert paschen_breakdown_voltage(1000.0, 0.0, N2) is None


def test_breakdown_at_pd_min_equals_v_min():
    """Breakdown voltage at pd_min equals v_min within 1e-6 relative tolerance."""
    pd_min, v_min = paschen_minimum(N2)
    v_at_min = paschen_breakdown_voltage(pd_min, 1.0, N2)
    assert v_at_min is not None
    assert abs(v_at_min - v_min) / v_min <= 1e-6


def test_breakdown_higher_than_v_min_on_both_sides():
    """Breakdown voltage is strictly above v_min on both sides of pd_min."""
    pd_min, v_min = paschen_minimum(N2)

    # Left side: between asymptote and pd_min
    gamma = N2.gamma_se
    pd_asymptote = math.log(1.0 + 1.0 / gamma) / N2.paschen_a_per_m_pa
    pd_left = (pd_asymptote + pd_min) / 2.0
    v_left = paschen_breakdown_voltage(pd_left, 1.0, N2)
    assert v_left is not None
    assert v_left > v_min, f"left side {v_left:.2f} V not > v_min {v_min:.2f} V"

    # Right side: above pd_min
    pd_right = pd_min * 2.0
    v_right = paschen_breakdown_voltage(pd_right, 1.0, N2)
    assert v_right is not None
    assert v_right > v_min, f"right side {v_right:.2f} V not > v_min {v_min:.2f} V"


def test_compute_discharge_end_to_end_default_vleo():
    """End-to-end discharge on default VLEO config: booleans consistent."""
    cfg, _atmo, _intake, membrane_state = _default_chain()
    discharge = DischargeConfig(
        electrode_gap_m=0.001,
        applied_voltage_v=3000.0,
        max_power_w=500.0,
        thruster_efficiency=0.35,
        specific_impulse_s=250.0,
    )
    membrane_cfg = MembraneConfig(
        active_area_m2=2.0,
        thickness_um=100.0,
        n2_permeance_gpu=500.0,
        selectivity_n2_o2=40.0,
        selectivity_n2_o=25.0,
        permeate_pressure_pa=2000.0,
    )
    state = compute_discharge(discharge, membrane_cfg, membrane_state, N2)

    # Non-negative power terms.
    assert state.jet_power_w >= 0.0
    assert state.required_input_power_w >= 0.0
    assert state.pd_product_pa_m >= 0.0

    # Boolean consistency.
    flow_positive = membrane_state.total_permeate_mass_flow_kg_s > 0
    expected_feasible = (
        state.can_ignite and state.is_power_feasible and flow_positive
    )
    assert state.is_discharge_feasible == expected_feasible

    # status_note semantics.
    if state.is_discharge_feasible:
        assert state.status_note == "OK"
    else:
        assert state.status_note != "OK"
        assert len(state.status_note) > 0

    # Fields populated sensibly.
    assert state.chamber_pressure_pa == membrane_cfg.permeate_pressure_pa
    assert state.min_pd_paschen_pa_m > 0
    assert state.min_breakdown_voltage_v > 0


def test_power_infeasible_marks_discharge_infeasible():
    """Tiny max_power_w -> is_power_feasible=False and is_discharge_feasible=False."""
    cfg, _atmo, _intake, _membrane_state = _default_chain()
    discharge = DischargeConfig(
        electrode_gap_m=0.001,
        applied_voltage_v=30000.0,  # high enough to ignite
        max_power_w=1e-9,  # essentially zero power budget
        thruster_efficiency=0.35,
        specific_impulse_s=250.0,
    )
    membrane_cfg = MembraneConfig(
        active_area_m2=2.0,
        thickness_um=100.0,
        n2_permeance_gpu=500.0,
        selectivity_n2_o2=40.0,
        selectivity_n2_o=25.0,
        permeate_pressure_pa=2000.0,
    )
    # Membrane state with positive permeate flow so jet power > 0.
    membrane_state = MembraneState(
        species_permeance_si={"N2": 1.0, "O2": 1.0, "O": 1.0},
        species_driving_pressure_pa={"N2": 1.0, "O2": 1.0, "O": 1.0},
        species_molar_flux_mol_m2_s={"N2": 1.0, "O2": 1.0, "O": 1.0},
        species_permeate_mass_flow_kg_s={"N2": 1e-4, "O2": 1e-5, "O": 1e-5},
        total_permeate_mass_flow_kg_s=1.2e-4,
        permeate_mole_fractions={"N2": 0.8, "O2": 0.1, "O": 0.1},
        permeate_mass_fractions={"N2": 0.8, "O2": 0.1, "O": 0.1},
        n2_purity_mole_fraction=0.8,
        n2_purity_mass_fraction=0.8,
        n2_recovery_ratio=0.5,
        pressure_drop_pa=1000.0,
        is_mass_limited=False,
    )
    state = compute_discharge(discharge, membrane_cfg, membrane_state, N2)

    assert state.jet_power_w > 0.0
    assert state.is_power_feasible is False
    assert state.is_discharge_feasible is False
    assert "power" in state.status_note.lower()
