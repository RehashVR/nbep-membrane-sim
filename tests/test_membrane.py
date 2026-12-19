"""Tests for the CNT selective membrane separation module."""

from pathlib import Path

from nbep_sim.atmosphere import get_atmosphere
from nbep_sim.config import MembraneConfig, SimConfig
from nbep_sim.intake import IntakeState, compute_intake
from nbep_sim.membrane import GPU_TO_SI, compute_membrane

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_vleo.yaml"
_SPECIES = ("N2", "O2", "O")


def _default_intake_state() -> IntakeState:
    """Build an IntakeState from the default VLEO config + atmosphere chain."""
    cfg = SimConfig.from_yaml(CONFIG_PATH)
    atmo = get_atmosphere(cfg.orbit.altitude_km, cfg.orbit.solar_flux_f107)
    return compute_intake(cfg.orbit, cfg.intake, atmo)


def _default_membrane() -> MembraneConfig:
    return MembraneConfig(
        active_area_m2=2.0,
        thickness_um=100.0,
        n2_permeance_gpu=500.0,
        selectivity_n2_o2=40.0,
        selectivity_n2_o=25.0,
        permeate_pressure_pa=2000.0,
    )


def test_gpu_to_si_conversion():
    """GPU_TO_SI is the documented SI conversion factor."""
    assert GPU_TO_SI == 3.348e-10


def test_compute_membrane_default_vleo_chain():
    """End-to-end chain: flows non-negative, fractions sum to 1, mass conserved."""
    intake = _default_intake_state()
    membrane = _default_membrane()
    state = compute_membrane(membrane, intake)

    # Non-negative fluxes and flows.
    for name in _SPECIES:
        assert state.species_molar_flux_mol_m2_s[name] >= 0
        assert state.species_permeate_mass_flow_kg_s[name] >= 0
        assert state.species_driving_pressure_pa[name] >= 0
        assert state.species_permeance_si[name] > 0

    # Mass conservation: permeate cannot exceed captured feed for any species.
    for name in _SPECIES:
        assert state.species_permeate_mass_flow_kg_s[name] <= (
            intake.species_mass_flows_kg_s[name] + 1e-15
        ), f"{name} permeate exceeds captured feed"

    # Total flow consistent.
    assert abs(
        state.total_permeate_mass_flow_kg_s
        - sum(state.species_permeate_mass_flow_kg_s.values())
    ) <= 1e-15

    # Fractions sum to 1 when there is permeate flow.
    if state.total_permeate_mass_flow_kg_s > 0:
        assert abs(sum(state.permeate_mole_fractions.values()) - 1.0) <= 1e-9
        assert abs(sum(state.permeate_mass_fractions.values()) - 1.0) <= 1e-9
        assert set(state.permeate_mole_fractions) == {"N2", "O2", "O"}
        assert set(state.permeate_mass_fractions) == {"N2", "O2", "O"}


def test_selectivity_increases_n2_purity_when_not_mass_limited():
    """Higher N2/O2 and N2/O selectivity increases or preserves N2 purity."""
    # Construct an IntakeState that is deliberately NOT mass-limited: large
    # feed mass-flow caps relative to the small ideal permeate flux.
    intake = IntakeState(
        orbital_velocity_m_s=7780.0,
        speed_ratios={"N2": 10.0, "O2": 12.0, "O": 15.0},
        incoming_mass_flow_kg_s=0.01,
        captured_mass_flow_kg_s=0.0085,
        species_mass_flows_kg_s={
            "N2": 1.0,
            "O2": 1.0,
            "O": 1.0,
        },
        species_partial_pressures_pa={"N2": 8000.0, "O2": 1000.0, "O": 1000.0},
        total_feed_pressure_pa=10000.0,
        ram_pressure_pa=5000.0,
    )

    base = MembraneConfig(
        active_area_m2=1.0,
        thickness_um=100.0,
        n2_permeance_gpu=500.0,
        selectivity_n2_o2=10.0,
        selectivity_n2_o=10.0,
        permeate_pressure_pa=1000.0,
    )
    high_sel = MembraneConfig(
        active_area_m2=1.0,
        thickness_um=100.0,
        n2_permeance_gpu=500.0,
        selectivity_n2_o2=100.0,
        selectivity_n2_o=100.0,
        permeate_pressure_pa=1000.0,
    )

    state_base = compute_membrane(base, intake)
    state_high = compute_membrane(high_sel, intake)

    # Not mass-limited in either case.
    assert not state_base.is_mass_limited
    assert not state_high.is_mass_limited

    # Higher selectivity strictly increases or preserves N2 mole purity.
    assert state_high.n2_purity_mole_fraction >= state_base.n2_purity_mole_fraction


def test_zero_driving_pressure_yields_zero_permeate():
    """permeate_pressure >= total_feed_pressure gives zero flux and zero flow."""
    intake = _default_intake_state()
    membrane = MembraneConfig(
        active_area_m2=2.0,
        thickness_um=100.0,
        n2_permeance_gpu=500.0,
        selectivity_n2_o2=40.0,
        selectivity_n2_o=25.0,
        # Permeate pressure at or above feed total pressure -> no driving pressure.
        permeate_pressure_pa=intake.total_feed_pressure_pa * 1.5,
    )
    state = compute_membrane(membrane, intake)

    for name in _SPECIES:
        assert state.species_driving_pressure_pa[name] == 0.0
        assert state.species_molar_flux_mol_m2_s[name] == 0.0
        assert state.species_permeate_mass_flow_kg_s[name] == 0.0

    assert state.total_permeate_mass_flow_kg_s == 0.0
    assert state.n2_purity_mole_fraction == 0.0
    assert state.n2_purity_mass_fraction == 0.0


def test_n2_recovery_ratio_bounded():
    """n2_recovery_ratio is always within [0.0, 1.0]."""
    intake = _default_intake_state()
    membrane = _default_membrane()
    state = compute_membrane(membrane, intake)
    assert 0.0 <= state.n2_recovery_ratio <= 1.0

    # Edge case: zero feed N2 -> recovery defined as 0.0.
    intake_zero_n2 = IntakeState(
        orbital_velocity_m_s=7780.0,
        speed_ratios={"N2": 10.0, "O2": 12.0, "O": 15.0},
        incoming_mass_flow_kg_s=0.0,
        captured_mass_flow_kg_s=0.0,
        species_mass_flows_kg_s={"N2": 0.0, "O2": 0.01, "O": 0.01},
        species_partial_pressures_pa={"N2": 0.0, "O2": 5000.0, "O": 5000.0},
        total_feed_pressure_pa=10000.0,
        ram_pressure_pa=5000.0,
    )
    state_zero = compute_membrane(membrane, intake_zero_n2)
    assert state_zero.n2_recovery_ratio == 0.0
