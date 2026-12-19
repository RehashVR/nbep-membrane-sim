"""Tests for the VLEO atmosphere model and free-molecular intake module."""

from pathlib import Path

import pytest

from nbep_sim.atmosphere import get_atmosphere, orbital_velocity_m_s
from nbep_sim.config import SimConfig
from nbep_sim.constants import N2
from nbep_sim.intake import compute_intake, molecular_speed_ratio

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_vleo.yaml"


def test_orbital_velocity_at_200km():
    """Circular orbital velocity at 200 km is ~7.78 km/s (±1%)."""
    v = orbital_velocity_m_s(200.0)
    assert 7.70e3 < v < 7.86e3, f"expected ~7.78 km/s, got {v / 1e3:.3f} km/s"


def test_density_decreases_with_altitude():
    """Total density strictly decreases from 150 -> 200 -> 250 -> 300 km."""
    altitudes = [150.0, 200.0, 250.0, 300.0]
    densities = [get_atmosphere(h).total_density_kg_m3 for h in altitudes]
    for i in range(len(densities) - 1):
        assert densities[i] > densities[i + 1], (
            f"density did not decrease: {altitudes[i]} km -> {altitudes[i+1]} km"
        )


def test_mass_fractions_sum_to_one():
    """Mass fractions sum to 1.0 within 1e-9 at all anchor altitudes."""
    for h in (150.0, 200.0, 250.0, 300.0):
        atmo = get_atmosphere(h)
        total = sum(atmo.mass_fractions.values())
        assert abs(total - 1.0) <= 1e-9, f"mass fractions sum to {total} at {h} km"
        assert set(atmo.mass_fractions) == {"N2", "O2", "O"}
        assert set(atmo.number_densities_m3) == {"N2", "O2", "O"}


def test_get_atmosphere_raises_outside_range():
    """get_atmosphere raises ValueError outside 150-300 km."""
    with pytest.raises(ValueError):
        get_atmosphere(149.9)
    with pytest.raises(ValueError):
        get_atmosphere(300.1)


def test_compute_intake_from_default_vleo():
    """Intake from the default VLEO config: positive flows, species sums consistent."""
    cfg = SimConfig.from_yaml(CONFIG_PATH)
    atmo = get_atmosphere(cfg.orbit.altitude_km, cfg.orbit.solar_flux_f107)
    state = compute_intake(cfg.orbit, cfg.intake, atmo)

    # Positive mass flows.
    assert state.incoming_mass_flow_kg_s > 0
    assert state.captured_mass_flow_kg_s > 0

    # Species mass flows sum to captured mass flow.
    species_sum = sum(state.species_mass_flows_kg_s.values())
    assert abs(species_sum - state.captured_mass_flow_kg_s) <= 1e-15

    # Species partial pressures sum to total feed pressure.
    pp_sum = sum(state.species_partial_pressures_pa.values())
    assert abs(pp_sum - state.total_feed_pressure_pa) <= 1e-12

    # Feed pressure equals ram pressure * compression ratio.
    expected_feed = state.ram_pressure_pa * cfg.intake.compression_ratio
    assert abs(state.total_feed_pressure_pa - expected_feed) <= 1e-12

    # Keys present for all species.
    assert set(state.species_mass_flows_kg_s) == {"N2", "O2", "O"}
    assert set(state.species_partial_pressures_pa) == {"N2", "O2", "O"}
    assert set(state.speed_ratios) == {"N2", "O2", "O"}


def test_n2_speed_ratio_hyperthermal_at_200km():
    """N2 speed ratio at 200 km is hyperthermal (S > 5)."""
    atmo = get_atmosphere(200.0)
    v = orbital_velocity_m_s(200.0)
    s = molecular_speed_ratio(v, atmo.temperature_k, N2.molar_mass_kg_mol)
    assert s > 5.0, f"N2 speed ratio {s:.2f} is not hyperthermal (>5)"
