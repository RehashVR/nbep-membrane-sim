"""Tests for nbep_sim configuration loading and gas-species constants."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nbep_sim.config import SimConfig
from nbep_sim.constants import N2, O2, O

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_vleo.yaml"

_BASE_CONFIG = {
    "orbit": {
        "altitude_km": 200.0,
        "inclination_deg": 51.6,
        "solar_flux_f107": 120.0,
        "drag_coefficient": 2.2,
        "satellite_frontal_area_m2": 4.0,
        "dry_mass_kg": 120.0,
    },
    "intake": {
        "capture_area_m2": 0.5,
        "collection_efficiency": 0.85,
        "compression_ratio": 4.0,
    },
    "membrane": {
        "active_area_m2": 2.0,
        "thickness_um": 100.0,
        "n2_permeance_gpu": 500.0,
        "selectivity_n2_o2": 40.0,
        "selectivity_n2_o": 25.0,
        "permeate_pressure_pa": 2000.0,
    },
    "discharge": {
        "electrode_gap_m": 0.001,
        "applied_voltage_v": 3000.0,
        "max_power_w": 500.0,
        "thruster_efficiency": 0.35,
        "specific_impulse_s": 250.0,
    },
}


def test_default_vleo_yaml_loads():
    """The bundled VLEO baseline YAML loads cleanly via SimConfig.from_yaml."""
    cfg = SimConfig.from_yaml(CONFIG_PATH)
    assert cfg.orbit.altitude_km == 200.0
    assert cfg.orbit.inclination_deg == 51.6
    assert cfg.membrane.selectivity_n2_o2 == 40.0
    assert cfg.discharge.thruster_efficiency == 0.35


def test_negative_and_zero_values_fail():
    """Non-positive values for strictly-positive fields raise ValidationError."""
    # dry_mass_kg = 0 must fail
    bad = dict(_BASE_CONFIG)
    bad["orbit"] = dict(_BASE_CONFIG["orbit"], dry_mass_kg=0.0)
    with pytest.raises(ValidationError):
        SimConfig.model_validate(bad)

    # altitude below the 150 km VLEO floor must fail
    bad = dict(_BASE_CONFIG)
    bad["orbit"] = dict(_BASE_CONFIG["orbit"], altitude_km=100.0)
    with pytest.raises(ValidationError):
        SimConfig.model_validate(bad)

    # collection_efficiency above 1 must fail ((0, 1] bound)
    bad = dict(_BASE_CONFIG)
    bad["intake"] = dict(_BASE_CONFIG["intake"], collection_efficiency=1.5)
    with pytest.raises(ValidationError):
        SimConfig.model_validate(bad)


def test_extra_unknown_keys_fail():
    """Unknown (extra) keys are rejected by ConfigDict(extra='forbid')."""
    bad = dict(_BASE_CONFIG)
    bad["orbit"] = dict(_BASE_CONFIG["orbit"], bogus_key=123)
    with pytest.raises(ValidationError):
        SimConfig.model_validate(bad)


def test_n2_molar_mass_physically_sane():
    """N2 molar mass is physically sane (~0.028 kg/mol)."""
    assert 0.027 < N2.molar_mass_kg_mol < 0.029
    assert N2.molar_mass_kg_mol > 0


def test_gas_species_are_distinct_and_sane():
    """Pre-defined gas species are distinct and have sane constants."""
    assert N2.name == "N2"
    assert O2.name == "O2"
    assert O.name == "O"

    # Distinct molar masses
    assert N2.molar_mass_kg_mol != O2.molar_mass_kg_mol
    assert O2.molar_mass_kg_mol != O.molar_mass_kg_mol

    # Atomic O is lighter than N2/O2
    assert O.molar_mass_kg_mol < N2.molar_mass_kg_mol < O2.molar_mass_kg_mol

    # Positive ionization energies and diameters
    for species in (N2, O2, O):
        assert species.molar_mass_kg_mol > 0
        assert species.molecular_diameter_m > 0
        assert species.ionization_energy_ev > 0
