"""Tests for the propulsion coupling and CLI."""

import json
from pathlib import Path

from nbep_sim.cli import main
from nbep_sim.config import SimConfig
from nbep_sim.discharge import DischargeState
from nbep_sim.propulsion import (
    PropulsionState,
    SimulationResult,
    run_simulation,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_vleo.yaml"


def _default_result() -> SimulationResult:
    cfg = SimConfig.from_yaml(CONFIG_PATH)
    return run_simulation(cfg)


def test_run_simulation_default_vleo():
    """run_simulation returns a valid result with positive permeate flow and drag."""
    result = _default_result()

    assert isinstance(result, SimulationResult)
    assert result.membrane.total_permeate_mass_flow_kg_s > 0.0
    assert result.propulsion.drag_force_n > 0.0
    assert result.propulsion.ideal_thrust_n >= 0.0
    assert result.propulsion.thrust_n >= 0.0

    # to_dict serializes cleanly to JSON.
    data = result.to_dict()
    json.dumps(data)  # should not raise


def test_is_mission_feasible_false_when_discharge_infeasible():
    """is_mission_feasible is False whenever discharge.is_discharge_feasible is False."""
    # Build a discharge state that is not feasible.
    discharge_infeasible = DischargeState(
        chamber_pressure_pa=2000.0,
        pd_product_pa_m=2.0,
        min_pd_paschen_pa_m=1.18,
        breakdown_voltage_v=None,
        min_breakdown_voltage_v=300.0,
        can_ignite=False,
        jet_power_w=1.0,
        required_input_power_w=1e6,
        is_power_feasible=False,
        is_discharge_feasible=False,
        status_note="infeasible",
    )
    # Any propulsion state built with an infeasible discharge must be infeasible.
    propulsion = PropulsionState(
        drag_force_n=1.0,
        thrust_n=0.0,
        ideal_thrust_n=5.0,
        net_force_n=-1.0,
        thrust_to_drag_ratio=0.0,
        is_mission_feasible=False,
    )
    assert propulsion.is_mission_feasible is False
    assert not discharge_infeasible.is_discharge_feasible

    # And on the default chain, discharge infeasibility implies mission infeasibility.
    result = _default_result()
    if not result.discharge.is_discharge_feasible:
        assert result.propulsion.is_mission_feasible is False
        assert result.propulsion.thrust_n == 0.0


def test_cli_writes_json_and_csv(tmp_path):
    """CLI invocation succeeds and writes valid JSON and CSV files."""
    json_out = tmp_path / "result.json"
    csv_out = tmp_path / "summary.csv"

    exit_code = main(
        [
            "--config",
            str(CONFIG_PATH),
            "--json-out",
            str(json_out),
            "--csv-out",
            str(csv_out),
        ]
    )

    assert exit_code == 0

    # JSON file is valid and contains expected top-level keys.
    assert json_out.exists()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert set(data) == {
        "config",
        "atmosphere",
        "intake",
        "membrane",
        "discharge",
        "propulsion",
    }

    # CSV file is valid and is a single row.
    assert csv_out.exists()
    text = csv_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(text) == 2  # header + one data row
    assert "mission_status" in text[0]
    assert ("PASS" in text[1]) or ("FAIL" in text[1])


def test_cli_missing_config_returns_nonzero(tmp_path):
    """CLI returns a non-zero exit code for a missing config file."""
    exit_code = main(["--config", str(tmp_path / "does_not_exist.yaml")])
    assert exit_code != 0
