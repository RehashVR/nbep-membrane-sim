"""Command-line interface for nbep-membrane-sim.

Usage
-----
    nbep-sim --config configs/default_vleo.yaml --json-out result.json --csv-out summary.csv

Prints a concise engineering summary to stdout and optionally writes a full
JSON result and a single-row flat CSV summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from nbep_sim.config import SimConfig
from nbep_sim.propulsion import run_simulation


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nbep-sim",
        description="Simulate membrane-coupled NBEP intake propulsion for VLEO satellites.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default="configs/default_vleo.yaml",
        help="Path to YAML configuration file (default: configs/default_vleo.yaml).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write the full SimulationResult as formatted JSON.",
    )
    parser.add_argument(
        "--csv-out",
        default=None,
        help="Optional path to write a single-row flat summary CSV.",
    )
    return parser


def _format_summary(result) -> str:
    """Build a concise engineering summary string."""
    a = result.atmosphere
    i = result.intake
    m = result.membrane
    d = result.discharge
    p = result.propulsion

    bv = d.breakdown_voltage_v
    bv_str = f"{bv:.1f} V" if bv is not None else "None (below asymptote)"

    lines = [
        "nbep-membrane-sim — engineering summary",
        "=" * 45,
        f"Orbit altitude        : {result.config.orbit.altitude_km:.1f} km",
        f"Orbital velocity      : {i.orbital_velocity_m_s/1e3:.3f} km/s",
        f"Atmospheric density   : {a.total_density_kg_m3:.3e} kg/m^3",
        "",
        f"Captured mass flow    : {i.captured_mass_flow_kg_s:.3e} kg/s",
        f"Compressed feed press : {i.total_feed_pressure_pa:.3e} Pa",
        "",
        f"Permeate mass flow    : {m.total_permeate_mass_flow_kg_s:.3e} kg/s",
        f"N2 purity (mol %)     : {m.n2_purity_mole_fraction*100:.2f} %",
        f"N2 recovery ratio     : {m.n2_recovery_ratio:.4f}",
        f"Pressure drop         : {m.pressure_drop_pa:.3e} Pa",
        f"Mass-limited          : {m.is_mass_limited}",
        "",
        f"Chamber pd product    : {d.pd_product_pa_m:.3e} Pa·m",
        f"Breakdown voltage     : {bv_str}",
        f"Applied voltage       : {result.config.discharge.applied_voltage_v:.1f} V",
        f"Power required        : {d.required_input_power_w:.3e} W",
        f"Power max             : {result.config.discharge.max_power_w:.1f} W",
        f"Ignition possible     : {d.can_ignite}",
        f"Power feasible        : {d.is_power_feasible}",
        "",
        f"Drag force            : {p.drag_force_n:.3e} N",
        f"Thrust (actual)       : {p.thrust_n:.3e} N",
        f"Thrust (ideal)        : {p.ideal_thrust_n:.3e} N",
        f"Net force             : {p.net_force_n:.3e} N",
        f"Thrust-to-drag ratio  : {p.thrust_to_drag_ratio:.4f}",
        "",
        f"Mission feasibility   : {'PASS' if p.is_mission_feasible else 'FAIL'}",
    ]
    return "\n".join(lines)


def _flat_summary(result) -> dict[str, object]:
    """Flatten the result into a single-row summary dict for CSV output."""
    a = result.atmosphere
    i = result.intake
    m = result.membrane
    d = result.discharge
    p = result.propulsion
    cfg = result.config

    bv = d.breakdown_voltage_v
    return {
        "altitude_km": cfg.orbit.altitude_km,
        "inclination_deg": cfg.orbit.inclination_deg,
        "solar_flux_f107": cfg.orbit.solar_flux_f107,
        "orbital_velocity_m_s": i.orbital_velocity_m_s,
        "density_kg_m3": a.total_density_kg_m3,
        "captured_mass_flow_kg_s": i.captured_mass_flow_kg_s,
        "feed_pressure_pa": i.total_feed_pressure_pa,
        "permeate_mass_flow_kg_s": m.total_permeate_mass_flow_kg_s,
        "n2_purity_mole_fraction": m.n2_purity_mole_fraction,
        "n2_recovery_ratio": m.n2_recovery_ratio,
        "pressure_drop_pa": m.pressure_drop_pa,
        "is_mass_limited": m.is_mass_limited,
        "pd_product_pa_m": d.pd_product_pa_m,
        "breakdown_voltage_v": bv if bv is not None else "",
        "applied_voltage_v": cfg.discharge.applied_voltage_v,
        "required_input_power_w": d.required_input_power_w,
        "max_power_w": cfg.discharge.max_power_w,
        "can_ignite": d.can_ignite,
        "is_power_feasible": d.is_power_feasible,
        "is_discharge_feasible": d.is_discharge_feasible,
        "drag_force_n": p.drag_force_n,
        "thrust_n": p.thrust_n,
        "ideal_thrust_n": p.ideal_thrust_n,
        "net_force_n": p.net_force_n,
        "thrust_to_drag_ratio": p.thrust_to_drag_ratio,
        "is_mission_feasible": p.is_mission_feasible,
        "mission_status": "PASS" if p.is_mission_feasible else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code (0 on success)."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = SimConfig.from_yaml(args.config)
    except FileNotFoundError as exc:
        print(f"Error: config file not found: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001  (surface validation errors to the user)
        print(f"Error: failed to load config: {exc}", file=sys.stderr)
        return 2

    result = run_simulation(cfg)

    print(_format_summary(result))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON result to {out_path}")

    if args.csv_out:
        out_path = Path(args.csv_out)
        flat = _flat_summary(result)
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(flat.keys()))
            writer.writeheader()
            writer.writerow(flat)
        print(f"Wrote CSV summary to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
