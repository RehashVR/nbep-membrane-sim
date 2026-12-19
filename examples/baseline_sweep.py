"""Baseline parameter sweep for nbep-membrane-sim research-paper figures.

Generates three publication-style PNG plots into ``outputs/``:

* ``outputs/altitude_sweep.png`` — drag vs. ideal thrust and feed pressure /
  captured mass flow across the 150–300 km VLEO altitude band.
* ``outputs/selectivity_sweep.png`` — N2 permeate purity and recovery vs.
  N2/O2 selectivity.
* ``outputs/paschen_curve.png`` — N2 Paschen breakdown curve with the Stoletow
  minimum and the Paschen asymptote marked, plus an annotation that the 200 km
  default baseline sits far left of the asymptote.

Uses the non-interactive ``Agg`` backend so it runs headless in CI.
"""

from __future__ import annotations

import math
from pathlib import Path

# Non-interactive backend for headless/CI environments.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nbep_sim.config import SimConfig
from nbep_sim.constants import N2
from nbep_sim.discharge import paschen_breakdown_voltage, paschen_minimum
from nbep_sim.propulsion import run_simulation

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_vleo.yaml"
OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"


def _logspace(start: float, stop: float, num: int) -> list[float]:
    """Pure-Python log-spaced values from ``start`` to ``stop`` (inclusive)."""
    return [start * (stop / start) ** (i / (num - 1)) for i in range(num)]


def _run_with_altitude(base_cfg: SimConfig, altitude_km: float):
    cfg = base_cfg.model_copy(
        update={"orbit": base_cfg.orbit.model_copy(update={"altitude_km": altitude_km})}
    )
    return run_simulation(cfg)


def _run_with_selectivity(base_cfg: SimConfig, selectivity_n2_o2: float):
    cfg = base_cfg.model_copy(
        update={
            "membrane": base_cfg.membrane.model_copy(
                update={"selectivity_n2_o2": selectivity_n2_o2}
            )
        }
    )
    return run_simulation(cfg)


def plot_altitude_sweep(base_cfg: SimConfig) -> None:
    """Drag vs. ideal thrust and feed pressure/captured flow vs. altitude."""
    altitudes = _logspace(150.0, 300.0, 50)

    drag_n: list[float] = []
    thrust_n: list[float] = []
    feed_pa: list[float] = []
    captured_kg_s: list[float] = []

    for h in altitudes:
        result = _run_with_altitude(base_cfg, h)
        drag_n.append(result.propulsion.drag_force_n)
        thrust_n.append(result.propulsion.ideal_thrust_n)
        feed_pa.append(result.intake.total_feed_pressure_pa)
        captured_kg_s.append(result.intake.captured_mass_flow_kg_s)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(7, 6), constrained_layout=True
    )

    ax_top.set_yscale("log")
    ax_top.plot(altitudes, drag_n, label="Drag force", color="#1f77b4")
    ax_top.plot(altitudes, thrust_n, label="Ideal thrust", color="#d62728")
    ax_top.set_ylabel("Force [N]")
    ax_top.set_title("Drag vs. ideal thrust vs. altitude (200 km VLEO baseline)")
    ax_top.legend()
    ax_top.grid(True, which="both", alpha=0.3)

    ax_bot.set_yscale("log")
    ax_bot.set_xlabel("Altitude [km]")
    ax_bot.plot(altitudes, feed_pa, label="Compressed feed pressure", color="#2ca02c")
    ax_bot.set_ylabel("Pressure [Pa]", color="#2ca02c")
    ax_bot.tick_params(axis="y", labelcolor="#2ca02c")

    ax_bot2 = ax_bot.twinx()
    ax_bot2.plot(
        altitudes, captured_kg_s, label="Captured mass flow", color="#9467bd"
    )
    ax_bot2.set_ylabel("Mass flow [kg/s]", color="#9467bd")
    ax_bot2.tick_params(axis="y", labelcolor="#9467bd")
    ax_bot.grid(True, which="both", alpha=0.3)

    fig.savefig(OUTPUTS_DIR / "altitude_sweep.png", dpi=150)
    plt.close(fig)


def plot_selectivity_sweep(base_cfg: SimConfig) -> None:
    """N2 purity and recovery vs. N2/O2 selectivity (log-spaced 1–100)."""
    selectivities = _logspace(1.0, 100.0, 40)

    purity_pct: list[float] = []
    recovery_pct: list[float] = []

    for s in selectivities:
        result = _run_with_selectivity(base_cfg, s)
        purity_pct.append(result.membrane.n2_purity_mole_fraction * 100.0)
        recovery_pct.append(result.membrane.n2_recovery_ratio * 100.0)

    fig, (ax_pur, ax_rec) = plt.subplots(
        1, 2, figsize=(8.5, 3.6), constrained_layout=True, sharex=True
    )

    for ax in (ax_pur, ax_rec):
        ax.set_xscale("log")
        ax.set_xlabel("N2/O2 selectivity [-]")
        ax.grid(True, which="both", alpha=0.3)

    ax_pur.plot(selectivities, purity_pct, color="#1f77b4")
    ax_pur.set_ylabel("N2 permeate purity [mol %]")
    ax_pur.set_title("N2 purity vs. selectivity")

    ax_rec.plot(selectivities, recovery_pct, color="#d62728")
    ax_rec.set_ylabel("N2 recovery ratio [%]")
    ax_rec.set_title("N2 recovery vs. selectivity")

    fig.suptitle("CNT membrane selectivity sweep (200 km VLEO baseline)")
    fig.savefig(OUTPUTS_DIR / "selectivity_sweep.png", dpi=150)
    plt.close(fig)


def plot_paschen_curve(base_cfg: SimConfig) -> None:
    """N2 Paschen breakdown curve with Stoletow minimum and asymptote marked."""
    pd_min, v_min = paschen_minimum(N2)
    gamma = N2.gamma_se
    a = N2.paschen_a_per_m_pa
    pd_asymptote = math.log(1.0 + 1.0 / gamma) / a

    # Log-spaced pd from just above the asymptote to 100 Pa·m.
    pd_start = pd_asymptote * 1.01
    pd_stop = 100.0
    pd_vals = _logspace(pd_start, pd_stop, 200)

    v_vals: list[float] = []
    for pd in pd_vals:
        v = paschen_breakdown_voltage(pd, 1.0, N2)  # gap = 1 m -> pd = pressure
        v_vals.append(v if v is not None else float("nan"))

    # Baseline 200 km pd: permeate pressure (chamber) * electrode gap.
    baseline_pd = base_cfg.membrane.permeate_pressure_pa * base_cfg.discharge.electrode_gap_m

    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)

    ax.set_xscale("log")
    ax.plot(pd_vals, v_vals, color="#1f77b4", label="N2 Paschen curve")
    ax.axvline(pd_asymptote, color="#7f7f7f", linestyle="--", label="Paschen asymptote")
    ax.scatter([pd_min], [v_min], color="#d62728", zorder=5, label="Stoletow minimum")
    ax.annotate(
        f"Stoletow min\n({pd_min:.2f} Pa·m, {v_min:.0f} V)",
        (pd_min, v_min),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=8,
        color="#d62728",
    )
    ax.annotate(
        f"200 km baseline pd\n= {baseline_pd:.1e} Pa·m\n(far left of asymptote)",
        (baseline_pd, v_min),
        textcoords="offset points",
        xytext=(8, -40),
        fontsize=8,
        color="#9467bd",
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=0.8),
    )

    ax.set_xlabel("Pressure-distance product pd [Pa·m]")
    ax.set_ylabel("Breakdown voltage [V]")
    ax.set_title("N2 Paschen breakdown curve (Lieberman & Lichtenberg / Raizer constants)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    fig.savefig(OUTPUTS_DIR / "paschen_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = SimConfig.from_yaml(CONFIG_PATH)

    plot_altitude_sweep(base_cfg)
    plot_selectivity_sweep(base_cfg)
    plot_paschen_curve(base_cfg)

    print(f"Wrote 3 sweep figures to {OUTPUTS_DIR}/")


if __name__ == "__main__":
    main()
