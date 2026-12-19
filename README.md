# nbep-membrane-sim

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/RehashVR/nbep-membrane-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/RehashVR/nbep-membrane-sim/actions)

An open-source Python simulator coupling **VLEO residual atmosphere**, **free-molecular intake compression**, **selective CNT membrane separation ($N_2/O_2/O$)**, **Paschen discharge breakdown**, and **thrust-vs.-drag feasibility** for Nitrogen-Breathing Electric Propulsion (NBEP).

## What It Models

Every stage feeds the next from a single YAML configuration:

1. **VLEO Atmosphere (`atmosphere.py`)** — Residual $N_2$, $O_2$, and atomic $O$ densities across 150–300 km with solar flux ($F_{10.7}$) scaling.
2. **Free-Molecular Intake (`intake.py`)** — Orbital velocity, molecular speed ratio, captured mass flow, ram pressure, and ideal compressed feed partial pressures.
3. **CNT Selective Membrane (`membrane.py`)** — Species permeance (GPU → SI), $N_2/O_2$ and $N_2/O$ selectivity, driving pressure, permeate mass conservation, $N_2$ purity, and recovery ratio.
4. **Paschen & Discharge Stage (`discharge.py`)** — Townsend/Paschen breakdown voltage curve for $N_2$, Stoletow minimum, jet power, and electrical power budget.
5. **Propulsion Margin (`propulsion.py`)** — Electrostatic thrust vs. total orbital drag and overall `PASS`/`FAIL` mission feasibility.

## Core Equations

* **Molecular speed ratio:** $S = \dfrac{v_{\text{orb}}}{\sqrt{2 R_u T / M}}$
* **Membrane molar flux:** $J_i = P_i \, \Delta p_i$ (first-order driving pressure with mass-conservation cap at feed flow)
* **Paschen breakdown voltage ($N_2$):**
  $$V_b = \frac{B \, p \, d}{\ln(A \, p \, d) - \ln\!\left[\ln\!\left(1 + \frac{1}{\gamma_{se}}\right)\right]}$$
  Using textbook SI-converted values for $N_2$: $A = 9.0\text{ (m}\cdot\text{Pa)}^{-1}$, $B = 256.5\text{ V/(m}\cdot\text{Pa)}$, $\gamma_{se} = 0.02$.
* **Stoletow minimum:** $(pd)_{\min} = \dfrac{e}{A} \ln\!\left(1 + \dfrac{1}{\gamma_{se}}\right)$, $V_{\min} = B \, (pd)_{\min}$
* **Jet power & thrust:** $P_{\text{jet}} = \tfrac{1}{2} \dot{m} (I_{sp} g_0)^2$, $T = \dot{m} I_{sp} g_0$

## Quickstart

```bash
git clone [https://github.com/RehashVR/nbep-membrane-sim.git](https://github.com/RehashVR/nbep-membrane-sim.git)
cd nbep-membrane-sim
uv sync --dev

# Run the default 200 km VLEO baseline simulation
uv run nbep-sim --config configs/default_vleo.yaml

# Export full results to JSON and summary CSV
uv run nbep-sim --config configs/default_vleo.yaml --json-out result.json --csv-out summary.csv

# Generate parameter sweep figures (saved to outputs/)
uv run python examples/baseline_sweep.py

# Run tests and linter
uv run pytest
uv run ruff check .