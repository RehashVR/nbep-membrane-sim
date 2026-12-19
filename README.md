# nbep-membrane-sim

Membrane-coupled NBEP (nitrogen-based electric propulsion) intake simulation
for Very Low Earth Orbit (VLEO) satellites.

## Purpose

`nbep-membrane-sim` models an air-breathing electric-propulsion chain for a
VLEO satellite: ram intake of the residual atmosphere, CNT selective-membrane
separation of N2/O2/atomic-O, an N2 discharge stage, and the resulting thrust
versus atmospheric-drag margin.

Day 1 scope (this release):

- SI physical constants and gas-species data (`nbep_sim.constants`)
- Pydantic v2 configuration models with YAML loading (`nbep_sim.config`)
- A baseline 200 km VLEO configuration (`configs/default_vleo.yaml`)

Roadmap: Paschen breakdown modelling, thrust/drag balance, and orbit-lifetime
integration.

## Quickstart (uv)

```bash
# Create the virtual environment and install runtime + dev dependencies
uv sync --dev

# Run the test suite
uv run pytest

# Lint the project
uv run ruff check .
```

## Configuration

Edit `configs/default_vleo.yaml` for the 200 km VLEO baseline and load it in
Python:

```python
from nbep_sim.config import SimConfig

cfg = SimConfig.from_yaml("configs/default_vleo.yaml")
print(cfg.orbit.altitude_km)   # 200.0
print(cfg.membrane.selectivity_n2_o2)  # 40.0
```

Unknown keys, out-of-range values, and missing fields are rejected with
`pydantic.ValidationError` (all models use `ConfigDict(extra="forbid")`).

## License

MIT License
