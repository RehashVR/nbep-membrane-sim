"""Pydantic v2 configuration models for nbep-membrane-sim.

Every model uses ``ConfigDict(extra="forbid")`` so that unknown keys are
rejected at load time. All fields carry SI units documented in their
descriptions; numeric bounds use ``Field(gt=0)`` / ``Field(ge=..., le=...)``
as appropriate.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class OrbitConfig(BaseModel):
    """Orbital and atmospheric-drag parameters for a VLEO satellite.

    SI units unless noted.
    """

    model_config = ConfigDict(extra="forbid")

    altitude_km: float = Field(
        ..., ge=150, le=300, description="Orbit altitude in km (VLEO band, 150-300 km)."
    )
    inclination_deg: float = Field(
        ..., ge=0, le=180, description="Orbit inclination in degrees."
    )
    solar_flux_f107: float = Field(
        ..., gt=0, description="Solar radio flux F10.7 in sfu."
    )
    drag_coefficient: float = Field(
        ..., gt=0, description="Dimensionless drag coefficient."
    )
    satellite_frontal_area_m2: float = Field(
        ..., gt=0, description="Satellite frontal area in m^2."
    )
    dry_mass_kg: float = Field(
        ..., gt=0, description="Satellite dry mass in kg."
    )


class IntakeConfig(BaseModel):
    """Atmospheric intake parameters.

    SI units unless noted.
    """

    model_config = ConfigDict(extra="forbid")

    capture_area_m2: float = Field(
        ..., gt=0, description="Intake capture area in m^2."
    )
    collection_efficiency: float = Field(
        ..., gt=0, le=1, description="Fraction of captured gas collected, (0, 1]."
    )
    compression_ratio: float = Field(
        ..., gt=0, description="Intake compression ratio (dimensionless, >1 typical)."
    )


class MembraneConfig(BaseModel):
    """CNT selective membrane parameters.

    Permeance is expressed in GPU (1 GPU = 1e-6 cm^3(STP)/(cm^2·s·cmHg)).
    SI units unless noted.
    """

    model_config = ConfigDict(extra="forbid")

    active_area_m2: float = Field(
        ..., gt=0, description="Membrane active area in m^2."
    )
    thickness_um: float = Field(
        ..., gt=0, description="Membrane thickness in micrometers."
    )
    n2_permeance_gpu: float = Field(
        ..., gt=0, description="N2 permeance in GPU."
    )
    selectivity_n2_o2: float = Field(
        ..., gt=0, description="N2/O2 selectivity (dimensionless)."
    )
    selectivity_n2_o: float = Field(
        ..., gt=0, description="N2/atomic-O selectivity (dimensionless)."
    )
    permeate_pressure_pa: float = Field(
        ..., gt=0, description="Permeate-side pressure in Pa."
    )


class DischargeConfig(BaseModel):
    """N2 discharge / thruster parameters.

    SI units unless noted.
    """

    model_config = ConfigDict(extra="forbid")

    electrode_gap_m: float = Field(
        ..., gt=0, description="Electrode gap in m."
    )
    applied_voltage_v: float = Field(
        ..., gt=0, description="Applied voltage in V."
    )
    max_power_w: float = Field(
        ..., gt=0, description="Maximum discharge power in W."
    )
    thruster_efficiency: float = Field(
        ..., gt=0, le=1, description="Thruster efficiency, (0, 1]."
    )
    specific_impulse_s: float = Field(
        ..., gt=0, description="Specific impulse in s."
    )


class SimConfig(BaseModel):
    """Top-level simulation configuration.

    Wraps orbit, intake, membrane, and discharge sub-configs.
    """

    model_config = ConfigDict(extra="forbid")

    orbit: OrbitConfig
    intake: IntakeConfig
    membrane: MembraneConfig
    discharge: DischargeConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimConfig":
        """Load a :class:`SimConfig` from a YAML file.

        Parameters
        ----------
        path:
            Path to the YAML configuration file.

        Returns
        -------
        SimConfig
            Validated configuration.

        Raises
        ------
        pydantic.ValidationError
            If the YAML contents fail validation (unknown keys, out-of-range
            values, or missing required fields).
        """
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)
