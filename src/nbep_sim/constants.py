"""SI physical constants and gas-species data for nbep-membrane-sim.

All values are in SI units unless noted otherwise. Sources are cited inline
where a value is taken from a reference; values marked ``PLACEHOLDER`` are
nominal estimates that must be verified against a primary source before use
in any flight or analysis work.

Constants
---------
The SI defining constants (``k_B``, ``N_A``, ``q_e``) are exact by definition
of the SI (post-2019). ``R_U`` is derived from ``k_B`` and ``N_A``.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Universal SI constants --------------------------------------------------

#: Boltzmann constant, J/K (exact by SI definition)
K_B: float = 1.380649e-23

#: Universal gas constant, J/(mol·K) (= k_B * N_A)
R_U: float = 8.31446261815324

#: Avogadro's number, mol^-1 (exact by SI definition)
N_A: float = 6.02214076e23

#: Standard gravity, m/s^2 (exact by definition)
G_0: float = 9.80665

#: Earth equatorial radius, m (approx.; IERS mean value ~6378137 m)
R_E: float = 6.3781e6

#: Earth gravitational parameter GM_E, m^3/s^2
MU_E: float = 3.986004418e14

#: Elementary charge, C (exact by SI definition)
Q_E: float = 1.602176634e-19


@dataclass(frozen=True)
class GasSpecies:
    """Physical data for a single gas species.

    Parameters
    ----------
    name:
        Species identifier (e.g. ``"N2"``).
    molar_mass_kg_mol:
        Molar mass in kg/mol.
    molecular_diameter_m:
        Kinetic molecular diameter in m.
    ionization_energy_ev:
        First ionization energy in eV.
    paschen_a_per_m_pa:
        Paschen ``A`` coefficient in (Pa·m)^-1. PLACEHOLDER for N2/O2/O —
        verify against a primary Paschen-breakdown source before use.
    paschen_b_v_per_m_pa:
        Paschen ``B`` coefficient in V/(Pa·m). PLACEHOLDER — verify source.
    gamma_se:
        Secondary electron emission coefficient (dimensionless). PLACEHOLDER
        — strongly electrode/material dependent; verify source.
    """

    name: str
    molar_mass_kg_mol: float
    molecular_diameter_m: float
    ionization_energy_ev: float
    paschen_a_per_m_pa: float
    paschen_b_v_per_m_pa: float
    gamma_se: float


# --- Pre-defined gas species -------------------------------------------------

#: Molecular nitrogen (N2).
#:
#: Molar mass: 28.014 g/mol (NIST). Kinetic diameter ~3.7 Å.
#: Ionization energy: 15.58 eV (NIST ASD).
#: paschen_a / paschen_b / gamma_se are PLACEHOLDER values for N2 and must be
#: sourced from a Paschen-breakdown reference before any breakdown calculation.
N2 = GasSpecies(
    name="N2",
    molar_mass_kg_mol=0.028014,
    molecular_diameter_m=3.7e-10,
    ionization_energy_ev=15.58,
    # Paschen breakdown constants for N2, converted from textbook values
    # A = 12 (cm·Torr)^-1 and B = 342 V/(cm·Torr) (Lieberman & Lichtenberg /
    # Raizer). Using 1 cm·Torr = 1.33322 m·Pa:
    #   A_SI = 12 / 1.33322 = 9.0 (m·Pa)^-1
    #   B_SI = 342 / 1.33322 = 256.5 V/(m·Pa)
    # Source: Lieberman & Lichtenberg, "Principles of Plasma Discharges and
    # Materials Processing"; Raizer, "Gas Discharge Physics".
    paschen_a_per_m_pa=9.0,
    paschen_b_v_per_m_pa=256.5,
    gamma_se=0.02,  # Typical secondary electron emission yield for metal
    # electrodes (range ~0.01–0.05).
)

#: Molecular oxygen (O2).
#:
#: Molar mass: 31.998 g/mol. Ionization energy: 12.07 eV.
#: paschen_a / paschen_b / gamma_se are PLACEHOLDER — verify source.
O2 = GasSpecies(
    name="O2",
    molar_mass_kg_mol=0.031998,
    molecular_diameter_m=3.46e-10,
    ionization_energy_ev=12.07,
    paschen_a_per_m_pa=0.0,  # PLACEHOLDER: Paschen A for O2 — verify source
    paschen_b_v_per_m_pa=0.0,  # PLACEHOLDER: Paschen B for O2 — verify source
    gamma_se=0.0,  # PLACEHOLDER: O2 secondary emission coefficient — verify source
)

#: Atomic oxygen (O), dominant VLEO species above ~200 km.
#:
#: Molar mass: 15.999 g/mol. Ionization energy: 13.62 eV.
#: paschen_a / paschen_b / gamma_se are PLACEHOLDER — verify source.
O = GasSpecies(  # noqa: E741  (atomic oxygen's chemical symbol is intentionally "O")
    name="O",
    molar_mass_kg_mol=0.015999,
    molecular_diameter_m=2.99e-10,
    ionization_energy_ev=13.62,
    paschen_a_per_m_pa=0.0,  # PLACEHOLDER: Paschen A for atomic O — verify source
    paschen_b_v_per_m_pa=0.0,  # PLACEHOLDER: Paschen B for atomic O — verify source
    gamma_se=0.0,  # PLACEHOLDER: atomic-O secondary emission coefficient — verify source
)
