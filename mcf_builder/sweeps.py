"""Parameter sweeps of a geometry-mode design (no GUI code).

Sweep one parameter of the design (wavelength, pitch, core radius, core or
cladding index), recompute the coupling matrix at each value, and derive the
strongest coupling, the coupling length, the supermode propagation constants
and, for wavelength sweeps, the supermode group delays.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import physics
from .model import FiberDesign

SPEED_OF_LIGHT_UM_PER_PS = 299.792458


@dataclass(frozen=True)
class Parameter:
    label: str
    unit: str


PARAMETERS = {
    "wavelength": Parameter("Wavelength", "µm"),
    "pitch": Parameter("Core pitch", "µm"),
    "radius": Parameter("Core radius (all cores)", "µm"),
    "n_core": Parameter("Core index (all cores)", ""),
    "n_cladding": Parameter("Cladding index", ""),
}

OUTPUTS = {
    "kappa": "Strongest coupling κ (1/m)",
    "length": "Coupling length π/(2κ) (m)",
    "betas": "Supermode β − mean β (1/m)",
    "delay": "Supermode group delay (ps/km)",
}
SCALAR_OUTPUTS = ("kappa", "length")  # outputs a target value can be searched for


def available_outputs(parameter: str) -> list[str]:
    """Group delays need a derivative with respect to frequency, so only for λ sweeps."""
    return [k for k in OUTPUTS if k != "delay" or parameter == "wavelength"]


def current_value(design: FiberDesign, parameter: str) -> float:
    g = design.geometry
    if parameter == "wavelength":
        return g.wavelength_um
    if parameter == "pitch":
        return design.nearest_neighbour_distance() or g.default_pitch_um
    if parameter == "radius":
        return float(np.mean([c.radius_um for c in design.cores]))
    if parameter == "n_core":
        return float(np.mean([c.n_core for c in design.cores]))
    if parameter == "n_cladding":
        return g.n_cladding
    raise ValueError(f"Unknown sweep parameter {parameter!r}")


def apply_value(design: FiberDesign, parameter: str, value: float) -> None:
    """Change `design` in place so that `parameter` equals `value`.

    Pitch scales all positions about their centre; radius and core index are
    set for every core.
    """
    g = design.geometry
    if parameter == "wavelength":
        g.wavelength_um = value
    elif parameter == "pitch":
        centre = design.positions().mean(axis=0)
        scale = value / current_value(design, "pitch")
        for core in design.cores:
            core.x = centre[0] + (core.x - centre[0]) * scale
            core.y = centre[1] + (core.y - centre[1]) * scale
    elif parameter == "radius":
        for core in design.cores:
            core.radius_um = value
    elif parameter == "n_core":
        for core in design.cores:
            core.n_core = value
    elif parameter == "n_cladding":
        g.n_cladding = value
    else:
        raise ValueError(f"Unknown sweep parameter {parameter!r}")


def matrix_at(design: FiberDesign, parameter: str, value: float) -> np.ndarray:
    """Coupling matrix with `parameter` set to `value` (the design is not changed)."""
    positions, cores, settings = design.positions(), design.cores, design.geometry
    if parameter == "wavelength":
        settings = replace(settings, wavelength_um=value)
    elif parameter == "n_cladding":
        settings = replace(settings, n_cladding=value)
    elif parameter == "pitch":
        centre = positions.mean(axis=0)
        positions = centre + (positions - centre) * (value / current_value(design, "pitch"))
    elif parameter == "radius":
        cores = [replace(c, radius_um=value) for c in cores]
    elif parameter == "n_core":
        cores = [replace(c, n_core=value) for c in cores]
    else:
        raise ValueError(f"Unknown sweep parameter {parameter!r}")
    return physics.geometry_matrix(positions, cores, settings)


def strongest_coupling(C: np.ndarray) -> float:
    return float(np.abs(C - np.diag(np.diag(C))).max()) if len(C) > 1 else 0.0


@dataclass(frozen=True)
class SweepResult:
    parameter: str
    values: np.ndarray  # (n,)
    kappa: np.ndarray  # (n,) strongest coupling, 1/m
    betas: np.ndarray  # (n, N) supermode β − mean β, 1/m, largest first

    @property
    def coupling_length(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.pi / (2 * self.kappa)

    @property
    def group_delay(self) -> np.ndarray:
        """(n, N) supermode group delays relative to the mean core, in ps/km (λ sweeps).

        τ = dβ/dω; the delay common to all cores (material and waveguide
        dispersion of a single core) is not included, so differences between
        supermodes are the differential mode delay.
        """
        omega = 2 * np.pi * SPEED_OF_LIGHT_UM_PER_PS / self.values  # rad/ps
        return np.gradient(self.betas, omega, axis=0) * 1e3  # ps/m -> ps/km

    def output(self, key: str) -> np.ndarray:
        return {
            "kappa": self.kappa,
            "length": self.coupling_length,
            "betas": self.betas,
            "delay": self.group_delay if self.parameter == "wavelength" else None,
        }[key]


def sweep(design: FiberDesign, parameter: str, values: np.ndarray, progress=None) -> SweepResult:
    """Raises ValueError if a value makes a core non-guiding.

    `progress(fraction)`, if given, is called after each value and may raise
    physics.Cancelled.
    """
    kappa, betas = [], []
    for k, value in enumerate(values):
        C = matrix_at(design, parameter, value)
        kappa.append(strongest_coupling(C))
        betas.append(np.linalg.eigvalsh(C)[::-1])  # largest first, as physics.supermodes
        if progress:
            progress((k + 1) / len(values))
    return SweepResult(parameter, np.asarray(values, float), np.array(kappa), np.array(betas))


def find_values(
    design: FiberDesign, parameter: str, output: str, target: float, result: SweepResult
) -> list[float]:
    """Parameter values inside the swept range where a scalar output equals `target`."""
    from scipy.optimize import brentq

    def mismatch(value):
        C = matrix_at(design, parameter, value)
        kappa = strongest_coupling(C)
        return (kappa if output == "kappa" else np.pi / (2 * kappa)) - target

    curve = result.output(output) - target
    solutions = []
    for k in np.flatnonzero(np.sign(curve[:-1]) * np.sign(curve[1:]) < 0):
        solutions.append(float(brentq(mismatch, result.values[k], result.values[k + 1])))
    return solutions
