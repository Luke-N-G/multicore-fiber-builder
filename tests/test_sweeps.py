import numpy as np
import pytest

from mcf_builder import lattices, physics, sweeps
from mcf_builder.model import DesignMode, FiberDesign


def hex7(pitch=25.0):
    design = FiberDesign()
    design.set_mode(DesignMode.GEOMETRY)
    for x, y in lattices.hexagonal(1, pitch).positions:
        design.add_core(x, y)
    return design


def test_pitch_sweep_coupling_decreases_and_target_is_found():
    design = hex7()
    values = np.linspace(20, 35, 16)
    result = sweeps.sweep(design, "pitch", values)
    assert np.all(np.diff(result.kappa) < 0)
    (pitch,) = sweeps.find_values(design, "pitch", "kappa", 1.0, result)
    trial = design.copy()
    sweeps.apply_value(trial, "pitch", pitch)
    assert trial.nearest_neighbour_distance() == pytest.approx(pitch)
    assert sweeps.strongest_coupling(physics.coupling_matrix(trial)) == pytest.approx(1.0, rel=1e-6)
    assert design.nearest_neighbour_distance() == pytest.approx(25.0)  # original untouched


def test_wavelength_sweep_group_delay_matches_coupling_dispersion():
    design = hex7()
    lam = design.geometry.wavelength_um
    result = sweeps.sweep(design, "wavelength", np.linspace(lam - 0.01, lam + 0.01, 21))
    assert "delay" in sweeps.available_outputs("wavelength")
    assert "delay" not in sweeps.available_outputs("pitch")
    # Longer wavelengths spread the mode more: coupling grows with λ.
    assert result.kappa[-1] > result.kappa[0]
    # Group delays from the sweep agree with the eigenvalues of dC/dω at the centre.
    C, C1 = physics.coupling_matrix(design), physics.coupling_dispersion(design)
    modes = physics.supermodes(C)
    expected = np.sort(np.einsum("im,ij,jm->m", modes.vectors, C1, modes.vectors) * 1e3)
    assert np.sort(result.group_delay[10]) == pytest.approx(expected, rel=2e-3, abs=1e-6)


def test_field_basis_is_normalised():
    design = hex7()
    x = np.linspace(-80, 80, 401)
    basis = physics.field_basis(design, x, x)
    dA = (x[1] - x[0]) ** 2
    assert np.sum(basis[0] ** 2) * dA == pytest.approx(1.0, rel=1e-3)
