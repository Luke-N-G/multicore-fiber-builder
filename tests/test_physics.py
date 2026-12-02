import numpy as np
import pytest
from scipy import integrate
from scipy.special import j0, j1, k0, k1

from mcf_builder import lattices, physics
from mcf_builder.model import Core, DesignMode, FiberDesign, GeometrySettings

SETTINGS = GeometrySettings()


def two_cores(d_um, core_b=None):
    cores = [Core(0, 0), core_b or Core(d_um, 0)]
    cores[1].x = d_um
    return physics.geometry_matrix(np.array([[0, 0], [d_um, 0]]), cores, SETTINGS)


def test_lp01_solves_eigenvalue_equation():
    mode = physics.lp01_mode(4.5, 1.45, 1.444, 1.55)
    U, W = mode.U, mode.W
    assert U * j1(U) / j0(U) == pytest.approx(W * k1(W) / k0(W), rel=1e-9)
    assert 1.444 < mode.n_eff < 1.45
    assert mode.single_mode


def test_non_guiding_core_is_rejected():
    with pytest.raises(ValueError):
        physics.lp01_mode(4.5, 1.44, 1.444, 1.55)


def test_identical_cores_match_textbook_formula():
    d = 25.0
    mode = physics.lp01_mode(4.5, 1.45, 1.444, 1.55)
    a = 4.5e-6
    delta = (1.45**2 - 1.444**2) / (2 * 1.45**2)
    textbook = (
        np.sqrt(2 * delta) / a * mode.U**2 / mode.V**3 * k0(mode.W * d / 4.5) / k1(mode.W) ** 2
    )
    C = two_cores(d)
    # Textbook uses beta ≈ k0*n_core; we use the exact beta, so allow n_eff/n_core.
    assert C[0, 1] == pytest.approx(textbook, rel=5e-3)
    assert C[0, 0] == C[1, 1] == 0


def mode_field(mode, a):
    """LP01 field of a core of radius a (µm) as a function of radius (µm)."""

    def psi(r):
        if r < a:
            return j0(mode.U * r / a) / j0(mode.U)
        return k0(mode.W * r / a) / k0(mode.W)

    return psi


def test_dissimilar_cores_against_numerical_integration():
    """Closed-form coupling for different cores vs brute-force overlap integrals."""
    a1, a2, d = 4.0, 5.0, 20.0  # µm
    cores = [Core(0, 0, a1, 1.451), Core(d, 0, a2, 1.449)]
    kappa, beta = physics.coupling_coefficients(np.array([[0, 0], [d, 0]]), cores, SETTINGS)
    m1, m2 = (physics.core_mode(c, SETTINGS) for c in cores)
    psi1, psi2 = mode_field(m1, a1), mode_field(m2, a2)

    def norm(psi, a):
        inner = integrate.quad(lambda r: psi(r) ** 2 * r, 0, a)[0]
        outer = integrate.quad(lambda r: psi(r) ** 2 * r, a, np.inf)[0]
        return 2 * np.pi * (inner + outer) * 1e-12  # m²

    def integrand(theta, r):  # psi1 * psi2 over core 1, core 2 centred at x = d
        return psi1(r) * psi2(np.hypot(r * np.cos(theta) - d, r * np.sin(theta))) * r

    overlap = integrate.dblquad(integrand, 0, a1, 0, 2 * np.pi, epsabs=1e-15)[0] * 1e-12
    k0_m = 2 * np.pi / 1.55e-6
    expected = (
        k0_m**2
        * (1.451**2 - 1.444**2)
        / (2 * beta[0])
        * overlap
        / np.sqrt(norm(psi1, a1) * norm(psi2, a2))
    )
    assert kappa[0, 1] == pytest.approx(expected, rel=1e-6)
    assert kappa[0, 1] != pytest.approx(kappa[1, 0], rel=1e-3)  # asymmetric before symmetrising


def test_coupling_decays_with_distance_and_matrix_is_symmetric():
    lat = lattices.hexagonal(2, 25.0)
    cores = [Core(x, y, 4.5 + 0.1 * (i % 3), 1.45) for i, (x, y) in enumerate(lat.positions)]
    C = physics.geometry_matrix(lat.positions, cores, SETTINGS)
    assert np.allclose(C, C.T)
    assert two_cores(20)[0, 1] > two_cores(25)[0, 1] > two_cores(30)[0, 1] > 0
    assert np.ptp(np.diag(C)) > 0  # different radii -> beta mismatch on the diagonal


def test_supermodes_sorted_orthonormal_and_degenerate():
    lat = lattices.hexagonal(1, 1.0)
    design = FiberDesign()
    for x, y in lat.positions:
        design.add_core(x, y)
    for i, j in lat.edges:
        design.set_coupling(i, j, 1.0)
    modes = physics.supermodes(physics.coupling_matrix(design))
    assert np.all(np.diff(modes.betas) <= 0)
    assert np.allclose(modes.vectors.T @ modes.vectors, np.eye(7))
    assert modes.betas[0] == pytest.approx(1 + np.sqrt(7))  # in-phase fundamental
    assert modes.degenerate.sum() == 4  # two degenerate pairs


def test_two_core_power_exchange():
    C = np.array([[0.0, 2.0], [2.0, 0.0]])
    z = np.linspace(0, 3, 301)
    a = physics.propagate(C, np.array([1.0, 0.0]), z)
    power = np.abs(a) ** 2
    assert np.allclose(power[0], np.cos(2 * z) ** 2)
    assert np.allclose(power.sum(axis=0), 1)


def test_display_pairs_and_overlap_detection():
    design = FiberDesign()
    design.set_mode(DesignMode.GEOMETRY)
    for x in (0.0, 25.0, 50.0, 125.0):
        design.add_core(x, 0)
    C = physics.coupling_matrix(design)
    pairs = {(i, j) for i, j, _ in physics.display_pairs(design, C)}
    assert pairs == {(0, 1), (1, 2)}
    assert physics.overlapping_pairs(design) == []
    design.add_core(130.0, 0)
    assert physics.overlapping_pairs(design) == [(3, 4)]


def test_nice_number_and_length():
    assert physics.nice_number(3.3) == 5
    assert physics.nice_number(0.012) == 0.02
    assert physics.suggested_length(np.array([[0, 1.0], [1.0, 0]])) == 20


def test_overlapping_pair_does_not_hide_other_couplings():
    design = FiberDesign()
    design.set_mode(DesignMode.GEOMETRY)
    for x in (0.0, 25.0, 50.0, 53.0):  # cores 2 and 3 overlap
        design.add_core(x, 0)
    pairs = {(i, j) for i, j, _ in physics.display_pairs(design, physics.coupling_matrix(design))}
    assert {(0, 1), (1, 2), (2, 3)} <= pairs


def test_check_design_reports_non_guiding_core():
    design = FiberDesign()
    design.set_mode(DesignMode.GEOMETRY)
    design.add_core(0, 0)
    design.cores[0].n_core = 1.40
    with pytest.raises(ValueError, match="Core 0"):
        physics.check_design(design)


def test_nonlinear_single_core_self_phase():
    z = np.linspace(0, 5, 51)
    a = physics.propagate_nonlinear(np.zeros((1, 1)), np.array([2.0]), z, gamma=0.3)
    assert np.allclose(np.abs(a[0]) ** 2, 4.0)
    assert np.allclose(a[0], 2.0 * np.exp(-1j * 0.3 * 4.0 * z))


def test_nonlinear_matches_linear_when_gamma_is_zero():
    lat = lattices.hexagonal(1, 1.0)
    C = physics.topology_matrix(7, {e: 1.0 for e in lat.edges})
    a0 = np.zeros(7, dtype=complex)
    a0[1] = 1
    z = np.linspace(0, 4, 41)
    assert np.allclose(
        physics.propagate_nonlinear(C, a0, z, 0.0, substeps=1), physics.propagate(C, a0, z)
    )


@pytest.mark.parametrize("ratio", [0.5, 2.0])
def test_nonlinear_coupler_matches_jensen_solution(ratio):
    """Two-core Kerr coupler: P1 = P/2 (1 + cn(2kz | m)), m = (P/Pc)^2, Pc = 4k/gamma."""
    from scipy.special import ellipj

    kappa, gamma = 1.0, 1.0
    power = ratio * 4 * kappa / gamma
    C = np.array([[0.0, kappa], [kappa, 0.0]])
    z = np.linspace(0, 6, 121)
    a = physics.propagate_nonlinear(C, np.array([np.sqrt(power), 0]), z, gamma)
    p = np.abs(a) ** 2
    assert np.allclose(p.sum(axis=0), power)  # power is conserved
    m = ratio**2
    if m < 1:
        cn = ellipj(2 * kappa * z, m)[1]
    else:  # cn(u | m) for m > 1 equals dn(u sqrt(m) | 1/m)
        cn = ellipj(2 * kappa * z * np.sqrt(m), 1 / m)[2]
    assert np.allclose(p[0], power / 2 * (1 + cn), atol=2e-3 * power)
    if ratio > 1:
        assert p[0].min() > power / 2  # above critical power the light stays put
