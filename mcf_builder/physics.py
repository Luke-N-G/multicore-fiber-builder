"""Coupled-mode physics: core modes, coupling matrix, supermodes, propagation.

Conventions
-----------
Core amplitudes a(z) obey  da/dz = -i C a,  with C real and symmetric.
With the optional Kerr nonlinearity every core also picks up a phase
proportional to its own power:  da/dz = -i (C a + gamma |a|^2 a),  with |a|^2
in watts and gamma in 1/(W * length unit). gamma > 0 raises the propagation
constant of a core, as a higher index would.

* Topology mode: C holds the couplings typed by the user (arbitrary units);
  the diagonal is zero.
* Geometry mode: every core is a weakly guiding step-index fibre carrying its
  LP01 mode. C_ii = beta_i - mean(beta) and C_ij = kappa_ij, both in 1/m, so
  z is in metres. kappa_ij is the scalar coupled-mode overlap integral, which
  for identical cores reduces to the textbook result
      kappa = sqrt(2*Delta)/a * U^2/V^3 * K0(W d/a) / K1(W)^2
  (see e.g. Snyder & Love, "Optical Waveguide Theory"; Okamoto,
  "Fundamentals of Optical Waveguides").
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .model import Core, FiberDesign, GeometrySettings

LP11_CUTOFF_V = 2.404825557695773  # first zero of J0: above it the core is multimode
# SciPy is imported inside the functions that need it: topology-mode designs never
# do, and the application starts faster.


class Cancelled(Exception):
    """Raised by a progress callback to stop a long calculation."""


# ── Single-core LP01 mode ────────────────────────────────────────────────────


@dataclass(frozen=True)
class CoreMode:
    V: float  # normalised frequency
    U: float  # core parameter
    W: float  # cladding parameter
    beta: float  # propagation constant [1/m]
    n_eff: float  # effective index
    mode_field_radius_um: float  # Marcuse approximation, for display

    @property
    def single_mode(self) -> bool:
        return self.V < LP11_CUTOFF_V


@lru_cache(maxsize=1024)
def lp01_mode(radius_um: float, n_core: float, n_cladding: float, wavelength_um: float):
    """Solve the LP01 eigenvalue equation  U J1(U)/J0(U) = W K1(W)/K0(W)."""
    if n_core <= n_cladding:
        raise ValueError(
            f"n_core ({n_core}) must be larger than n_cladding ({n_cladding}) "
            "for the core to guide."
        )
    if radius_um <= 0 or wavelength_um <= 0:
        raise ValueError("Core radius and wavelength must be positive.")
    from scipy.optimize import brentq
    from scipy.special import j0, j1, k0, k1

    k0_um = 2 * np.pi / wavelength_um
    V = k0_um * radius_um * np.sqrt(n_core**2 - n_cladding**2)

    def mismatch(U):
        W = np.sqrt(V**2 - U**2)
        return U * j1(U) / j0(U) - W * k1(W) / k0(W)

    U = brentq(mismatch, 1e-9 * V, min(V, LP11_CUTOFF_V) * (1 - 1e-12))
    W = np.sqrt(V**2 - U**2)
    b = (W / V) ** 2  # normalised propagation constant
    n_eff = np.sqrt(n_cladding**2 + b * (n_core**2 - n_cladding**2))
    mfr = radius_um * (0.65 + 1.619 / V**1.5 + 2.879 / V**6)
    return CoreMode(
        V=float(V),
        U=float(U),
        W=float(W),
        beta=float(k0_um * n_eff * 1e6),
        n_eff=float(n_eff),
        mode_field_radius_um=float(mfr),
    )


def check_design(design: FiberDesign) -> None:
    """Raise ValueError if geometry mode cannot model this design (e.g. after loading a file)."""
    if design.is_geometry:
        for i, core in enumerate(design.cores):
            try:
                core_mode(core, design.geometry)
            except ValueError as error:
                raise ValueError(f"Core {i}: {error}") from None


def core_mode(core: Core, settings: GeometrySettings) -> CoreMode:
    return lp01_mode(core.radius_um, core.n_core, settings.n_cladding, settings.wavelength_um)


def lp01_profile(mode: CoreMode, radius_um: float, r_um: np.ndarray) -> np.ndarray:
    """LP01 field at distance r from the core centre, normalised to ∫ψ² dA = 1 (in µm²)."""
    from scipy.special import j0, k0, k1

    U, W = mode.U, mode.W
    rho = np.asarray(r_um, dtype=float) / radius_um
    field = np.empty_like(rho)
    inside = rho < 1
    field[inside] = j0(U * rho[inside]) / j0(U)  # each branch only where it applies
    field[~inside] = k0(W * rho[~inside]) / k0(W)
    norm = np.pi * radius_um**2 * (mode.V * k1(W) / (U * k0(W))) ** 2
    return field / np.sqrt(norm)


FIELD_CUTOFF = 1e-4  # relative field level below which a core's field is set to zero


def field_basis(design: FiberDesign, x_um: np.ndarray, y_um: np.ndarray) -> np.ndarray:
    """Each core's normalised LP01 field on the grid (x, y): shape (N, len(y), len(x)).

    A superposition sum_i a_i * basis[i] is the transverse field of the fibre.
    Each field is evaluated only in the square around its core where it is
    above FIELD_CUTOFF of its peak (the evanescent tail decays exponentially).
    """
    x_um, y_um = np.asarray(x_um, float), np.asarray(y_um, float)
    basis = np.zeros((design.n_cores, len(y_um), len(x_um)))
    for i, core in enumerate(design.cores):
        mode = core_mode(core, design.geometry)
        # K0(W r/a) ~ exp(-W r/a): the tail drops below the cutoff after ~ln(1/cutoff)/W radii.
        reach = core.radius_um * (1 + (np.log(1 / FIELD_CUTOFF) + 2) / mode.W)
        xs = slice(*np.searchsorted(x_um, [core.x - reach, core.x + reach]))
        ys = slice(*np.searchsorted(y_um, [core.y - reach, core.y + reach]))
        if xs.start == xs.stop or ys.start == ys.stop:
            continue
        r = np.hypot(x_um[None, xs] - core.x, y_um[ys, None] - core.y)
        basis[i, ys, xs] = lp01_profile(mode, core.radius_um, r)
    return basis


# ── Coupling matrix ──────────────────────────────────────────────────────────


def coupling_matrix(design: FiberDesign) -> np.ndarray:
    if design.is_geometry:
        return geometry_matrix(design.positions(), design.cores, design.geometry)
    return topology_matrix(design.n_cores, design.couplings)


def topology_matrix(n_cores: int, couplings: dict) -> np.ndarray:
    C = np.zeros((n_cores, n_cores))
    for (i, j), k in couplings.items():
        C[i, j] = C[j, i] = k
    return C


def geometry_matrix(positions_um: np.ndarray, cores: list[Core], settings: GeometrySettings):
    """Coupled-mode matrix [1/m] for step-index cores at the given positions [µm]."""
    if not cores:
        return np.zeros((0, 0))
    kappa, beta = coupling_coefficients(positions_um, cores, settings)
    C = np.sqrt(kappa * kappa.T)  # symmetrise so total power is conserved
    np.fill_diagonal(C, beta - beta.mean())
    return C


MAX_DECAY_EXPONENT = 40.0  # pairs whose evanescent overlap is below e^-40 get kappa = 0


def coupling_coefficients(positions_um: np.ndarray, cores: list[Core], settings: GeometrySettings):
    """Return (kappa, beta) in 1/m.

    kappa[i, j] couples core j's mode into core i (not exactly symmetric when
    the cores differ); its diagonal is zero. beta[i] is core i's LP01
    propagation constant.

    The Bessel functions are evaluated once per pair of core types and, for
    the distance-dependent factor, only for pairs close enough to matter.
    """
    from scipy.special import i0e, i1e, j0, j1, k0, k0e, k1

    n = len(cores)
    # Distinct (radius, index) combinations: usually just one.
    kinds, kind_of = np.unique(
        np.array([(c.radius_um, c.n_core) for c in cores], dtype=float), axis=0, return_inverse=True
    )
    kind_of = np.ravel(kind_of)
    modes = [
        lp01_mode(float(r), float(n1), settings.n_cladding, settings.wavelength_um)
        for r, n1 in kinds
    ]
    a = kinds[:, 0] * 1e-6  # m
    n1 = kinds[:, 1]
    U = np.array([m.U for m in modes])
    W = np.array([m.W for m in modes])
    V = np.array([m.V for m in modes])
    beta_kind = np.array([m.beta for m in modes])
    k0_m = 2 * np.pi / (settings.wavelength_um * 1e-6)

    # Per pair of kinds. Row = kind whose index step perturbs the field (i),
    # column = kind of the source mode (j).
    a_i, U_i = a[:, None], U[:, None]
    alpha_i = U_i / a_i
    gamma_j = (W / a)[None, :]
    # Overlap of core j's evanescent field with core i's field over core i
    # (Graf's addition theorem; exponentially scaled Bessel functions keep it
    # finite for large separations).
    radial = (
        (alpha_i * j1(U_i) * i0e(gamma_j * a_i) + gamma_j * j0(U_i) * i1e(gamma_j * a_i))
        * a_i
        / (alpha_i**2 + gamma_j**2)
    )
    norm = np.pi * a**2 * (V * k1(W) / (U * k0(W))) ** 2  # ∫ψ² dA of each mode
    prefactor = k0_m**2 * (n1**2 - settings.n_cladding**2) / (2 * beta_kind)
    factor = (
        prefactor[:, None]
        * 2
        * np.pi
        * radial
        / (j0(U_i) * k0(W)[None, :])
        / np.sqrt(np.outer(norm, norm))
    )

    # Per pair of cores, only where the decay exp(-gamma (d - a)) is not negligible.
    xy = np.asarray(positions_um, float) * 1e-6
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    ki, kj = kind_of[:, None], kind_of[None, :]
    g = (W / a)[kj]  # (1, N) -> broadcast
    exponent = g * (d - a[ki])
    close = exponent < MAX_DECAY_EXPONENT
    np.fill_diagonal(close, False)
    i, j = np.nonzero(close)
    dij = np.maximum(d[i, j], 1e-12)  # coincident cores: avoid log(0); flagged elsewhere
    gj = (W / a)[kind_of[j]]
    decay = k0e(gj * dij) * np.exp(gj * (a[kind_of[i]] - dij))
    kappa = np.zeros((n, n))
    kappa[i, j] = factor[kind_of[i], kind_of[j]] * decay
    return kappa, beta_kind[kind_of]


SPEED_OF_LIGHT = 299_792_458.0  # m/s


def coupling_dispersion(design: FiberDesign) -> np.ndarray:
    """dC/dω in ps/m: how the coupling matrix changes with optical frequency.

    Its off-diagonal part is the coupling-coefficient dispersion, its diagonal
    the group-delay difference between non-identical cores. Zero in topology
    mode, where C has no wavelength dependence. Computed by a central
    difference in wavelength.
    """
    if not design.is_geometry or design.n_cores == 0:
        return np.zeros((design.n_cores, design.n_cores))
    lam = design.geometry.wavelength_um
    step = 1e-4 * lam
    matrices = []
    for wavelength in (lam - step, lam + step):
        settings = replace(design.geometry, wavelength_um=wavelength)
        matrices.append(geometry_matrix(design.positions(), design.cores, settings))
    dC_dlambda = (matrices[1] - matrices[0]) / (2 * step * 1e-6)  # 1/m per m
    dlambda_domega = -((lam * 1e-6) ** 2) / (2 * np.pi * SPEED_OF_LIGHT)  # m per (rad/s)
    return dC_dlambda * dlambda_domega * 1e12  # (1/m) per (rad/ps) = ps/m


def display_pairs(design: FiberDesign, C: np.ndarray) -> list[tuple[int, int, float]]:
    """Couplings worth drawing: all manual ones, or the significant computed ones."""
    if not design.is_geometry:
        return [(i, j, k) for (i, j), k in design.couplings.items()]
    n = len(C)
    if n < 2:
        return []
    iu, ju = np.triu_indices(n, k=1)
    values = C[iu, ju]
    # Overlapping cores give huge, meaningless couplings: leave them out of the scale.
    overlapping = set(overlapping_pairs(design))
    valid = [v for i, j, v in zip(iu, ju, values) if (i, j) not in overlapping]
    reference = max(valid) if valid else values.max()
    keep = values >= design.geometry.display_threshold * reference
    return [(int(i), int(j), float(k)) for i, j, k in zip(iu[keep], ju[keep], values[keep])]


def overlapping_pairs(design: FiberDesign) -> list[tuple[int, int]]:
    """Pairs of cores that touch or overlap (coupled-mode theory is invalid there)."""
    if not design.is_geometry or design.n_cores < 2:
        return []
    xy = design.positions()
    r = np.array([c.radius_um for c in design.cores])
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    iu, ju = np.triu_indices(design.n_cores, k=1)
    hit = d[iu, ju] < r[iu] + r[ju]
    return list(zip(iu[hit].tolist(), ju[hit].tolist()))


# ── Supermodes and propagation ───────────────────────────────────────────────


@dataclass(frozen=True)
class Supermodes:
    betas: np.ndarray  # (N,) eigenvalues of C, largest (fundamental) first
    vectors: np.ndarray  # (N, N) real, column m is supermode m
    degenerate: np.ndarray  # (N,) bool, True if another mode shares the same beta

    def __len__(self) -> int:
        return len(self.betas)


def supermodes(C: np.ndarray) -> Supermodes:
    betas, vectors = np.linalg.eigh(C)
    order = np.argsort(betas)[::-1]
    betas, vectors = betas[order], vectors[:, order]

    # Fix the arbitrary overall sign: largest component positive.
    n = len(betas)
    if n:
        peaks = vectors[np.argmax(np.abs(vectors), axis=0), np.arange(n)]
        vectors = vectors * np.where(peaks < 0, -1.0, 1.0)

    scale = max(np.ptp(betas), np.abs(betas).max(), 1e-300) if n else 1.0
    betas = np.where(np.abs(betas) < 1e-12 * scale, 0.0, betas)  # round-off noise -> 0
    close = np.abs(np.diff(betas)) < 1e-6 * scale
    degenerate = np.zeros(n, dtype=bool)
    degenerate[:-1] |= close
    degenerate[1:] |= close
    return Supermodes(betas, vectors, degenerate)


def propagate(C: np.ndarray, a0: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Core amplitudes a(z) as an (N, len(z)) complex array."""
    betas, vectors = np.linalg.eigh(C)
    coeffs = vectors.T @ np.asarray(a0, dtype=complex)
    return vectors @ (coeffs[:, None] * np.exp(-1j * np.outer(betas, z)))


MAX_NONLINEAR_STEPS = 400_000  # cap on split-step steps for one propagation
KERR_PHASE_PER_STEP = 0.01  # rad
# Bound on the accumulated split-step error estimate. The estimate is a worst
# case (all power in one core, errors adding up coherently); 0.1 gives power
# errors of 1e-6–1e-4 in practice, like the 0.01 rad Kerr phase limit.
SPLITTING_TOLERANCE = 0.1


def kerr_commutator(C: np.ndarray) -> float:
    """max_i ‖[C, [C, P_i]]‖ with P_i the projector on core i (Frobenius norm).

    The split-step error per step is ~ h³ γ|a|² times this. Unlike the
    spread of the supermode β, it ignores detuning between uncoupled cores,
    which commutes with the Kerr step.
    """
    if len(C) < 2:
        return 0.0
    C = C - np.mean(np.diag(C)) * np.eye(len(C))  # the norm is shift-invariant
    C2 = C @ C
    d3 = np.einsum("ij,ji->i", C2, C)  # diagonal of C³
    squared = 2 * np.sum(C2**2, axis=0) + 6 * np.diag(C2) ** 2 - 8 * np.diag(C) * d3
    return float(np.sqrt(max(squared.max(), 0.0)))


def kerr_step_size(C: np.ndarray, gamma: float, power: float, length: float) -> float:
    """Largest split step for Kerr propagation over `length` (inf if linear).

    Each step adds at most KERR_PHASE_PER_STEP of nonlinear phase, and the
    splitting error estimate accumulated over the whole length,
    ~ length h² γP E/12 with E = kerr_commutator(C), stays below
    SPLITTING_TOLERANCE.
    """
    nonlinear = abs(gamma) * power
    if nonlinear <= 0:
        return np.inf
    rate = nonlinear / KERR_PHASE_PER_STEP
    E = kerr_commutator(C)
    if E > 0:
        rate = max(rate, np.sqrt(max(length, 0.0) * nonlinear * E / (12 * SPLITTING_TOLERANCE)))
    return 1.0 / rate


def nonlinear_substeps(
    C: np.ndarray, gamma: float, power: float, dz: float, length: float | None = None
) -> int:
    """Split steps per output sample of spacing dz, for a propagation over `length`.

    `power` is the total power, which bounds every core's |a|².
    """
    step = kerr_step_size(C, gamma, power, dz if length is None else length)
    return max(1, int(np.ceil(dz / step))) if np.isfinite(step) else 1


def propagate_nonlinear(
    C: np.ndarray,
    a0: np.ndarray,
    z: np.ndarray,
    gamma: float,
    substeps: int | None = None,
    progress=None,
) -> np.ndarray:
    """Core amplitudes a(z) with Kerr nonlinearity, as an (N, len(z)) complex array.

    Symmetric split-step method: half a coupling step (exact, via the
    eigenvectors of C), the full nonlinear phase step, another half coupling
    step. Both parts conserve power exactly. `z` must start at 0 and be evenly
    spaced; `substeps` (steps per sample) defaults to nonlinear_substeps().
    `progress(fraction)`, if given, is called regularly and may raise Cancelled.
    """
    a = np.asarray(a0, dtype=complex).copy()
    out = np.empty((len(a), len(z)), dtype=complex)
    out[:, 0] = a
    if len(z) < 2:
        return out
    dz = z[1] - z[0]
    if substeps is None:
        power = float(np.sum(np.abs(a) ** 2))
        substeps = nonlinear_substeps(C, gamma, power, dz, z[-1] - z[0])
    h = dz / substeps

    betas, vectors = np.linalg.eigh(C)

    def coupling_step(length):  # exp(-i C length) as a matrix
        return (vectors * np.exp(-1j * betas * length)) @ vectors.T

    half, full = coupling_step(h / 2), coupling_step(h)
    for k in range(1, len(z)):
        a = half @ a
        for _ in range(substeps - 1):
            a *= np.exp(-1j * gamma * h * np.abs(a) ** 2)
            a = full @ a  # two consecutive half steps merged into one
        a *= np.exp(-1j * gamma * h * np.abs(a) ** 2)
        a = half @ a
        out[:, k] = a
        if progress and k % 16 == 0:
            progress(k / (len(z) - 1))
    return out


def suggested_length(C: np.ndarray) -> float:
    """A propagation length showing a few full power exchanges, rounded nicely."""
    off_diagonal = np.abs(C - np.diag(np.diag(C)))
    kappa = off_diagonal.max() if off_diagonal.size else 0.0
    if kappa <= 0:
        return 1.0
    return nice_number(4 * np.pi / kappa)


def nice_number(x: float) -> float:
    """Round up to 1, 2, 2.5 or 5 times a power of ten."""
    exponent = np.floor(np.log10(x))
    for step in (1, 2, 2.5, 5, 10):
        if step * 10**exponent >= x:
            return float(step * 10**exponent)
    return float(x)
