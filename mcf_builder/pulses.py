"""Pulse propagation in coupled cores (coupled nonlinear Schrödinger equations).

Each core carries an envelope a_i(z, T), with T the time in a frame moving at
the mean group velocity and |a|² in watts. With ã = FFT of a over T (NumPy's
convention) and Ω the angular frequency offset, the equations are

    dã/dz = -i M(Ω) ã  -  i γ FFT(|a|² a),     M(Ω) = C + C1 Ω + (β2/2) Ω² I

in the same sign convention as physics.py (fields vary as exp(-i β z)):
  C   coupling matrix at the carrier frequency
  C1  dC/dω: coupling dispersion and group-delay differences between cores
  β2  group-velocity dispersion, the same in every core
  γ   Kerr coefficient

β2 < 0 is anomalous dispersion: with γ > 0 it supports solitons (tested).
Units: T in ps, Ω in rad/ps, C in 1/z-unit, C1 in ps/z-unit, β2 in ps²/z-unit.

Solver: symmetric split-step Fourier method. The linear step exp(-i M h) is
itself split as exp(-i C1 Ω h/2) · exp(-i (C + β2/2 Ω²) h) · exp(-i C1 Ω h/2);
each factor is diagonal in a fixed basis (the eigenvectors of C1 and of C), so
a step costs two FFTs and a few N×N matrix products, with no per-frequency
matrices. The factors commute when C1 is proportional to C (identical cores),
and the step size keeps the splitting error small otherwise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import physics

PULSE_SHAPES = ("Gaussian", "sech")
# Intensity FWHM in units of the shape's T0.
FWHM_PER_T0 = {"Gaussian": 2 * np.sqrt(np.log(2)), "sech": 2 * np.log(1 + np.sqrt(2))}
MAX_PULSE_STEPS = 200_000  # cap on split steps for one propagation


def envelope(shape: str, fwhm_ps: float, t_ps: np.ndarray) -> np.ndarray:
    """Field envelope with peak 1 and the given intensity FWHM."""
    t0 = fwhm_ps / FWHM_PER_T0[shape]
    if shape == "Gaussian":
        return np.exp(-(t_ps**2) / (2 * t0**2))
    return 1 / np.cosh(t_ps / t0)


def auto_time_grid(
    fwhm_ps: float, beta2: float, length: float, C1: np.ndarray
) -> tuple[float, int]:
    """A time window (ps) and sample count wide enough for the pulse to spread.

    Accounts for dispersive broadening and for the spread of group delays
    between supermodes (from C1). Sample counts are powers of two.
    """
    t0 = fwhm_ps / FWHM_PER_T0["Gaussian"]
    broadening = np.hypot(1.0, length * abs(beta2) / t0**2)
    delays = np.linalg.eigvalsh(C1) if C1.size else np.zeros(1)
    walk_off = length * np.ptp(delays)
    window = max(16 * fwhm_ps * broadening, 16 * fwhm_ps + 3 * walk_off)
    samples = 2 ** int(np.ceil(np.log2(window / (t0 / 10))))
    return float(window), int(np.clip(samples, 256, 8192))


def time_axis(window_ps: float, samples: int) -> np.ndarray:
    return (np.arange(samples) - samples // 2) * (window_ps / samples)


def spectral_width(a: np.ndarray, omega: np.ndarray) -> float:
    """Largest |Ω| holding spectral power above 1e-6 of the peak (rad/ps)."""
    spectrum = np.sum(np.abs(np.fft.fft(a, axis=1)) ** 2, axis=0)
    significant = spectrum > 1e-6 * spectrum.max() if spectrum.any() else spectrum > 0
    return float(np.abs(omega[significant]).max()) if significant.any() else 0.0


DISPERSIVE_PHASE_PER_STEP = 0.05  # rad, for the split of the dispersion-induced coupling


def step_size(
    C: np.ndarray, gamma: float, peak_power: float, length: float, dispersive_rate: float = 0.0
) -> float:
    """Largest split step for a propagation over `length` (inf if one step is exact).

    Kerr: as physics.kerr_step_size. `dispersive_rate` (rad per z-unit) is the
    phase rate of the dispersion-induced coupling between supermodes at the
    edge of the pulse spectrum (see _LinearStep); each step keeps it below
    DISPERSIVE_PHASE_PER_STEP.
    """
    step = physics.kerr_step_size(C, gamma, peak_power, length)
    if dispersive_rate > 0:
        step = min(step, DISPERSIVE_PHASE_PER_STEP / dispersive_rate)
    return step


@dataclass(frozen=True)
class PulseResult:
    power: np.ndarray  # (len(z), N, len(t)) float32, |a|² in W
    coherence: np.ndarray  # (len(z), N, N) complex, R_ij = ∫ a_i a_j* dT in pJ
    steps: int = 0  # split steps taken
    capped: bool = False  # True if MAX_PULSE_STEPS limited the accuracy

    @property
    def energy(self) -> np.ndarray:
        """(N, len(z)) pulse energy in each core, pJ (the diagonal of the coherence)."""
        return np.real(np.diagonal(self.coherence, axis1=1, axis2=2)).T


class _LinearStep:
    """exp(-i M(Ω) h) applied to spectra.

    In the supermode basis V of C, M = Λ + D Ω + R Ω + (β2/2) Ω², with D the
    diagonal of Vᵀ C1 V (each supermode's group delay) and R the rest (the
    dispersion-induced coupling between supermodes). Everything but R is
    diagonal there and exact; R is applied in its own eigenbasis Q,
    symmetrically split around the rest. Without R (identical cores, or no
    coupling dispersion) a step of any length is exact.
    """

    def __init__(self, C, C1, beta2, omega):
        self.lam, self.V = np.linalg.eigh(C)
        C1s = self.V.T @ C1 @ self.V
        self.delay = np.diag(C1s).copy()
        R = C1s - np.diag(self.delay)
        self.omega, self.beta2 = omega, beta2
        self.exact = bool(np.abs(R).max() <= 1e-12 * max(np.abs(C1s).max(), 1e-300))
        if not self.exact:
            self.tau, self.Q = np.linalg.eigh(R)
            self.G = self.V @ self.Q  # R's eigenbasis expressed in the core basis
        self._phases: dict[float, tuple] = {}
        self.P1 = self.P2 = None

    @property
    def coupling_spread(self) -> float:
        """Spread of R's eigenvalues (ps/z-unit): sets the step size with dispersion."""
        return 0.0 if self.exact else float(np.ptp(self.tau))

    def set_length(self, h: float) -> None:
        if h not in self._phases:
            if len(self._phases) >= 2:
                self._phases.clear()
            w = self.omega[None, :]
            phase = self.lam[:, None] + self.delay[:, None] * w + 0.5 * self.beta2 * w**2
            P1 = np.exp(-1j * phase * h)
            P2 = None if self.exact else np.exp(-0.5j * self.tau[:, None] * w * h)
            self._phases[h] = (P1, P2)
        self.P1, self.P2 = self._phases[h]

    def __call__(self, a: np.ndarray) -> np.ndarray:
        spectrum = np.fft.fft(a, axis=1)
        if self.exact:
            spectrum = _real_matmul(self.V, _real_matmul(self.V.T, spectrum) * self.P1)
        else:
            x = _real_matmul(self.G.T, spectrum) * self.P2
            x = _real_matmul(self.Q.T, _real_matmul(self.Q, x) * self.P1)
            spectrum = _real_matmul(self.G, x * self.P2)
        return np.fft.ifft(spectrum, axis=1)


def _real_matmul(M: np.ndarray, x: np.ndarray) -> np.ndarray:
    """M @ x for real M and complex x, as one real product (half the work of a complex one)."""
    x = np.ascontiguousarray(x)
    return (M @ x.view(np.float64)).view(np.complex128)


def propagate_pulse(
    C: np.ndarray,
    C1: np.ndarray,
    beta2: float,
    gamma: float,
    a0: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    steps_per_sample: int | None = None,
    progress: Callable[[float], None] | None = None,
) -> PulseResult:
    """Power |a|² for every z sample, core and time, plus the time-integrated coherence.

    `a0` has shape (N, len(t)); `z` must start at 0 and be evenly spaced.
    The step size adapts between output samples to the current peak power
    and bandwidth, unless `steps_per_sample` fixes it. `progress(fraction)`
    is called regularly and may raise physics.Cancelled to stop.
    """
    n, nt = a0.shape
    dt = t[1] - t[0]
    omega = 2 * np.pi * np.fft.fftfreq(nt, dt)
    power = np.empty((len(z), n, nt), dtype=np.float32)
    coherence = np.empty((len(z), n, n), dtype=complex)

    def store(k, a):
        power[k] = np.abs(a) ** 2
        coherence[k] = (a @ a.conj().T) * dt

    a = np.asarray(a0, dtype=complex).copy()
    store(0, a)
    if len(z) < 2:
        return PulseResult(power, coherence)
    C, C1 = np.asarray(C, float), np.asarray(C1, float)
    dz = z[1] - z[0]
    linear = _LinearStep(C, C1, beta2, omega)
    budget = max(1, MAX_PULSE_STEPS // (len(z) - 1))
    total, capped = 0, False

    def kerr(a, h):
        if gamma:
            a *= np.exp((-1j * gamma * h) * (a.real**2 + a.imag**2))
        return a

    for k in range(1, len(z)):
        steps = steps_per_sample or 1
        if gamma == 0 and linear.exact:
            steps = 1  # the linear step is exact over any length
        elif steps_per_sample is None:
            # Total power per time slice bounds every core's |a|²; 1.2 leaves room
            # for compression within the interval.
            peak = 1.2 * float(np.max(np.sum(np.abs(a) ** 2, axis=0)))
            rate = 0.0
            if not linear.exact:
                rate = linear.coupling_spread * 1.2 * spectral_width(a, omega)
            step = step_size(C, gamma, peak, z[-1] - z[0], rate)
            steps = max(1, int(np.ceil(dz / step))) if np.isfinite(step) else 1
            if steps > budget:
                steps, capped = budget, True
        h = dz / steps
        if gamma == 0 and linear.exact:
            linear.set_length(dz)
            a = linear(a)
        else:  # symmetric split-step, consecutive linear half steps merged
            linear.set_length(h / 2)
            a = linear(a)
            linear.set_length(h)
            for s in range(steps - 1):
                a = linear(kerr(a, h))
                if progress and s % 64 == 63:
                    progress((k - 1 + s / steps) / (len(z) - 1))
            linear.set_length(h / 2)
            a = linear(kerr(a, h))
        total += steps
        store(k, a)
        if progress:
            progress(k / (len(z) - 1))
    return PulseResult(power, coherence, total, capped)
