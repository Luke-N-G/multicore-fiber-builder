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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PULSE_SHAPES = ("Gaussian", "sech")
# Intensity FWHM in units of the shape's T0.
FWHM_PER_T0 = {"Gaussian": 2 * np.sqrt(np.log(2)), "sech": 2 * np.log(1 + np.sqrt(2))}
MAX_MATRIX_ELEMENTS = 4_000_000  # limits memory for the per-frequency step matrices
MAX_PULSE_STEPS = 20_000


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


def fits_in_memory(n_cores: int, samples: int) -> bool:
    return 2 * samples * n_cores**2 <= MAX_MATRIX_ELEMENTS


def substeps(C: np.ndarray, gamma: float, peak_power: float, dz: float) -> int:
    """Split steps per output sample: ≤ 0.01 rad Kerr phase and ≤ 0.1 rad coupling phase each."""
    betas = np.linalg.eigvalsh(C)
    coupling_rate = np.ptp(betas) if len(betas) > 1 else 0.0
    step = min(0.01 / max(abs(gamma) * peak_power, 1e-300), 0.1 / max(coupling_rate, 1e-300))
    return max(1, int(np.ceil(dz / step)))


@dataclass(frozen=True)
class PulseResult:
    power: np.ndarray  # (len(z), N, len(t)) float32, |a|² in W
    coherence: np.ndarray  # (len(z), N, N) complex, R_ij = ∫ a_i a_j* dT in pJ

    @property
    def energy(self) -> np.ndarray:
        """(N, len(z)) pulse energy in each core, pJ (the diagonal of the coherence)."""
        return np.real(np.diagonal(self.coherence, axis1=1, axis2=2)).T


def propagate_pulse(
    C: np.ndarray,
    C1: np.ndarray,
    beta2: float,
    gamma: float,
    a0: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    steps_per_sample: int | None = None,
) -> PulseResult:
    """Power |a|² for every z sample, core and time, plus the time-integrated coherence.

    `a0` has shape (N, len(t)); `z` must start at 0 and be evenly spaced.
    Symmetric split-step: the linear part (coupling + dispersion) is solved
    exactly per frequency, the Kerr part exactly per time sample.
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
    dz = z[1] - z[0]
    if steps_per_sample is None:
        peak = float(np.max(np.sum(np.abs(a) ** 2, axis=0)))
        steps_per_sample = substeps(C, gamma, peak, dz)
    h = dz / steps_per_sample

    # M(Ω) for every frequency, diagonalised once: M = V diag(w) Vᵀ.
    M = C[None] + C1[None] * omega[:, None, None]
    M = M + 0.5 * beta2 * omega[:, None, None] ** 2 * np.eye(n)[None]
    w, V = np.linalg.eigh(M)

    def linear_operator(length):  # exp(-i M length), one N×N matrix per frequency
        return (V * np.exp(-1j * w * length)[:, None, :]) @ V.transpose(0, 2, 1)

    half, full = linear_operator(h / 2), linear_operator(h)

    def linear_step(a, operator):
        spectrum = np.fft.fft(a, axis=1).T[:, :, None]  # (nt, N, 1)
        return np.fft.ifft((operator @ spectrum)[:, :, 0].T, axis=1)

    def kerr_step(a):
        return a * np.exp(-1j * gamma * h * np.abs(a) ** 2)

    for k in range(1, len(z)):
        a = linear_step(a, half)
        for _ in range(steps_per_sample - 1):
            a = linear_step(kerr_step(a), full)  # two half steps merged
        a = linear_step(kerr_step(a), half)
        store(k, a)
    return PulseResult(power, coherence)
