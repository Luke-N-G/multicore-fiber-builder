import numpy as np
import pytest

from mcf_builder import physics, pulses


def single_core(beta2, gamma, shape, power, fwhm, length, nt=1024, window=40.0, nz=11):
    t = pulses.time_axis(window, nt)
    a0 = (np.sqrt(power) * pulses.envelope(shape, fwhm, t))[None, :]
    z = np.linspace(0, length, nz)
    zero = np.zeros((1, 1))
    return t, pulses.propagate_pulse(zero, zero, beta2, gamma, a0, t, z).power


def rms_width(t, p):
    p = p / p.sum()
    mean = (t * p).sum()
    return np.sqrt(((t - mean) ** 2 * p).sum())


def test_gaussian_broadens_by_sqrt2_after_one_dispersion_length():
    t0 = 1.0
    fwhm = t0 * pulses.FWHM_PER_T0["Gaussian"]
    t, p = single_core(beta2=-1.0, gamma=0.0, shape="Gaussian", power=1.0, fwhm=fwhm, length=1.0)
    assert rms_width(t, p[-1, 0]) / rms_width(t, p[0, 0]) == pytest.approx(np.sqrt(2), rel=1e-4)


def test_fundamental_soliton_keeps_its_shape():
    """Anomalous dispersion (β2 < 0) balances the Kerr effect: P0 = |β2| / (γ T0²)."""
    t0 = 1.0
    fwhm = t0 * pulses.FWHM_PER_T0["sech"]
    t, p = single_core(beta2=-1.0, gamma=1.0, shape="sech", power=1.0, fwhm=fwhm, length=5.0)
    assert np.allclose(p[-1, 0], p[0, 0], atol=2e-3)
    # With normal dispersion the same pulse spreads out instead.
    t, p = single_core(beta2=+1.0, gamma=1.0, shape="sech", power=1.0, fwhm=fwhm, length=5.0)
    assert p[-1, 0].max() < 0.5


def test_without_dispersion_each_time_slice_behaves_like_cw():
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = pulses.time_axis(40.0, 256)
    a0 = np.vstack([np.sqrt(8.0) * pulses.envelope("Gaussian", 5.0, t), np.zeros_like(t)])
    z = np.linspace(0, 3, 31)
    p = pulses.propagate_pulse(C, np.zeros((2, 2)), 0.0, 1.0, a0, t, z).power
    peak = np.argmax(a0[0])
    cw = np.abs(physics.propagate_nonlinear(C, a0[:, peak], z, 1.0)) ** 2
    assert np.allclose(p[:, :, peak].T, cw, atol=2e-3)


def test_coupling_dispersion_splits_a_pulse_into_supermode_pulses():
    """Supermodes ±κ have group delays ±κ1, so the pulses separate by 2 κ1 z."""
    kappa, kappa1, length = 1.0, 0.5, 10.0
    C = np.array([[0.0, kappa], [kappa, 0.0]])
    C1 = np.array([[0.0, kappa1], [kappa1, 0.0]])
    t = pulses.time_axis(40.0, 1024)
    a0 = np.vstack([pulses.envelope("Gaussian", 1.0, t), np.zeros_like(t)])
    result = pulses.propagate_pulse(C, C1, 0.0, 0.0, a0, t, np.linspace(0, length, 6))
    p = result.power
    total = p[-1].sum(axis=0)
    left, right = t < 0, t > 0
    peaks = sorted([t[left][np.argmax(total[left])], t[right][np.argmax(total[right])]])
    assert peaks == pytest.approx([-kappa1 * length, kappa1 * length], abs=0.05)
    assert total.sum() == pytest.approx((np.abs(a0) ** 2).sum(), rel=1e-6)
    energy = result.energy
    assert energy.sum(axis=0) == pytest.approx(energy[:, 0].sum(), rel=1e-6)  # conserved
    assert np.allclose(result.coherence[-1], result.coherence[-1].conj().T)


def test_auto_time_grid_grows_with_dispersion_and_walk_off():
    narrow = pulses.auto_time_grid(1.0, 0.0, 10.0, np.zeros((2, 2)))
    wide = pulses.auto_time_grid(1.0, -1.0, 10.0, np.array([[0, 0.5], [0.5, 0]]))
    assert wide[0] > narrow[0] and wide[1] >= narrow[1]


def reference_pulse(C, C1, beta2, gamma, a0, t, z, steps):
    """Split-step with the exact linear operator per frequency (slow, small N only)."""
    n, nt = a0.shape
    omega = 2 * np.pi * np.fft.fftfreq(nt, t[1] - t[0])
    M = (
        C[None]
        + C1[None] * omega[:, None, None]
        + 0.5 * beta2 * omega[:, None, None] ** 2 * np.eye(n)
    )
    w, V = np.linalg.eigh(M)
    h = (z[1] - z[0]) / steps

    def op(length):
        return (V * np.exp(-1j * w * length)[:, None, :]) @ V.transpose(0, 2, 1)

    half = op(h / 2)
    a = a0.astype(complex)
    out = [np.abs(a) ** 2]
    for _ in range(1, len(z)):
        for _ in range(steps):
            a = np.fft.ifft((half @ np.fft.fft(a, axis=1).T[:, :, None])[:, :, 0].T, axis=1)
            a = a * np.exp(-1j * gamma * h * np.abs(a) ** 2)
            a = np.fft.ifft((half @ np.fft.fft(a, axis=1).T[:, :, None])[:, :, 0].T, axis=1)
        out.append(np.abs(a) ** 2)
    return np.array(out)


def test_split_linear_step_matches_exact_operator_for_non_commuting_dispersion():
    """Unequal cores: C1 is not proportional to C, so the C / C1 split is approximate."""
    C = np.array([[0.3, 1.0, 0.2], [1.0, -0.1, 0.8], [0.2, 0.8, -0.2]])
    C1 = np.array([[0.2, -0.3, 0.05], [-0.3, 0.0, 0.25], [0.05, 0.25, -0.2]])
    t = pulses.time_axis(40.0, 512)
    a0 = np.vstack([2 * pulses.envelope("Gaussian", 2.0, t), np.zeros_like(t), np.zeros_like(t)])
    z = np.linspace(0, 4, 9)
    for gamma in (0.0, 0.5):
        result = pulses.propagate_pulse(C, C1, -0.5, gamma, a0, t, z)
        exact = reference_pulse(C, C1, -0.5, gamma, a0, t, z, steps=400)
        assert np.abs(result.power - exact).max() < 2e-3 * exact.max()
        assert result.steps > len(z) - 1  # substeps were needed


def test_progress_callback_can_cancel():
    seen = []

    def progress(fraction):
        seen.append(fraction)
        if fraction >= 0.5:
            raise physics.Cancelled

    t = pulses.time_axis(40.0, 256)
    a0 = pulses.envelope("Gaussian", 2.0, t)[None, :]
    with pytest.raises(physics.Cancelled):
        pulses.propagate_pulse(
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            -1.0,
            1.0,
            a0,
            t,
            np.linspace(0, 1, 11),
            progress=progress,
        )
    assert seen and seen == sorted(seen) and seen[-1] < 1
