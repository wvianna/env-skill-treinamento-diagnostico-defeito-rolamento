"""Checagens do pipeline espectral com sinais sinteticos.

Uso: python -m tests.test_spectral   (ou pytest tests/)
"""
import numpy as np

from src.spectral.fft import segment_signal, spectral_matrix, unilateral_amplitude_spectrum


def test_pure_sine_amplitude_and_peak():
    fs, N, A = 12000, 4096, 0.5
    f0 = 256 * fs / N  # 750 Hz: exatamente no bin k=256, sem scalloping loss
    t = np.arange(N) / fs
    x = A * np.sin(2 * np.pi * f0 * t)

    freqs, amp = unilateral_amplitude_spectrum(x, fs, window="boxcar")
    peak = freqs[np.argmax(amp)]
    df = fs / N
    assert abs(peak - f0) <= df, (peak, f0)
    # Amplitude normalizada por sum(w) recupera A quando o tom cai no bin
    assert abs(amp.max() - A) / A < 0.02, amp.max()


def test_scalloping_loss_between_bins():
    """Tom entre bins perde amplitude (documentado em metodologia_espectral.md)."""
    fs, N, A = 12000, 4096, 0.5
    f0 = (256 + 0.5) * fs / N
    t = np.arange(N) / fs
    x = A * np.sin(2 * np.pi * f0 * t)
    _, amp = unilateral_amplitude_spectrum(x, fs, window="boxcar")
    loss_db = 20 * np.log10(amp.max() / A)
    assert -4.0 < loss_db < -3.5, loss_db  # 3.92 dB de perda maxima


def test_two_tones_and_resolution():
    fs, N = 12000, 4096
    t = np.arange(N) / fs
    x = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)
    freqs, amp = unilateral_amplitude_spectrum(x, fs, window="hann")
    assert np.isclose(freqs[1] - freqs[0], fs / N)
    assert freqs[-1] == fs / 2  # Nyquist presente
    # Hann alarga o lobulo principal: avaliar energia das bandas, nao o top-2
    band_50 = amp[(freqs > 45) & (freqs < 55)].max()
    band_120 = amp[(freqs > 115) & (freqs < 125)].max()
    band_300 = amp[(freqs > 295) & (freqs < 305)].max()
    assert band_50 > 10 * band_300 and band_120 > 10 * band_300
    assert 1.5 < band_50 / band_120 < 2.5  # razao de amplitudes 1 : 0.5


def test_dc_removed_and_detrend_mean():
    fs, N = 12000, 4096
    x = np.ones(N) * 3.0
    _, amp = unilateral_amplitude_spectrum(x, fs, detrend="mean")
    assert amp.max() < 1e-9


def test_segmentation_overlap_and_shape():
    x = np.random.default_rng(0).standard_normal(10000)
    segs = segment_signal(x, 4096, 0.5)
    assert len(segs) == 3 and all(len(s) == 4096 for s in segs)  # inicios 0, 2048, 4096
    assert segs[1][0] == x[2048]
    freqs, X = spectral_matrix(x, 12000, 4096, 0.5)
    assert X.shape == (3, len(freqs)) == (3, 2049)
    assert not np.allclose(X[0], X[1])  # janelas consecutivas diferem


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("todas as checagens espectrais passaram")
