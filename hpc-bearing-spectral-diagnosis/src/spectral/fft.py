import numpy as np
from scipy.signal import get_window


def segment_signal(x, nperseg, overlap=0.5):
    """Janelas de nperseg amostras com sobreposicao entre 0 e <1."""
    step = int(nperseg * (1.0 - overlap))
    if step < 1:
        raise ValueError("overlap deve ser < 1")
    return [x[s : s + nperseg] for s in range(0, len(x) - nperseg + 1, step)]


def unilateral_amplitude_spectrum(x, fs, window="hann", detrend="mean"):
    """Espectro unilateral de amplitude de um segmento x.

    Amplitude = 2*|rfft(x*w)| / sum(w); DC e Nyquist nao sao dobrados.
    Retorna (frequencias_Hz, amplitudes).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if detrend == "mean":
        x = x - x.mean()
    elif detrend is not None:
        raise ValueError(f"detrend desconhecido: {detrend}")
    w = get_window(window, len(x), fftbins=True)
    amp = 2.0 * np.abs(np.fft.rfft(x * w)) / w.sum()
    amp[0] /= 2.0
    if len(x) % 2 == 0:
        amp[-1] /= 2.0
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    return freqs, amp


def spectral_matrix(signal, fs, nperseg, overlap=0.5, window="hann", detrend="mean"):
    """Matriz (n_janelas, n_bins) de espectros + eixo de frequencias."""
    segments = segment_signal(signal, nperseg, overlap)
    if not segments:
        raise ValueError(f"sinal com {len(signal)} amostras menor que a janela {nperseg}")
    freqs, first = unilateral_amplitude_spectrum(segments[0], fs, window, detrend)
    X = np.empty((len(segments), len(freqs)), dtype=np.float32)
    X[0] = first
    for i, seg in enumerate(segments[1:], start=1):
        X[i] = unilateral_amplitude_spectrum(seg, fs, window, detrend)[1]
    return freqs, X
