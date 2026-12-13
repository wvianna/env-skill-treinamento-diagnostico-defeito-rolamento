"""Pipeline espectral de inferencia: mesmo caminho usado no treino."""
import json
from pathlib import Path

import numpy as np

from src.data.load_mat import load_de_signal
from src.spectral.fft import spectral_matrix
from src.utils.config import MODELS


def load_signal(path, fs_hint, column=None):
    """Le MAT/CSV/NPY e devolve (sinal 1D, fs, canal)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mat":
        signal, rpm, key = load_de_signal(path)
        return signal, fs_hint, f"{key} (rpm={rpm})"
    if suffix == ".csv":
        data = np.loadtxt(path, delimiter=",")
        arr = data[:, column] if (data.ndim == 2 and column is not None) else np.ravel(data)
        return np.asarray(arr, dtype=np.float64), fs_hint, f"csv col={column}"
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float64).ravel(), fs_hint, "npy"
    raise ValueError(f"formato nao suportado: {suffix}")


def spectra_from_signal(signal, fs, nperseg=4096, overlap=0.5, window="hann", detrend="mean"):
    freqs, X = spectral_matrix(signal, fs, nperseg, overlap, window, detrend)
    return freqs, X


def load_normalization():
    npz = np.load(MODELS / "metadata" / "normalization.npz")
    classes = json.loads((MODELS / "metadata" / "classes.json").read_text(encoding="utf-8"))
    return npz["mean"], npz["std"], classes
