import json

import numpy as np
import pandas as pd

from src.spectral.normalization import apply_standardizer, fit_standardizer
from src.utils.config import DATA_SPECTRA, DATA_SPLITS, MODELS


def load_dataset():
    X = np.load(DATA_SPECTRA / "X_spectra.npy")
    y = np.load(DATA_SPECTRA / "y_labels.npy")
    meta = pd.read_csv(DATA_SPLITS / "split_manifest.csv")
    with open(DATA_SPECTRA / "manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
    return X, y, meta, manifest


def standardized_splits():
    """Retorna ({split: (X, y)}, mean, std, classes) com escala ajustada no treino."""
    X, y, meta, manifest = load_dataset()
    idx = {s: np.where(meta["split"].values == s)[0] for s in ("train", "val", "test")}
    mean, std = fit_standardizer(X[idx["train"]])
    splits = {s: (apply_standardizer(X[i], mean, std), y[i]) for s, i in idx.items()}
    return splits, mean, std, manifest["classes"]


def save_normalization(mean, std, classes):
    path = MODELS / "metadata"
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "normalization.npz", mean=mean, std=std)
    (path / "classes.json").write_text(json.dumps(classes), encoding="utf-8")
