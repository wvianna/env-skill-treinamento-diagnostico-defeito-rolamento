"""Normalizacao global por bin (media/desvio do treino); nada do teste vaza."""
import numpy as np


def fit_standardizer(X_train):
    mean = X_train.mean(axis=0, dtype=np.float64)
    std = X_train.std(axis=0, dtype=np.float64)
    std[std < 1e-12] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(X, mean, std):
    return ((X - mean) / std).astype(np.float32)
