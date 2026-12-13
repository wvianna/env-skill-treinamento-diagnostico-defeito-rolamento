"""Constroi a matriz de assinaturas espectrais a partir dos .mat da CWRU.

Uso: python -m src.data.build_spectral_dataset
Saida em data/spectra/: X_spectra.npy, y_labels.npy, frequencies.npy,
metadata.csv, manifest.json
"""
import json

import numpy as np
import pandas as pd

from src.data.load_mat import load_de_signal
from src.spectral.fft import spectral_matrix
from src.utils.config import DATA_RAW, DATA_SPECTRA, ensure_dirs, load_config


def main():
    ensure_dirs()
    cfg = load_config()
    ds = cfg["dataset"]
    manifest = pd.read_csv(DATA_RAW / "dataset_manifest.csv")
    classes = sorted(manifest["class"].unique())

    X_parts, y_parts, meta_rows, freqs = [], [], [], None
    for _, row in manifest.iterrows():
        signal, rpm, key = load_de_signal(DATA_RAW / row["file"], ds["channel"])
        f, X = spectral_matrix(
            signal,
            fs=ds["sampling_freq"],
            nperseg=ds["window"],
            overlap=ds["overlap"],
            window=ds["window_fn"],
            detrend=ds["detrend"],
        )
        if freqs is None:
            freqs = f
        elif not np.allclose(freqs, f):
            raise ValueError(f"{row['file']}: eixo de frequencia incompativel")
        X_parts.append(X)
        y_parts.append(np.full(len(X), classes.index(row["class"]), dtype=np.int64))
        meta_rows += [
            {
                "file": row["file"],
                "group_id": row["group_id"],
                "class": row["class"],
                "load_hp": row["load_hp"],
                "fault_diameter_in": row["fault_diameter_in"],
                "rpm_manifest": row["rpm"],
                "rpm_file": rpm,
                "window_index": i,
            }
            for i in range(len(X))
        ]
        print(f"{row['file']:>8} {row['class']:<11} janelas={len(X)} canal={key}")

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    np.save(DATA_SPECTRA / "X_spectra.npy", X)
    np.save(DATA_SPECTRA / "y_labels.npy", y)
    np.save(DATA_SPECTRA / "frequencies.npy", freqs)
    pd.DataFrame(meta_rows).to_csv(DATA_SPECTRA / "metadata.csv", index=False)
    manifest_json = {
        "classes": classes,
        "n_samples": int(len(X)),
        "n_bins": int(X.shape[1]),
        "sampling_freq": ds["sampling_freq"],
        "window": ds["window"],
        "overlap": ds["overlap"],
        "window_fn": ds["window_fn"],
        "frequency_resolution_hz": float(freqs[1] - freqs[0]),
        "nyquist_hz": float(freqs[-1]),
    }
    with open(DATA_SPECTRA / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest_json, fh, indent=2)
    print(json.dumps(manifest_json, indent=2))
    print(pd.Series(y).value_counts().rename("janelas").to_string())


if __name__ == "__main__":
    main()
