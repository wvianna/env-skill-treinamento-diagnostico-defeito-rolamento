"""Graficos de espectro medio por classe e comparacao (dominio da frequencia)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import DATA_SPECTRA, RESULTS


def main():
    X = np.load(DATA_SPECTRA / "X_spectra.npy")
    y = np.load(DATA_SPECTRA / "y_labels.npy")
    freqs = np.load(DATA_SPECTRA / "frequencies.npy")
    meta = pd.read_csv(DATA_SPECTRA / "metadata.csv")
    classes = sorted(meta["class"].unique())
    out = RESULTS / "plots"
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, c in enumerate(classes):
        ax.plot(freqs, X[y == i].mean(axis=0), lw=0.8, label=c)
    ax.set_xlim(0, 3000)  # faixa onde se concentra a energia dos defeitos
    ax.set_xlabel(f"Frequencia (Hz) — resolucao {freqs[1] - freqs[0]:.2f} Hz")
    ax.set_ylabel("Amplitude media")
    ax.set_title("Espectro unilateral medio por classe (CWRU 12 kHz, DE, janela Hann 4096)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "espectros_medios_por_classe.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True, sharey=True)
    for ax, i in zip(axes.ravel(), range(len(classes))):
        ax.plot(freqs, X[y == i].mean(axis=0), lw=0.8)
        ax.set_title(classes[i])
        ax.set_xlim(0, 3000)
        ax.grid(alpha=0.3)
    fig.suptitle("Assinatura espectral de cada condicao")
    fig.tight_layout()
    fig.savefig(out / "espectros_individuais.png", dpi=150)
    plt.close(fig)
    print(f"graficos em {out}")


if __name__ == "__main__":
    main()
