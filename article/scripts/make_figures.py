#!/usr/bin/env python3
"""Gera as figuras vetoriais do artigo a partir dos artefatos reais do projeto.

Entradas (somente leitura):
  hpc-bearing-spectral-diagnosis/data/{spectra,splits,raw/cwru}
  hpc-bearing-spectral-diagnosis/models/{classical,cnn,metadata}
  hpc-bearing-spectral-diagnosis/results/{metrics,plots}

Saidas: article/figures/*.pdf

Uso: cd hpc-bearing-spectral-diagnosis && .venv/bin/python ../article/scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from sklearn.metrics import confusion_matrix

PROJ = Path(__file__).resolve().parents[2] / "hpc-bearing-spectral-diagnosis"
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

CLASSES = ["NORMAL", "INNER_RACE", "OUTER_RACE", "BALL"]  # ordem narrativa
LABEL = {
    "NORMAL": "Normal",
    "INNER_RACE": "Pista interna",
    "OUTER_RACE": "Pista externa",
    "BALL": "Elemento rolante",
}
COLOR = {
    "NORMAL": "#3d5a80",
    "INNER_RACE": "#ee6c4d",
    "OUTER_RACE": "#2a9d8f",
    "BALL": "#9b5de5",
}
MODELS = ["RF", "SVM", "CNN 1 GPU", "CNN 2 GPUs (DDP)"]
Y_ORDER = ["BALL", "INNER_RACE", "NORMAL", "OUTER_RACE"]  # ordem de y_labels.npy
DISP = [Y_ORDER.index(c) for c in CLASSES]  # índice original -> índice de exibição

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def load_artifacts():
    meta = pd.read_csv(PROJ / "data/spectra/metadata.csv")
    split = pd.read_csv(PROJ / "data/splits/split_manifest.csv")
    X = np.load(PROJ / "data/spectra/X_spectra.npy")
    freqs = np.load(PROJ / "data/spectra/frequencies.npy")
    norm = np.load(PROJ / "models/metadata/normalization.npz")
    assert len(X) == len(meta) == len(split), "ordem das linhas divergente"
    assert (meta["file"].to_numpy() == split["file"].to_numpy()).all()
    return meta, split, X, freqs, norm


def fig_tempo_espectro():
    """Sinal temporal (0-0,1 s) e espectro medio do mesmo arquivo, por classe."""
    from src.data.load_mat import load_de_signal
    from src.spectral.fft import unilateral_amplitude_spectrum, segment_signal

    files = {"NORMAL": "97.mat", "INNER_RACE": "172.mat",
             "OUTER_RACE": "237.mat", "BALL": "188.mat"}
    fs, n = 12000, 4096
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 2.9), sharex="row")
    for col, cls in enumerate(CLASSES):
        x, _, _ = load_de_signal(PROJ / "data/raw/cwru" / files[cls])
        segs = segment_signal(x, n, 0.5)
        specs = np.array([unilateral_amplitude_spectrum(s, fs)[1] for s in segs])
        t = np.arange(1200) / fs
        ax = axes[0, col]
        ax.plot(t, x[:1200], color=COLOR[cls], lw=0.6)
        ax.set_title(LABEL[cls])
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("tempo (s)")
        if col == 0:
            ax.set_ylabel("amplitude (u.a.)")
        ax = axes[1, col]
        f, amp = unilateral_amplitude_spectrum(segs[0], fs)
        ax.plot(f, amp, color=COLOR[cls], lw=0.5)
        ax.set_xlim(0, 6000)
        ax.set_xlabel("frequência (Hz)")
        ax.set_ylim(0, None)
        if col == 0:
            ax.set_ylabel("amplitude (u.a.)")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_tempo_espectro.pdf")
    plt.close(fig)


def fig_espectros_medios():
    meta, _, X, freqs, _ = load_artifacts()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for cls in CLASSES:
        A = X[meta["class"].to_numpy() == cls]
        mu, sd = A.mean(0), A.std(0)
        ax.plot(freqs, mu, color=COLOR[cls], lw=0.9, label=LABEL[cls])
        ax.fill_between(freqs, np.clip(mu - sd, 0, None), mu + sd,
                        color=COLOR[cls], alpha=0.15, lw=0)
    ax.set_xlim(0, 6000)
    ax.set_xlabel("frequência (Hz)")
    ax.set_ylabel("amplitude média (u.a.)")
    ax.legend(frameon=False, ncol=1, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_espectros_medios.pdf")

    # Zoom na faixa em que as classes se separam.
    ax.set_xlim(1500, 6000)
    ax.set_ylim(0, np.percentile(X[:, freqs >= 1500], 99.5))
    fig.savefig(OUT / "fig_espectros_zoom.pdf")
    plt.close(fig)


def fig_bandas():
    """Fracao da energia media (soma de amplitudes) por faixa de frequencia."""
    meta, _, X, freqs, _ = load_artifacts()
    edges = [0, 500, 1000, 2000, 3000, 4500, 6000]
    rows = []
    for cls in CLASSES:
        A = X[meta["class"].to_numpy() == cls]
        prof = np.array([A[:, (freqs >= a) & (freqs < b)].sum(1).mean()
                         for a, b in zip(edges[:-1], edges[1:])])
        rows.append(100 * prof / prof.sum())
    bandas = pd.DataFrame(rows, index=CLASSES,
                          columns=[f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])])
    bandas.round(2).to_csv(OUT / "bandas_energia.csv")
    print(bandas.round(2).to_string())

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.2
    idx = np.arange(len(edges) - 1)
    for i, cls in enumerate(CLASSES):
        ax.bar(idx + (i - 1.5) * w, bandas.loc[cls], width=w,
               color=COLOR[cls], label=LABEL[cls], lw=0)
    ax.set_xticks(idx, bandas.columns)
    ax.set_xlabel("faixa de frequência (Hz)")
    ax.set_ylabel("energia relativa (%)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_bandas.pdf")
    plt.close(fig)


def fig_matrizes():
    """Matrizes de confusao recomputadas dos modelos salvos e dos vetores de probabilidade."""
    meta, split, X, _, norm = load_artifacts()
    y = np.load(PROJ / "data/spectra/y_labels.npy")
    te = split["split"].to_numpy() == "test"
    Xz = (X - norm["mean"]) / norm["std"]

    preds = {
        "RF": joblib.load(PROJ / "models/classical/rf.joblib").predict(Xz[te]),
        "SVM": joblib.load(PROJ / "models/classical/svm.joblib").predict(Xz[te]),
        "CNN 1 GPU": np.load(PROJ / "results/metrics/cnn_test_probs.npy").argmax(1),
        "CNN 2 GPUs (DDP)": np.load(PROJ / "results/metrics/cnn_ddp2_test_probs.npy").argmax(1),
    }
    y_te = y[te]
    for name in list(preds):
        if set(np.unique(preds[name])) - set(range(4)):
            raise ValueError(f"{name}: rótulos fora de 0..3")
    ev = json.loads((PROJ / "results/metrics/evaluation.json").read_text())["models"]
    key = {"RF": "rf", "SVM": "svm", "CNN 1 GPU": "cnn", "CNN 2 GPUs (DDP)": "cnn_ddp2"}
    y_disp = np.array(DISP)[y_te]
    rows = []
    for name, p in preds.items():
        cm = confusion_matrix(y_disp, np.array(DISP)[p], labels=range(len(CLASSES)))
        acc = np.trace(cm) / cm.sum()
        assert abs(acc - ev[key[name]]["accuracy"]) < 1e-9, (name, acc)
        rows.append({"modelo": name, "acc": acc})
    pd.DataFrame(rows).to_csv(OUT / "matrizes_verificacao.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(5.6, 4.9))
    for ax, name in zip(axes.ravel(), MODELS):
        cm = confusion_matrix(y_disp, np.array(DISP)[preds[name]],
                              labels=range(len(CLASSES)))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.55 * cm.max() else "black")
        ax.set_title(name)
        ax.set_xticks(range(4), [LABEL[c] for c in CLASSES], rotation=30, ha="right")
        ax.set_yticks(range(4), [LABEL[c] for c in CLASSES])
        ax.set_xlabel("previsto")
        ax.set_ylabel("real")
        ax.grid(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig_matrizes.pdf")
    plt.close(fig)


def fig_desempenho():
    ev = json.loads((PROJ / "results/metrics/evaluation.json").read_text())["models"]
    order = ["rf", "svm", "cnn", "cnn_ddp2"]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    x = np.arange(len(order))
    ax.bar(x - 0.19, [ev[k]["accuracy"] for k in order], 0.38,
           label="acurácia", color="#3d5a80")
    ax.bar(x + 0.19, [ev[k]["macro_f1"] for k in order], 0.38,
           label="macro F1", color="#ee6c4d")
    for i, k in enumerate(order):
        ax.text(i - 0.19, ev[k]["accuracy"] + 0.012, f"{ev[k]['accuracy']:.3f}",
                ha="center", fontsize=6)
        ax.text(i + 0.19, ev[k]["macro_f1"] + 0.012, f"{ev[k]['macro_f1']:.3f}",
                ha="center", fontsize=6)
    ax.set_xticks(x, ["RF", "SVM", "CNN\n1 GPU", "CNN\n2 GPUs"])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_ylabel("métrica no teste")
    ax.legend(frameon=False, ncol=2, loc="lower center")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_desempenho.pdf")
    plt.close(fig)


def fig_treino():
    h1 = json.loads((PROJ / "results/metrics/cnn_train_history.json").read_text())
    h2 = json.loads((PROJ / "results/metrics/cnn_train_history_ddp.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.2))
    for hist, name, color, mark in (
        (h1, "1 GPU", "#3d5a80", "o"),
        (h2, "2 GPUs (DDP)", "#ee6c4d", "s"),
    ):
        h = pd.DataFrame(hist["history"])
        axes[0].plot(h["epoch"], h["val_macro_f1"], color=color, marker=mark,
                     ms=2.5, label=name)
        axes[0].axvline(hist["best_epoch"], color=color, ls=":", lw=0.7)
        axes[1].plot(h["epoch"], h["val_loss"], color=color, marker=mark,
                     ms=2.5, label=name)
    axes[0].set_xlabel("época")
    axes[0].set_ylabel("macro F1 (validação)")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("época")
    axes[1].set_ylabel("perda (validação)")
    axes[1].legend(frameon=False)
    axes[0].set_title("(a) Macro F1 de validação")
    axes[1].set_title("(b) Perda de validação")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_treino.pdf")
    plt.close(fig)


def fig_benchmark():
    b = pd.read_csv(PROJ / "results/metrics/benchmark_gpu.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.0))
    colors = ["#3d5a80", "#ee6c4d"]
    for ax, col, ylab, fmt in (
        (axes[0], "segundos_por_epoca", "segundos por época", "{:.2f}"),
        (axes[1], "amostras_por_segundo", "amostras por segundo", "{:.0f}"),
    ):
        bars = ax.bar(b["config"], b[col], color=colors, width=0.5, lw=0)
        for bar, v in zip(bars, b[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=7)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.18)
    axes[1].annotate("eficiência de escalonamento = 0,461",
                     xy=(0.5, 0.9), xycoords="axes fraction", ha="center", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_benchmark.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(PROJ))
    fig_tempo_espectro()
    fig_espectros_medios()
    fig_bandas()
    fig_matrizes()
    fig_desempenho()
    fig_treino()
    fig_benchmark()
    print("figuras geradas em", OUT)
