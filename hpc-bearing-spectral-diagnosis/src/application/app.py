"""Aplicacao Gradio: upload de vibracao -> FFT -> classificacao espectral.

Uso: python -m src.application.app  (http://0.0.0.0:7861)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
import numpy as np
import torch

from src.application.inference import load_normalization, load_signal, spectra_from_signal
from src.models.cnn1d import CNN1D
from src.utils.config import MODELS

CLASS_PT = {
    "NORMAL": "Normal",
    "INNER_RACE": "Defeito na pista interna",
    "OUTER_RACE": "Defeito na pista externa",
    "BALL": "Defeito no elemento rolante",
}


def _load_cnn():
    path = MODELS / "cnn" / "cnn.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = CNN1D(n_bins=ckpt["n_bins"], n_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


CNN = _load_cnn()


def classify(file, fs, column, channel_note=""):
    if file is None:
        raise gr.Error("Envie um arquivo .mat, .csv ou .npy")
    if CNN is None:
        raise gr.Error("Modelo nao encontrado: treine a CNN (src.training.train_cnn)")

    signal, fs_used, source = load_signal(file, int(fs), column)
    freqs, X = spectra_from_signal(signal, fs_used)

    mean, std, classes = load_normalization()
    if X.shape[1] != len(mean):
        raise gr.Error(
            f"Eixo espectral incompativel: {X.shape[1]} bins != {len(mean)} usados no treino "
            "(verifique fs e tamanho de janela = 4096)"
        )
    Xs = (X - mean) / std

    with torch.no_grad():
        logits = CNN(torch.from_numpy(Xs.astype(np.float32)).unsqueeze(1))
        probs = torch.softmax(logits, dim=1).numpy()
    mean_probs = probs.mean(axis=0)
    pred = int(mean_probs.argmax())

    # Figura: espectro medio do arquivo + media por classe (referencia do treino)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(freqs, X.mean(axis=0), lw=0.8, color="tab:blue")
    top = np.argsort(X.mean(axis=0))[::-1][1:6] + 1  # ignora o bin DC
    ax.plot(freqs[top], X.mean(axis=0)[top], "rv", ms=5)
    ax.set_xlim(0, fs_used / 2)
    ax.set_xlabel("Frequencia (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Espectro medio de {X.shape[0]} janelas (fs={fs_used} Hz, Hann, 4096)")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    scores = {CLASS_PT[c]: float(p) for c, p in zip(classes, mean_probs)}
    peaks = ", ".join(f"{freqs[i]:.1f} Hz" for i in top[:5])
    text = (
        f"**Diagnostico:** {CLASS_PT[classes[pred]]}\n\n"
        f"- Janelas analisadas: {X.shape[0]}\n"
        f"- Resolucao espectral: {freqs[1] - freqs[0]:.2f} Hz\n"
        f"- Picos dominantes: {peaks}\n"
        f"- Fonte: {source}\n\n"
        "> As pontuacoes abaixo sao saidas softmax, nao probabilidades calibradas."
    )
    return text, scores, fig


def build_ui():
    with gr.Blocks(title="Diagnostico de rolamentos · CWRU") as demo:
        gr.Markdown(
            "# Diagnostico de falhas em rolamentos por assinaturas espectrais (FFT)\n"
            "Classificacao **exclusivamente no dominio da frequencia**. "
            "Classes: normal, pista interna, pista externa, elemento rolante (CWRU 12 kHz, Drive End)."
        )
        with gr.Row():
            with gr.Column():
                file = gr.File(label="Arquivo de vibracao (.mat, .csv, .npy)", file_types=[".mat", ".csv", ".npy"])
                fs = gr.Number(label="Frequencia de aquisicao (Hz)", value=12000)
                column = gr.Number(label="Coluna do CSV (ignorada em .mat/.npy)", value=0)
                btn = gr.Button("Classificar", variant="primary")
            with gr.Column():
                out_text = gr.Markdown()
                out_scores = gr.Label(label="Pontuacoes por classe (media das janelas)", num_top_classes=4)
        out_plot = gr.Plot(label="Espectro de amplitude", format="png")
        btn.click(classify, [file, fs, column], [out_text, out_scores, out_plot])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7861)
