"""Avaliacao final no conjunto de teste (mesmo protocolo para os 3 modelos).

Uso: python -m src.training.evaluate
Saida: results/metrics/evaluation.json, results/metrics/confusion_matrices/*.png,
       results/metrics/per_class_report.csv
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.models.cnn1d import CNN1D
from src.utils.config import MODELS, RESULTS
from src.utils.data_io import standardized_splits


def load_cnn(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = CNN1D(n_bins=ckpt["n_bins"], n_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def cnn_predict(model, X):
    logits = model(torch.from_numpy(X).unsqueeze(1))
    probs = torch.softmax(logits, dim=1).numpy()
    return probs.argmax(1), probs


def score(y, pred, classes):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
    }


def plot_cm(y, pred, classes, name, out):
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    ax.set_title(name)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    splits, _, _, classes = standardized_splits()
    Xte, yte = splits["test"]
    results, reports = {}, {}

    for name in ("rf", "svm"):
        path = MODELS / "classical" / f"{name}.joblib"
        if not path.exists():
            print(f"pulando {name}: {path} nao existe")
            continue
        model = joblib.load(path)
        pred = model.predict(Xte)
        results[name] = score(yte, pred, classes)
        reports[name] = pred
        plot_cm(yte, pred, classes, name.upper(), RESULTS / "metrics" / f"cm_{name}.png")

    for name, ckpt_name in (("cnn", "cnn.pt"), ("cnn_ddp2", "cnn_ddp2.pt")):
        cnn_path = MODELS / "cnn" / ckpt_name
        if not cnn_path.exists():
            print(f"pulando {name}: {cnn_path} nao existe")
            continue
        model = load_cnn(cnn_path)
        pred, probs = cnn_predict(model, Xte)
        results[name] = score(yte, pred, classes)
        reports[name] = pred
        plot_cm(yte, pred, classes, f"CNN 1D ({name})", RESULTS / "metrics" / f"cm_{name}.png")
        np.save(RESULTS / "metrics" / f"{name}_test_probs.npy", probs)

    with open(RESULTS / "metrics" / "evaluation.json", "w", encoding="utf-8") as fh:
        json.dump({"n_test": int(len(yte)), "classes": classes, "models": results}, fh, indent=2)

    rows = []
    for name, pred in reports.items():
        rep = classification_report(yte, pred, target_names=classes, output_dict=True, zero_division=0)
        for cls in classes:
            rows.append({"model": name, "class": cls, **{k: rep[cls][k] for k in ("precision", "recall", "f1-score")}})
    pd.DataFrame(rows).to_csv(RESULTS / "metrics" / "per_class_report.csv", index=False)

    print(pd.DataFrame(results).T.round(4).to_string())
    print(f"\nn_teste={len(yte)}; artefatos em {RESULTS / 'metrics'}")


if __name__ == "__main__":
    main()
