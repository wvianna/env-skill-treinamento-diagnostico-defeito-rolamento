"""Treina Random Forest e SVM com o mesmo protocolo de divisao.

Uso: python -m src.training.train_classical
Saida: models/classical/{rf,svm}.joblib + results/metrics/*_val.json
"""
import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from src.utils.config import MODELS, RESULTS, load_config
from src.utils.data_io import save_normalization, standardized_splits


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def main():
    cfg = load_config()
    splits, mean, std, classes = standardized_splits()
    Xtr, ytr = splits["train"]
    Xva, yva = splits["val"]
    out_dir = MODELS / "classical"
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    save_normalization(mean, std, classes)

    models = {
        "rf": RandomForestClassifier(random_state=cfg["seed"], **cfg["classical"]["rf"]),
        "svm": SVC(random_state=cfg["seed"], **cfg["classical"]["svm"]),
    }
    for name, model in models.items():
        model.fit(Xtr, ytr)
        m = metrics(yva, model.predict(Xva))
        joblib.dump(model, out_dir / f"{name}.joblib")
        with open(RESULTS / "metrics" / f"{name}_val.json", "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=2)
        print(f"{name}: val acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
