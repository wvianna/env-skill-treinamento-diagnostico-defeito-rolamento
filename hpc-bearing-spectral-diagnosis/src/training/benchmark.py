"""Benchmark 1 GPU vs 2 GPUs (DDP), medindo o que o memorial pede.

Uso: .venv/bin/python -m src.training.benchmark
Le results/metrics/cnn_train_history{,_ddp}.json e escreve o comparativo.
Nao treina: so consolida as medicoes reais dos jobs.
"""
import json

import pandas as pd

from src.utils.config import RESULTS


def load(name):
    path = RESULTS / "metrics" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    one, two = load("cnn_train_history.json"), load("cnn_train_history_ddp.json")
    if not one or not two:
        raise SystemExit("rode jobs/train_1gpu.sbatch e jobs/train_2gpu.sbatch antes")

    def throughput(d):
        # amostras por segundo de treino, contando o trabalho total entre ranks
        epochs = d["history"]
        secs = sum(e["epoch_seconds"] for e in epochs)
        total_samples = d.get("n_train", 0) * d.get("world_size", 1) * len(epochs)
        return round(total_samples / secs, 1) if secs else 0.0

    rows = []
    for name, d in (("1 GPU", one), ("2 GPUs", two)):
        epochs = d["history"]
        rows.append(
            {
                "config": name,
                "melhor_val_macro_f1": round(d["best_val_macro_f1"], 4),
                "melhor_epoca": d["best_epoch"],
                "epocas_executadas": len(epochs),
                "amostras_por_segundo": throughput(d),
                "segundos_por_epoca": round(sum(e["epoch_seconds"] for e in epochs) / len(epochs), 2),
                "tempo_total_s": round(d["total_seconds"], 2),
                "vram_pico_mb": max(e["gpu_max_mem_mb"] for e in epochs),
                "world_size": d["world_size"],
            }
        )
    df = pd.DataFrame(rows)
    df["eficiencia_2gpu"] = [None, round(one["total_seconds"] / two["total_seconds"] / 2, 3)]
    out = RESULTS / "metrics" / "benchmark_gpu.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\n{out}")


if __name__ == "__main__":
    main()
