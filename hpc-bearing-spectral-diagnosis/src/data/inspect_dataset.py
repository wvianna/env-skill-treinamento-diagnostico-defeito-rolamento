"""Inspeciona os .mat baixados: variaveis, canais, RPM, comprimentos.

Uso: python -m src.data.inspect_dataset
Saida: results/reports/inspecao_dados.csv
"""
import pandas as pd

from src.data.load_mat import load_de_signal
from src.utils.config import DATA_RAW, RESULTS

if __name__ == "__main__":
    manifest = pd.read_csv(DATA_RAW / "dataset_manifest.csv")
    rows = []
    for _, r in manifest.iterrows():
        signal, rpm, key = load_de_signal(DATA_RAW / r["file"])
        rows.append(
            {
                "file": r["file"],
                "channel_key": key,
                "n_samples": len(signal),
                "duration_s": round(len(signal) / r["sampling_freq_hz"], 2),
                "rpm_file": rpm,
                "rpm_manifest": r["rpm"],
                "rpm_ok": rpm == r["rpm"],
                "min": float(signal.min()),
                "max": float(signal.max()),
            }
        )
    df = pd.DataFrame(rows)
    out = RESULTS / "reports"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "inspecao_dados.csv", index=False)
    print(df.to_string(index=False))
    print(f"\ntodos os RPM conferem: {bool(df['rpm_ok'].all())}")
