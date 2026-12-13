"""Divisao por grupo experimental (arquivo original), antes de qualquer janela.

Uso: python -m src.data.create_splits
Saida: data/splits/splits.json (grupo -> split) e data/splits/split_manifest.csv
"""
import json

import numpy as np
import pandas as pd

from src.utils.config import DATA_SPECTRA, DATA_SPLITS, ensure_dirs, load_config


def split_groups(group_class, fractions=(0.7, 0.15, 0.15), seed=42):
    """Divide grupos por classe, garantindo >=1 grupo de val e teste quando possivel."""
    rng = np.random.default_rng(seed)
    out = {}
    for cls in sorted(set(group_class.values())):
        groups = np.array(sorted(g for g, c in group_class.items() if c == cls))
        rng.shuffle(groups)
        n = len(groups)
        if n < 3:
            raise ValueError(f"classe {cls} tem {n} grupos; sao necessarios >= 3")
        n_test = max(1, round(n * fractions[2]))
        n_val = max(1, round(n * fractions[1]))
        while n_test + n_val >= n:  # preserva ao menos 1 grupo de treino
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1
        for g in groups[:n - n_test - n_val]:
            out[g] = "train"
        for g in groups[n - n_test - n_val : n - n_test]:
            out[g] = "val"
        for g in groups[n - n_test :]:
            out[g] = "test"
    return out


def main():
    ensure_dirs()
    cfg = load_config()
    meta = pd.read_csv(DATA_SPECTRA / "metadata.csv")
    group_class = meta.drop_duplicates("group_id").set_index("group_id")["class"].to_dict()
    split = split_groups(
        group_class,
        (cfg["split"]["train"], cfg["split"]["val"], cfg["split"]["test"]),
        cfg["seed"],
    )
    meta["split"] = meta["group_id"].map(split)
    assert meta["split"].notna().all()
    with open(DATA_SPLITS / "splits.json", "w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=2, sort_keys=True)
    meta.to_csv(DATA_SPLITS / "split_manifest.csv", index=False)
    print(pd.crosstab(meta["class"], meta["split"]).to_string())
    print("\ngrupos:", pd.Series(split).value_counts().to_dict())


if __name__ == "__main__":
    main()
