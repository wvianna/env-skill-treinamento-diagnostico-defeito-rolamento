"""Download do subconjunto CWRU 12 kHz DE (4 classes) com manifesto e hash.

Uso: python -m src.data.download_cwru [--force]
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from src.data.cwru_catalog import BASE_URL, entries
from src.utils.config import DATA_RAW, ensure_dirs, load_config


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force=False):
    ensure_dirs()
    cfg = load_config()
    rows = []
    for e in entries():
        name = f"{e['id']}.mat"
        dest = DATA_RAW / name
        url = f"{BASE_URL}/{name}"
        if force or not dest.exists() or dest.stat().st_size == 0:
            print(f"baixando {url}", flush=True)
            try:
                urllib.request.urlretrieve(url, dest)
            except Exception as exc:
                print(f"FALHA {name}: {exc}", file=sys.stderr)
                continue
        rows.append(
            {
                "file": name,
                "group_id": f"g{e['id']}",
                "url": url,
                "class": e["class"],
                "fault_diameter_in": e["fault_diameter_in"],
                "load_hp": e["load_hp"],
                "rpm": e["rpm"],
                "outer_race_position": e["position"],
                "sampling_freq_hz": cfg["dataset"]["sampling_freq"],
                "channel": cfg["dataset"]["channel"],
                "md5": md5(dest),
                "size_bytes": dest.stat().st_size,
            }
        )
    df = pd.DataFrame(rows)
    out = DATA_RAW / "dataset_manifest.csv"
    df.to_csv(out, index=False)
    print(f"\n{len(df)} arquivos, manifesto em {out}")
    print(df.groupby("class")["file"].count().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="rebaixar arquivos existentes")
    download(p.parse_args().force)
