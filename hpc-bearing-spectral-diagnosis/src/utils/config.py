from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "experiment.yaml"
DATA_RAW = ROOT / "data" / "raw" / "cwru"
DATA_SPECTRA = ROOT / "data" / "spectra"
DATA_SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def load_config():
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs():
    for d in (DATA_RAW, DATA_SPECTRA, DATA_SPLITS, MODELS, RESULTS / "plots", RESULTS / "metrics"):
        d.mkdir(parents=True, exist_ok=True)
