import re
from pathlib import Path

import numpy as np
import scipy.io as sio


def load_de_signal(path, channel="DE"):
    """Le .mat CWRU e devolve (sinal_float64, rpm, nome_da_variavel).

    Procura '<X>_DE_time' e cai para '_FE_time'/'_BA_time' quando DE nao existe.
    """
    try:
        mat = sio.loadmat(Path(path))
    except NotImplementedError as exc:  # MAT v7.3 usa HDF5
        raise RuntimeError(f"{path}: MAT v7.3 nao suportado (instale h5py e adapte)") from exc
    keys = [k for k in mat if not k.startswith("__")]
    order = [f"{channel}_time"] + [k for k in ("FE_time", "BA_time") if k != f"{channel}_time"]
    for suffix in order:
        for k in keys:
            if k.endswith(suffix):
                x = np.asarray(mat[k], dtype=np.float64).ravel()
                rpm_key = next((r for r in keys if re.fullmatch(r"X\d+RPM", r)), None)
                rpm = int(np.ravel(mat[rpm_key])[0]) if rpm_key else None
                return x, rpm, k
    raise KeyError(f"{path}: nenhum canal *_time encontrado em {keys}")
