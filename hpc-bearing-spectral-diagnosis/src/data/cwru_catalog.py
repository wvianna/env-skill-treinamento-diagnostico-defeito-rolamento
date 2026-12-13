# Tabela oficial CWRU 12 kHz, sensor Drive End (engineering.case.edu/bearingdatacenter).
# Cada arquivo e um grupo experimental independente (condicao x carga x diametro).
BASE_URL = "https://engineering.case.edu/sites/default/files"
CLASSES = ["NORMAL", "INNER_RACE", "OUTER_RACE", "BALL"]
LOADS = [(0, 1797), (1, 1772), (2, 1750), (3, 1730)]  # (HP, rpm aproximado)

# (primeiro arquivo do bloco de 0 HP, diametro em polegada, posicao na zona de carga)
BLOCKS = {
    "NORMAL": [(97, 0.0, None)],
    "INNER_RACE": [(105, 0.007, None), (169, 0.014, None), (209, 0.021, None)],
    "OUTER_RACE": [(130, 0.007, "6:00"), (197, 0.014, "6:00"), (234, 0.021, "6:00")],
    "BALL": [(118, 0.007, None), (185, 0.014, None), (222, 0.021, None)],
}


def entries():
    """Lista de dicts: arquivo, classe, diametro, carga, rpm, posicao."""
    out = []
    for cls in CLASSES:
        for first, diam, position in BLOCKS[cls]:
            for i, (hp, rpm) in enumerate(LOADS):
                out.append(
                    {
                        "id": first + i,
                        "class": cls,
                        "fault_diameter_in": diam if diam else None,
                        "load_hp": hp,
                        "rpm": rpm,
                        "position": position,
                    }
                )
    return out
