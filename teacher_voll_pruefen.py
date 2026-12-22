import sys
from pathlib import Path

import pandas as pd

from auswerten import SPLITS, kennzahlen, vorhersagen
from src.modelle import lade_teacher
from train import ERGEBNISSE, GRAKA


def main(datei):
    # eigene Dateinamen: teacher_*_vorhersagen.csv gehört dem Teacher aus Station 1 und bleibt unverändert
    name = Path(datei).stem.removesuffix("_bestes")
    teacher = lade_teacher(datei).to(GRAKA)
    zeilen = []
    for split in SPLITS:
        tabelle = vorhersagen(teacher, split)
        tabelle.to_csv(ERGEBNISSE / f"{name}_{split}_vorhersagen.csv", index=False)
        alter_teacher = pd.read_csv(ERGEBNISSE / f"teacher_{split}_vorhersagen.csv")
        # Übereinstimmung hier: neuer gegen alten Teacher
        zeilen.append({"split": split, **kennzahlen(tabelle, alter_teacher)})
    ergebnis = pd.DataFrame(zeilen).round(2)
    print(ergebnis.to_string(index=False))
    ergebnis.to_csv(ERGEBNISSE / f"{name}_kennzahlen.csv", index=False)


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    # python teacher_voll_pruefen.py ergebnisse/<lauf>_bestes.pt
    main(sys.argv[1])
