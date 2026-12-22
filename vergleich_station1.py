from pathlib import Path

import pandas as pd
import torch

from auswerten import kennzahlen, vorhersagen
from src.modelle import baue_modell
from train import ERGEBNISSE, GRAKA

STATION1 = Path("../station1-adaptation/ergebnisse/ergebnisse.csv")
OHNE_AUG = "ohne_kd_lr0.0001_ep20_aug0_seed67"
# Station-1-Verfahren für die Tabelle, in dieser Reihenfolge
NAMEN = {"lp": "ViT-LP", "cnn_lp": "CNN-LP 1k", "cnn21k_lp": "CNN-21k-LP",
         "lora_r16": "LoRA r16 (Teacher)", "cnn_ft": "CNN-FT 1k", "cnn21k_ft": "CNN-21k-FT"}
VARIANTEN = {"ohne_kd": "Student ohne KD", "kd_tau4_alpha0.5": "Student KD τ 4 α 0,5",
             "kd_tau8_alpha0.1": "Student KD τ 8 α 0,1"}


def teste_ohne_augmentierung():
    # einmaliger Test des Laufs ohne Augmentierung aus Schritt 6, damit wird nichts mehr ausgewählt
    modell = baue_modell("student")
    modell.load_state_dict(torch.load(ERGEBNISSE / f"{OHNE_AUG}_bestes.pt"))
    modell = modell.to(GRAKA)
    modell.eval()
    tabelle = vorhersagen(modell, "test")
    tabelle.to_csv(ERGEBNISSE / f"{OHNE_AUG}_test_vorhersagen.csv", index=False)
    teacher = pd.read_csv(ERGEBNISSE / "teacher_test_vorhersagen.csv")
    return kennzahlen(tabelle, teacher), sum(p.numel() for p in modell.parameters())


def main():
    station1 = pd.read_csv(STATION1).set_index("verfahren")
    # Gesamtparameter: ViT-B mit 100er-Kopf aus messen.py; ein CNN-LP hat so viele wie sein FT-Gegenstück
    vit = pd.read_csv(ERGEBNISSE / "messung.csv").set_index("modell").loc["teacher", "parameter"]
    gesamt = {"lp": vit, "lora_r16": vit,
              "cnn_lp": station1.loc["cnn_ft", "trainierbare_parameter"],
              "cnn_ft": station1.loc["cnn_ft", "trainierbare_parameter"],
              "cnn21k_lp": station1.loc["cnn21k_ft", "trainierbare_parameter"],
              "cnn21k_ft": station1.loc["cnn21k_ft", "trainierbare_parameter"]}

    zeilen = []
    for verfahren, name in NAMEN.items():
        zeile = station1.loc[verfahren]
        zeilen.append({"modell": name, "station": 1, "parameter": gesamt[verfahren],
                       "trainierbare_parameter": int(zeile["trainierbare_parameter"]),
                       "test_prozent": zeile["test_genauigkeit_prozent"], "test_std": None,
                       "macro_f1_prozent": zeile["macro_f1_prozent"], "macro_f1_std": None,
                       "augmentierung": "nein", "seeds": 1})

    werte, student_parameter = teste_ohne_augmentierung()
    zeilen.append({"modell": "Student ohne KD", "station": 2, "parameter": student_parameter,
                   "trainierbare_parameter": student_parameter,
                   "test_prozent": werte["genauigkeit_prozent"], "test_std": None,
                   "macro_f1_prozent": werte["macro_f1_prozent"], "macro_f1_std": None,
                   "augmentierung": "nein", "seeds": 1})

    je_variante = pd.read_csv(ERGEBNISSE / "auswertung_je_variante.csv")
    test = je_variante[je_variante["split"] == "test"].set_index("variante")
    for variante, name in VARIANTEN.items():
        zeile = test.loc[variante]
        zeilen.append({"modell": name, "station": 2, "parameter": student_parameter,
                       "trainierbare_parameter": student_parameter,
                       "test_prozent": zeile["genauigkeit_prozent_mittel"], "test_std": zeile["genauigkeit_prozent_std"],
                       "macro_f1_prozent": zeile["macro_f1_prozent_mittel"], "macro_f1_std": zeile["macro_f1_prozent_std"],
                       "augmentierung": "ja", "seeds": 3})

    tabelle = pd.DataFrame(zeilen)
    teacher_test = station1.loc["lora_r16", "test_genauigkeit_prozent"]
    # statt "behaltener Genauigkeit": der Student liegt über dem Teacher
    tabelle["abstand_zum_teacher_pp"] = (tabelle["test_prozent"] - teacher_test).round(2)
    tabelle = tabelle.round(2)
    print(tabelle.to_string(index=False))
    tabelle.to_csv(ERGEBNISSE / "vergleich_station1.csv", index=False)


if __name__ == "__main__":
    main()
