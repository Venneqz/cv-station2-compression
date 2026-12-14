import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.daten import FlugzeugDataset, lade_klassen
from src.modelle import baue_modell
from train import BATCH, ERGEBNISSE, GRAKA, WORKER

VARIANTEN = ["ohne_kd", "kd_tau4_alpha0.5", "kd_tau8_alpha0.1"]
SEEDS = [67, 68, 69]
SPLITS = ["val", "test"]
KENNZAHLEN = ["genauigkeit_prozent", "macro_f1_prozent", "gleich_wie_teacher_prozent",
              "gleich_bei_teacher_richtig_prozent", "gleich_bei_teacher_falsch_prozent"]


def vorhersagen(modell, split):
    daten = FlugzeugDataset(split, modell.pretrained_cfg["mean"], modell.pretrained_cfg["std"])
    loader = DataLoader(daten, batch_size=BATCH, num_workers=WORKER)
    wahr = []
    vorhergesagt = []
    with torch.no_grad():
        for bilder, klassen in loader:
            ausgabe = modell(bilder.to(GRAKA))
            wahr += klassen.tolist()
            vorhergesagt += ausgabe.argmax(dim=1).cpu().tolist()
    return pd.DataFrame({"wahr": wahr, "vorhergesagt": vorhergesagt})


def kennzahlen(modell, teacher):
    assert (modell["wahr"] == teacher["wahr"]).all()  # gleiche Bilder in gleicher Reihenfolge
    richtig = modell["wahr"] == modell["vorhergesagt"]
    gleich = modell["vorhergesagt"] == teacher["vorhergesagt"]
    teacher_richtig = teacher["wahr"] == teacher["vorhergesagt"]
    return {
        "genauigkeit_prozent": 100 * richtig.mean(),
        "macro_f1_prozent": 100 * f1_score(modell["wahr"], modell["vorhergesagt"], average="macro"),
        "gleich_wie_teacher_prozent": 100 * gleich.mean(),
        # bei falschem Teacher heißt gleich: der Student macht denselben Fehler
        "gleich_bei_teacher_richtig_prozent": 100 * gleich[teacher_richtig].mean(),
        "gleich_bei_teacher_falsch_prozent": 100 * gleich[~teacher_richtig].mean(),
    }


def genauigkeit_je_klasse(tabelle):
    richtig = tabelle["wahr"] == tabelle["vorhergesagt"]
    return (100 * richtig.groupby(tabelle["wahr"]).mean()).round(2)


def main():
    teacher = {split: pd.read_csv(ERGEBNISSE / f"teacher_{split}_vorhersagen.csv") for split in SPLITS}

    # Teacher als Vergleichszeile, seine Übereinstimmung mit sich selbst ist 100 %
    zeilen = [{"lauf": "teacher", "variante": "teacher", "seed": "", "split": split,
               **kennzahlen(teacher[split], teacher[split])} for split in SPLITS]
    je_klasse = {"teacher": genauigkeit_je_klasse(teacher["test"])}

    for variante in VARIANTEN:
        for seed in SEEDS:
            lauf = f"{variante}_lr0.0001_ep20_aug1_seed{seed}"
            modell = baue_modell("student")
            modell.load_state_dict(torch.load(ERGEBNISSE / f"{lauf}_bestes.pt"))
            modell = modell.to(GRAKA)
            modell.eval()
            for split in SPLITS:
                tabelle = vorhersagen(modell, split)
                tabelle.to_csv(ERGEBNISSE / f"{lauf}_{split}_vorhersagen.csv", index=False)
                zeilen.append({"lauf": lauf, "variante": variante, "seed": seed, "split": split,
                               **kennzahlen(tabelle, teacher[split])})
            je_klasse[lauf] = genauigkeit_je_klasse(tabelle)  # tabelle ist hier Test
            print(f"{lauf}: Test {zeilen[-1]['genauigkeit_prozent']:.2f} %")

    je_lauf = pd.DataFrame(zeilen).round(2)
    je_lauf.to_csv(ERGEBNISSE / "auswertung_je_lauf.csv", index=False)

    # std von pandas teilt durch n - 1; beim Teacher (nur ein Wert) bleibt sie leer
    je_variante = je_lauf.groupby(["split", "variante"], sort=False)[KENNZAHLEN].agg(["mean", "std"])
    je_variante.columns = [f"{kennzahl}_{'mittel' if art == 'mean' else 'std'}"
                           for kennzahl, art in je_variante.columns]
    je_variante = je_variante.round(2).reset_index()
    je_variante.to_csv(ERGEBNISSE / "auswertung_je_variante.csv", index=False)

    namen = list(lade_klassen())  # Position in der Liste = Klassennummer
    klassen_tabelle = pd.DataFrame(je_klasse)
    klassen_tabelle.insert(0, "klasse", [namen[k] for k in klassen_tabelle.index])
    klassen_tabelle.to_csv(ERGEBNISSE / "test_genauigkeit_je_klasse.csv", index=False)

    print("\nTest, Mittelwert ± Std über 3 Seeds:")
    for _, zeile in je_variante[je_variante["split"] == "test"].iterrows():
        werte = [f"{zeile[k + '_mittel']:.2f} ± {zeile[k + '_std']:.2f}" for k in KENNZAHLEN]
        print(f"{zeile['variante']:18} " + " | ".join(werte))
    print("Spalten: Top-1 | Macro-F1 | gleich wie Teacher | dabei Teacher richtig | dabei Teacher falsch")


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    main()
