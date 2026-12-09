import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.daten import FlugzeugDataset, lade_klassen
from src.modelle import lade_teacher

GRAKA = "cuda"
BATCH = 32
WORKER = 4
ERGEBNISSE = Path("ergebnisse")
STATION1_VORHERSAGEN = Path("../station1-adaptation/ergebnisse/lora_r16_vorhersagen.csv")


def vorhersagen(teacher, split):
    daten = FlugzeugDataset(split, teacher.pretrained_cfg["mean"], teacher.pretrained_cfg["std"])
    loader = DataLoader(daten, batch_size=BATCH, num_workers=WORKER)
    wahr = []
    vorhergesagt = []
    zeiten = []
    with torch.no_grad():
        for bilder, klassen in loader:
            bilder = bilder.to(GRAKA)
            # die GPU rechnet asynchron, ohne synchronize misst die Uhr nur den Aufruf
            torch.cuda.synchronize()
            start = time.perf_counter()
            ausgabe = teacher(bilder)
            torch.cuda.synchronize()
            if len(klassen) == BATCH:  # der kleinere letzte Batch würde den Mittelwert verfälschen
                zeiten.append(time.perf_counter() - start)
            wahr += klassen.tolist()
            vorhergesagt += ausgabe.argmax(dim=1).cpu().tolist()
    return pd.DataFrame({"wahr": wahr, "vorhergesagt": vorhergesagt}), zeiten


def main():
    ERGEBNISSE.mkdir(exist_ok=True)
    teacher = lade_teacher().to(GRAKA)
    print(f"Normierung: mean {teacher.pretrained_cfg['mean']}, std {teacher.pretrained_cfg['std']}")

    genauigkeit = {}
    alle_zeiten = []
    for split in ["val", "test"]:
        tabelle, zeiten = vorhersagen(teacher, split)
        tabelle.to_csv(ERGEBNISSE / f"teacher_{split}_vorhersagen.csv", index=False)
        richtig = tabelle["wahr"] == tabelle["vorhergesagt"]
        genauigkeit[split] = 100 * richtig.mean()
        print(f"{split}: {genauigkeit[split]:.2f} % ({richtig.sum()} von {len(tabelle)})")
        alle_zeiten += zeiten[1:]  # im ersten Batch steckt das Aufwärmen der GPU

    test = tabelle
    alt = pd.read_csv(STATION1_VORHERSAGEN)
    gleich = ((alt["wahr"] == test["wahr"]) & (alt["vorhergesagt"] == test["vorhergesagt"])).sum()
    print(f"Gegenprobe Station 1: {gleich} von {len(alt)} Testvorhersagen gleich")

    namen = list(lade_klassen())  # Position in der Liste = Klassennummer
    je_klasse = (test["wahr"] == test["vorhergesagt"]).groupby(test["wahr"]).mean() * 100
    pd.DataFrame({
        "klasse": [namen[k] for k in je_klasse.index],
        "test_genauigkeit_prozent": je_klasse.round(2),
    }).to_csv(ERGEBNISSE / "teacher_genauigkeit_je_klasse.csv", index=False)

    ms_pro_batch = 1000 * sum(alle_zeiten) / len(alle_zeiten)
    print(f"Vorwärtslauf: {ms_pro_batch:.1f} ms pro Batch ({BATCH} Bilder)")
    pd.DataFrame([{
        "val_genauigkeit_prozent": round(genauigkeit["val"], 2),
        "test_genauigkeit_prozent": round(genauigkeit["test"], 2),
        "gleich_wie_station1": gleich,
        "ms_pro_batch": round(ms_pro_batch, 1),
        "batch": BATCH,
    }]).to_csv(ERGEBNISSE / "teacher_kennzahlen.csv", index=False)


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    main()
