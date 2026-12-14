import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.daten import FlugzeugDataset
from src.modelle import lade_teacher
from train import BATCH, ERGEBNISSE, GRAKA, SEED, WORKER


def messe(teacher, split, augmentierung):
    daten = FlugzeugDataset(split, teacher.pretrained_cfg["mean"], teacher.pretrained_cfg["std"], augmentierung)
    loader = DataLoader(daten, batch_size=BATCH, num_workers=WORKER)
    richtig = 0
    sicherheit_tau1 = 0
    sicherheit_tau4 = 0
    with torch.no_grad():
        for bilder, klassen in loader:
            ausgabe = teacher(bilder.to(GRAKA)).cpu()
            richtig += (ausgabe.argmax(dim=1) == klassen).sum().item()
            # höchste Wahrscheinlichkeit je Bild, so wie der Student sie als Ziel sieht
            sicherheit_tau1 += F.softmax(ausgabe, dim=1).max(dim=1).values.sum().item()
            sicherheit_tau4 += F.softmax(ausgabe / 4, dim=1).max(dim=1).values.sum().item()
    return {
        "bilder": f"{split}, Augmentierung {'mit' if augmentierung else 'ohne'}",
        "genauigkeit_prozent": round(100 * richtig / len(daten), 2),
        "sicherheit_tau1": round(sicherheit_tau1 / len(daten), 3),
        "sicherheit_tau4": round(sicherheit_tau4 / len(daten), 3),
    }


def main():
    teacher = lade_teacher().to(GRAKA)
    torch.manual_seed(SEED)  # damit die zufälligen Ausschnitte bei jeder Messung gleich sind
    zeilen = [
        messe(teacher, "train", False),
        messe(teacher, "train", True),
        messe(teacher, "val", False),  # Vergleich: Bilder, die der Teacher nie gesehen hat
    ]
    tabelle = pd.DataFrame(zeilen)
    print(tabelle.to_string(index=False))
    tabelle.to_csv(ERGEBNISSE / "teacher_train_sicherheit.csv", index=False)


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    main()
