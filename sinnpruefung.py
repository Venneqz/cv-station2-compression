import math

import torch
from torch.utils.data import DataLoader, Subset

from src.daten import FlugzeugDataset
from src.modelle import baue_modell
from train import BATCH, GRAKA, SEED, WORKER

ANZAHL_BILDER = 65
LERNRATE = 1e-4  # nur für diesen Test, die echte Lernrate kommt aus Schritt 6
EPOCHEN = 30


def main():
    torch.manual_seed(SEED)
    modell = baue_modell("student").to(GRAKA)
    mean = modell.pretrained_cfg["mean"]
    std = modell.pretrained_cfg["std"]
    loss_funktion = torch.nn.CrossEntropyLoss()

    # 1. Anfangs-Loss: der Kopf ist zufällig, also fast gleich verteilt über 100 Klassen
    val_daten = FlugzeugDataset("val", mean, std)
    val_loader = DataLoader(val_daten, batch_size=BATCH, num_workers=WORKER)
    modell.eval()
    val_loss = 0
    with torch.no_grad():
        for bilder, klassen in val_loader:
            ausgabe = modell(bilder.to(GRAKA))
            val_loss += loss_funktion(ausgabe, klassen.to(GRAKA)).item() * len(klassen)
    print(f"Val-Loss vor dem Training: {val_loss / len(val_daten):.3f} "
          f"(erwartet etwa ln 100 = {math.log(100):.3f})")

    # 2. Overfitten auf wenigen Bildern, ohne Augmentierung
    train_daten = FlugzeugDataset("train", mean, std)
    # gleichmäßig verteilt, weil die Liste nach Klasse sortiert ist: die ersten 65 wären nur 2 Klassen
    auswahl = range(0, len(train_daten), len(train_daten) // ANZAHL_BILDER)[:ANZAHL_BILDER]
    wenige = Subset(train_daten, auswahl)
    loader = DataLoader(wenige, batch_size=BATCH, shuffle=True,
                        num_workers=WORKER, persistent_workers=True)
    optimierer = torch.optim.AdamW(modell.parameters(), lr=LERNRATE)
    modell.train()
    for epoche in range(1, EPOCHEN + 1):
        train_loss = 0
        richtig = 0
        for bilder, klassen in loader:
            bilder = bilder.to(GRAKA)
            klassen = klassen.to(GRAKA)

            optimierer.zero_grad()
            ausgabe = modell(bilder)
            loss = loss_funktion(ausgabe, klassen)
            loss.backward()
            optimierer.step()

            train_loss += loss.item() * len(klassen)
            richtig += (ausgabe.argmax(dim=1) == klassen).sum().item()
        print(f"Epoche {epoche}: Loss {train_loss / ANZAHL_BILDER:.3f}, "
              f"richtig {100 * richtig / ANZAHL_BILDER:.1f} % ({richtig} von {ANZAHL_BILDER})")


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    main()
