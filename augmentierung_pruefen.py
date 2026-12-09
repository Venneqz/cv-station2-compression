from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.daten import FlugzeugDataset

SEED = 67
ERGEBNISSE = Path("ergebnisse")
BILDER = range(0, 3334, 556)  # 6 Trainingsbilder quer durch die Liste
VARIANTEN = 3  # augmentierte Fassungen je Bild


def main():
    ERGEBNISSE.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    # lade_bild normiert nicht, darum braucht das Raster keine Normierung
    ohne = FlugzeugDataset("train", None, None)
    mit = FlugzeugDataset("train", None, None, augmentierung=True)

    _, felder = plt.subplots(len(BILDER), 1 + VARIANTEN, figsize=(6, 1.5 * len(BILDER)))
    for zeile, i in zip(felder, BILDER):
        zeile[0].imshow(ohne.lade_bild(i)[0])
        zeile[0].set_title("ohne", fontsize=8)
        for feld in zeile[1:]:
            feld.imshow(mit.lade_bild(i)[0])
            feld.set_title("mit", fontsize=8)
        for feld in zeile:
            feld.axis("off")
    plt.savefig(ERGEBNISSE / "augmentierung_raster.png", bbox_inches="tight", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
