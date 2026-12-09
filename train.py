import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.daten import FlugzeugDataset
from src.modelle import baue_modell, zaehle_trainierbare

GRAKA = "cuda"
BATCH = 32
WORKER = 4
SEED = 67
ERGEBNISSE = Path("ergebnisse")


def main(verfahren, lernrate, epochen, augmentierung, seed):
    name = f"{verfahren}_lr{lernrate:g}_ep{epochen}_aug{int(augmentierung)}_seed{seed}"
    modell_datei = ERGEBNISSE / f"{name}_bestes.pt"
    (ERGEBNISSE / "logs").mkdir(parents=True, exist_ok=True)
    # selbst in UTF-8 schreiben, Tee-Object der Windows PowerShell erzeugt UTF-16
    log = open(ERGEBNISSE / "logs" / f"{name}.log", "w", encoding="utf-8", buffering=1)
    tabelle = open(ERGEBNISSE / f"{name}_epochen.csv", "w", newline="", buffering=1)
    schreiber = csv.writer(tabelle)
    schreiber.writerow(["epoche", "train_loss", "train_loss_label", "train_loss_kd",
                        "val_loss", "val_genauigkeit_prozent", "sekunden", "gpu_speicher_gb"])

    def melde(text):
        print(text)
        log.write(text + "\n")

    torch.manual_seed(seed)  # steuert neuen Kopf, Batch-Reihenfolge und Augmentierung
    modell = baue_modell("student")
    mean = modell.pretrained_cfg["mean"]
    std = modell.pretrained_cfg["std"]
    melde(f"Lauf: {name}, trainierbare Parameter: {zaehle_trainierbare(modell):,}")
    melde(f"Normierung: mean {mean}, std {std}")
    modell = modell.to(GRAKA)

    train_daten = FlugzeugDataset("train", mean, std, augmentierung)
    val_daten = FlugzeugDataset("val", mean, std)
    train_loader = DataLoader(train_daten, batch_size=BATCH, shuffle=True,
                              num_workers=WORKER, persistent_workers=True)
    val_loader = DataLoader(val_daten, batch_size=BATCH,
                            num_workers=WORKER, persistent_workers=True)

    loss_funktion = torch.nn.CrossEntropyLoss()
    optimierer = torch.optim.AdamW(modell.parameters(), lr=lernrate)
    beste_genauigkeit = 0
    beste_epoche = 0
    bester_val_loss = float("inf")
    beste_epoche_loss = 0

    lauf_start = time.time()
    for epoche in range(1, epochen + 1):
        start = time.time()
        torch.cuda.reset_peak_memory_stats()

        modell.train()
        train_label = 0
        for bilder, klassen in train_loader:
            bilder = bilder.to(GRAKA)
            klassen = klassen.to(GRAKA)

            optimierer.zero_grad()
            ausgabe = modell(bilder)
            loss = loss_funktion(ausgabe, klassen)  #hier kommt der KD-Teil dazu
            loss.backward()
            optimierer.step()

            train_label += loss.item() * len(klassen)

        modell.eval()
        val_loss = 0
        val_richtig = 0
        with torch.no_grad():
            for bilder, klassen in val_loader:
                bilder = bilder.to(GRAKA)
                klassen = klassen.to(GRAKA)

                ausgabe = modell(bilder)
                val_loss += loss_funktion(ausgabe, klassen).item() * len(klassen)
                val_richtig += (ausgabe.argmax(dim=1) == klassen).sum().item()

        train_label = train_label / len(train_daten)
        val_loss = val_loss / len(val_daten)
        val_genauigkeit = 100 * val_richtig / len(val_daten)
        dauer = time.time() - start
        speicher = torch.cuda.max_memory_allocated() / 1024**3

        gespeichert = ""
        if val_genauigkeit > beste_genauigkeit:
            beste_genauigkeit = val_genauigkeit
            beste_epoche = epoche
            torch.save(modell.state_dict(), modell_datei)
            gespeichert = " *"
        if val_loss < bester_val_loss:
            bester_val_loss = val_loss
            beste_epoche_loss = epoche

        melde(
            f"Epoche {epoche}: Train Loss {train_label:.3f} (Label {train_label:.3f}, KD -) | "
            f"Val Loss {val_loss:.3f}, richtig {val_genauigkeit:.1f} % | "
            f"{dauer:.0f} s, {speicher:.2f} GB{gespeichert}"
        )
        # ohne KD ist der Train-Loss nur der Label-Teil, die KD-Spalte bleibt leer
        schreiber.writerow([epoche, round(train_label, 4), round(train_label, 4), "",
                            round(val_loss, 4), round(val_genauigkeit, 2), round(dauer), round(speicher, 2)])

    melde(f"bestes Modell (Val-Genauigkeit): Epoche {beste_epoche} ({beste_genauigkeit:.1f} %)")
    melde(f"beste Epoche nach Val-Loss: Epoche {beste_epoche_loss} ({bester_val_loss:.3f})")
    melde(f"Gesamtdauer: {(time.time() - lauf_start) / 60:.1f} min")
    log.close()
    tabelle.close()


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    # python train.py <verfahren> <lernrate> <epochen> <mit/ohne Augmentierung> [seed]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else SEED
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "mit", seed)
