import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.daten import FlugzeugDataset
from src.modelle import baue_modell, lade_teacher, zaehle_trainierbare

GRAKA = "cuda"
BATCH = 32
WORKER = 4
SEED = 67
ERGEBNISSE = Path("ergebnisse")


def kd_loss(student_ausgabe, teacher_ausgabe, klassen, tau, alpha):
    label = F.cross_entropy(student_ausgabe, klassen)
    # kl_div(Student, Teacher): erst die Log-Wahrscheinlichkeiten des Student, dann das Ziel.
    # batchmean teilt durch die Batchgröße, "mean" würde zusätzlich durch die 100 Klassen teilen
    kd = F.kl_div(F.log_softmax(student_ausgabe / tau, dim=1),
                  F.log_softmax(teacher_ausgabe / tau, dim=1),
                  reduction="batchmean", log_target=True)
    return alpha * label + (1 - alpha) * kd, label, kd


def main(verfahren, lernrate, epochen, augmentierung, seed, tau=None, alpha=None, teacher_datei=None):
    kd_name = f"_tau{tau:g}_alpha{alpha:g}" if verfahren == "kd" else ""
    if teacher_datei:  # anderer Teacher als Station 1: steht im Namen, damit nichts überschrieben wird
        kd_name += "_teacher-" + Path(teacher_datei).stem.removesuffix("_bestes")
    name = f"{verfahren}{kd_name}_lr{lernrate:g}_ep{epochen}_aug{int(augmentierung)}_seed{seed}"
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

    teacher = None
    if verfahren == "kd":
        # vor dem Seed laden: der Bau des Teachers verbraucht Zufallszahlen (Kopf, LoRA)
        teacher = lade_teacher(teacher_datei).to(GRAKA)
        melde(f"Teacher geladen ({teacher_datei or 'Station 1'}), tau {tau:g}, alpha {alpha:g}")

    torch.manual_seed(seed)  # steuert neuen Kopf, Batch-Reihenfolge und Augmentierung
    # teacher_voll trainiert den ViT-B selbst, alle anderen Verfahren den Student
    modell = baue_modell("teacher_voll" if verfahren == "teacher_voll" else "student")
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

        modell.train()  # nur der Student, der Teacher bleibt im eval-Modus
        train_loss = 0
        train_label = 0
        train_kd = 0
        for bilder, klassen in train_loader:
            bilder = bilder.to(GRAKA)
            klassen = klassen.to(GRAKA)

            optimierer.zero_grad()
            ausgabe = modell(bilder)
            if teacher is None:
                loss = label = loss_funktion(ausgabe, klassen)
            else:
                with torch.no_grad():
                    teacher_ausgabe = teacher(bilder)  # derselbe augmentierte Batch
                loss, label, kd = kd_loss(ausgabe, teacher_ausgabe, klassen, tau, alpha)
                train_kd += kd.item() * len(klassen)
            loss.backward()
            optimierer.step()

            train_loss += loss.item() * len(klassen)
            train_label += label.item() * len(klassen)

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

        train_loss = train_loss / len(train_daten)
        train_label = train_label / len(train_daten)
        train_kd = train_kd / len(train_daten)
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

        # ohne KD bleibt die KD-Spalte leer
        kd_text = f"{train_kd:.3f}" if teacher else "-"
        kd_wert = round(train_kd, 4) if teacher else ""
        melde(
            f"Epoche {epoche}: Train Loss {train_loss:.3f} (Label {train_label:.3f}, KD {kd_text}) | "
            f"Val Loss {val_loss:.3f}, richtig {val_genauigkeit:.1f} % | "
            f"{dauer:.0f} s, {speicher:.2f} GB{gespeichert}"
        )
        schreiber.writerow([epoche, round(train_loss, 4), round(train_label, 4), kd_wert,
                            round(val_loss, 4), round(val_genauigkeit, 2), round(dauer), round(speicher, 2)])

    melde(f"bestes Modell (Val-Genauigkeit): Epoche {beste_epoche} ({beste_genauigkeit:.1f} %)")
    melde(f"beste Epoche nach Val-Loss: Epoche {beste_epoche_loss} ({bester_val_loss:.3f})")
    melde(f"Gesamtdauer: {(time.time() - lauf_start) / 60:.1f} min")
    log.close()
    tabelle.close()


# Pflicht bei num_workers > 0 unter Windows: die Helfer importieren diese Datei neu
if __name__ == "__main__":
    # python train.py ohne_kd|teacher_voll <lernrate> <epochen> <mit/ohne Augmentierung> [seed]
    # python train.py kd <lernrate> <epochen> <mit/ohne Augmentierung> <tau> <alpha> [seed] [teacher-datei]
    verfahren = sys.argv[1]
    tau = alpha = None
    rest = sys.argv[5:]
    if verfahren == "kd":
        tau, alpha = float(rest[0]), float(rest[1])
        rest = rest[2:]
    seed = int(rest[0]) if rest else SEED
    teacher_datei = rest[1] if len(rest) > 1 else None
    main(verfahren, float(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "mit", seed, tau, alpha, teacher_datei)
