import statistics
import time

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.modelle import baue_modell, lade_teacher
from train import BATCH, ERGEBNISSE, GRAKA

AUFWAERMEN = 10
RUNDEN = 50
WIEDERHOLUNGEN = 3


def lora_einrechnen(teacher):
    # W' = W + (A @ B * skala)^T: gleiche Ausgabe, aber wieder ein normales Linear wie im Original-ViT
    with torch.no_grad():
        for block in teacher.blocks:
            for name in ["qkv", "proj"]:
                lora = getattr(block.attn, name)
                lora.original.weight += (lora.A @ lora.B * lora.skala).T
                setattr(block.attn, name, lora.original)
    return teacher


def zaehle_flops(modell):
    # auf der CPU zählen: auf der AMD-GPU beendet sich der Prozess danach nicht
    # fused_attn aus: sonst übersieht der Zähler die beiden Matrixprodukte der Attention
    for block in modell.blocks:
        block.attn.fused_attn = False
    with torch.no_grad(), FlopCounterMode(display=False) as zaehler:
        modell(torch.randn(1, 3, 224, 224))
    for block in modell.blocks:
        block.attn.fused_attn = True
    return zaehler.get_total_flops()  # zählt Multiplikation + Addition als 2 FLOPs


def bilder_pro_sekunde(modell, batch):
    # Zufallsbilder reichen: der Inhalt ändert die Rechenzeit nicht
    bilder = torch.randn(batch, 3, 224, 224, device=GRAKA)
    with torch.no_grad():
        for _ in range(AUFWAERMEN):
            modell(bilder)
        # GPU rechnet asynchron, ohne synchronize misst die Uhr nur das Abschicken
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(RUNDEN):
            modell(bilder)
        torch.cuda.synchronize()
    return RUNDEN * batch / (time.perf_counter() - start)


def main():
    teacher = lade_teacher()
    bild = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        vorher = teacher(bild)
        lora_einrechnen(teacher)
        nachher = teacher(bild)
    print(f"LoRA eingerechnet, größte Abweichung der Ausgaben: {(vorher - nachher).abs().max().item():.2e}")

    student = baue_modell("student")
    student.eval()
    modelle = {"teacher": teacher, "student": student}
    flops = {name: zaehle_flops(modell) for name, modell in modelle.items()}
    for modell in modelle.values():
        modell.to(GRAKA)

    # abwechselnd messen, damit Schwankungen der GPU beide Modelle gleich treffen
    durchsatz = {name: [] for name in modelle}
    latenz = {name: [] for name in modelle}
    for _ in range(WIEDERHOLUNGEN):
        for name, modell in modelle.items():
            durchsatz[name].append(bilder_pro_sekunde(modell, BATCH))
            latenz[name].append(1000 / bilder_pro_sekunde(modell, 1))

    zeilen = []
    for name, modell in modelle.items():
        parameter = sum(p.numel() for p in modell.parameters())
        zeilen.append({
            "modell": name,
            "parameter": parameter,
            "groesse_mb": round(parameter * 4 / 1e6, 1),  # fp32: 4 Byte je Parameter
            "gflops": round(flops[name] / 1e9, 2),
            "bilder_pro_sekunde": round(statistics.median(durchsatz[name]), 1),
            "latenz_ms_batch1": round(statistics.median(latenz[name]), 2),
        })
    tabelle = pd.DataFrame(zeilen)
    tabelle["gmacs"] = (tabelle["gflops"] / 2).round(2)

    t, s = tabelle.iloc[0], tabelle.iloc[1]
    print(tabelle.to_string(index=False))
    print(f"\nFaktor Teacher/Student: Parameter {t.parameter / s.parameter:.2f}, MB {t.groesse_mb / s.groesse_mb:.2f}, "
          f"FLOPs {t.gflops / s.gflops:.2f}, Durchsatz (Student/Teacher) {s.bilder_pro_sekunde / t.bilder_pro_sekunde:.2f}, "
          f"Latenz {t.latenz_ms_batch1 / s.latenz_ms_batch1:.2f}")
    print(f"Einzelwerte Durchsatz: {durchsatz}")
    tabelle.to_csv(ERGEBNISSE / "messung.csv", index=False)


if __name__ == "__main__":
    main()
