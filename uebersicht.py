import pandas as pd

from train import ERGEBNISSE


def main():
    zeilen = []
    for datei in sorted(ERGEBNISSE.glob("*_epochen.csv")):
        epochen = pd.read_csv(datei)
        if epochen.empty:  # Lauf hat gerade erst begonnen
            continue
        # idxmax nimmt bei Gleichstand die frühere Epoche, wie das Speichern in train.py
        beste = epochen.loc[epochen["val_genauigkeit_prozent"].idxmax()]
        lauf = datei.name.removesuffix("_epochen.csv")
        # tau und alpha stehen im Lauf-Namen, z. B. kd_tau4_alpha0.5_lr...; ohne KD bleiben sie leer
        teile = lauf.split("_")
        zeilen.append({
            "lauf": lauf,
            "tau": next((t.removeprefix("tau") for t in teile if t.startswith("tau")), ""),
            "alpha": next((t.removeprefix("alpha") for t in teile if t.startswith("alpha")), ""),
            "val_genauigkeit_prozent": beste["val_genauigkeit_prozent"],
            "val_loss": beste["val_loss"],
            "beste_epoche_genauigkeit": int(beste["epoche"]),
            "beste_epoche_loss": int(epochen.loc[epochen["val_loss"].idxmin(), "epoche"]),
            "kd_teil_beste_epoche": beste["train_loss_kd"],
            "train_loss_ende": epochen["train_loss"].iloc[-1],
            "epochen": len(epochen),
        })
    tabelle = pd.DataFrame(zeilen)
    print(tabelle.to_string(index=False))
    tabelle.to_csv(ERGEBNISSE / "uebersicht.csv", index=False)


if __name__ == "__main__":
    main()
