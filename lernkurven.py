import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from train import ERGEBNISSE

SEEDS = [67, 68, 69]
# Variante, Beschriftung, Farbe, Strichmuster (zweites Merkmal neben der Farbe, auch für Schwarzweißdruck)
VARIANTEN = [
    ("ohne_kd", "ohne KD", "#257de0", "-"),
    ("kd_tau4_alpha0.5", "KD, τ = 4, α = 0,5", "#f47230", "--"),
    ("kd_tau8_alpha0.1", "KD, τ = 8, α = 0,1", "#00b894", ":"),
]
SPALTEN = [
    ("val_genauigkeit_prozent", "Validierungsgenauigkeit (%)"),
    ("val_loss", "Validierungsverlust (Kreuzentropie)"),
]
TEXT = "#666666"


def main():
    fig, felder = plt.subplots(1, 2, figsize=(10, 4))
    for variante, beschriftung, farbe, muster in VARIANTEN:
        laeufe = pd.concat([pd.read_csv(ERGEBNISSE / f"{variante}_lr0.0001_ep20_aug1_seed{s}_epochen.csv")
                            for s in SEEDS])
        je_epoche = laeufe.groupby("epoche")
        for feld, (spalte, _) in zip(felder, SPALTEN):
            # Linie: Mittelwert der 3 Seeds, Band: Minimum bis Maximum
            feld.fill_between(je_epoche[spalte].min().index, je_epoche[spalte].min(), je_epoche[spalte].max(),
                              color=farbe, alpha=0.15, linewidth=0)
            feld.plot(je_epoche[spalte].mean(), color=farbe, linestyle=muster, linewidth=2, label=beschriftung)

    for feld, (_, achse) in zip(felder, SPALTEN):
        feld.set_xlabel("Epoche", color=TEXT)
        feld.set_ylabel(achse, color=TEXT)
        feld.set_xticks([1, 5, 10, 15, 20])
        feld.grid(color="#e7e7e7", linewidth=0.6)
        feld.set_axisbelow(True)
        feld.spines[["top", "right"]].set_visible(False)
    felder[0].legend(frameon=False)
    felder[1].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
    fig.tight_layout()
    fig.savefig(ERGEBNISSE / "lernkurven_kd.pdf")


if __name__ == "__main__":
    main()
