import matplotlib.pyplot as plt
import pandas as pd

from src.daten import DATEN, lade_klassen, lade_liste
from train import ERGEBNISSE

SEEDS = [67, 68, 69]
OHNE_KD = "ohne_kd"
MIT_KD = "kd_tau4_alpha0.5"
BLAU = "#257de0"   # Gewinn
ROT = "#ec4647"    # Verlust
GRAU = "#c2c2c2"   # gleich, Nulllinie
TEXT = "#666666"


def laufname(variante, seed):
    return f"{variante}_lr0.0001_ep20_aug1_seed{seed}"


def lade_vorhersagen(variante, seed):
    return pd.read_csv(ERGEBNISSE / f"{laufname(variante, seed)}_test_vorhersagen.csv")


def schwache_klassen(teacher):
    # nur Klassen, in denen der Teacher unter 50 % liegt: woher kommt dort der KD-Gewinn?
    teacher_richtig = teacher["wahr"] == teacher["vorhergesagt"]
    je_klasse = teacher_richtig.groupby(teacher["wahr"]).mean()
    schwach = teacher["wahr"].isin(je_klasse[je_klasse < 0.5].index)
    print(f"\nKlassen mit Teacher unter 50 %: {(je_klasse < 0.5).sum()}, Testbilder darin: {schwach.sum()}")

    zeilen = []
    for name, maske in [("teacher_richtig", schwach & teacher_richtig), ("teacher_falsch", schwach & ~teacher_richtig)]:
        richtig = {}
        for variante in [OHNE_KD, MIT_KD]:
            # richtige Bilder je Seed zählen, dann über die Seeds mitteln
            treffer = 0
            for seed in SEEDS:
                tabelle = lade_vorhersagen(variante, seed)
                treffer += ((tabelle["wahr"] == tabelle["vorhergesagt"]) & maske).sum()
            richtig[variante] = treffer / len(SEEDS)
        gewinn = richtig[MIT_KD] - richtig[OHNE_KD]
        zeilen.append({
            "bilder": name,
            "anzahl": maske.sum(),
            "richtig_ohne_kd": round(richtig[OHNE_KD], 1),
            "richtig_mit_kd": round(richtig[MIT_KD], 1),
            "gewinn_bilder": round(gewinn, 1),
            "gewinn_prozentpunkte": round(100 * gewinn / maske.sum(), 2),
        })
    tabelle = pd.DataFrame(zeilen)
    print(tabelle.to_string(index=False))
    tabelle.to_csv(ERGEBNISSE / "kd_gewinn_schwache_klassen.csv", index=False)


def lade_familien():
    # Klassennummer -> Familie, über die Bildnummern der Testliste
    with open(DATEN / "images_family_test.txt", encoding="utf-8") as f:
        familie_je_bild = dict(zeile.strip().split(" ", 1) for zeile in f)
    klassen = lade_klassen()
    return {klassen[variante]: familie_je_bild[nummer] for nummer, variante in lade_liste("test")}


def familien_pruefung(familie, teacher):
    laeufe = [("teacher", "", teacher)]
    for variante in [OHNE_KD, MIT_KD]:
        for seed in SEEDS:
            laeufe.append((variante, seed, lade_vorhersagen(variante, seed)))

    zeilen = []
    for variante, seed, tabelle in laeufe:
        fehler = tabelle["wahr"] != tabelle["vorhergesagt"]
        gleiche_familie = tabelle["wahr"].map(familie) == tabelle["vorhergesagt"].map(familie)
        wie_teacher = fehler & (tabelle["vorhergesagt"] == teacher["vorhergesagt"])
        zeilen.append({
            "variante": variante,
            "seed": seed,
            "fehler": fehler.sum(),
            "fehler_gleiche_familie_prozent": 100 * gleiche_familie[fehler].mean(),
            "fehler_wie_teacher": wie_teacher.sum(),
            "wie_teacher_gleiche_familie_prozent": 100 * gleiche_familie[wie_teacher].mean(),
        })
    return pd.DataFrame(zeilen)


def balken(tabelle):
    # nur die 10 größten Gewinne und die 10 größten Verluste (tabelle ist absteigend sortiert)
    auswahl = pd.concat([tabelle.head(10), tabelle.tail(10)])
    farben = [BLAU if g > 0 else ROT if g < 0 else GRAU for g in auswahl["gewinn"]]
    fig, ax = plt.subplots(figsize=(4.9, 5.3))
    ax.barh(range(len(auswahl)), auswahl["gewinn"], color=farben, height=0.8)
    ax.axvline(0, color=GRAU, linewidth=0.8)
    ax.set_yticks(range(len(auswahl)))
    ax.set_yticklabels(auswahl["klasse"], fontsize=8, color=TEXT)
    ax.invert_yaxis()  # barh zeichnet von unten nach oben: größter Gewinn soll oben stehen
    ax.set_xlabel("Genauigkeit mit KD − ohne KD (Prozentpunkte)", color=TEXT)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ERGEBNISSE / "kd_gewinn_je_klasse.pdf", bbox_inches="tight")
    plt.close(fig)


def punkte(tabelle):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.scatter(tabelle["teacher"], tabelle["gewinn"], s=16, color=BLAU, edgecolors="white", linewidths=0.5)
    ax.axhline(0, color=GRAU, linewidth=0.8)
    ax.set_xlabel("Genauigkeit des Teachers (%)", color=TEXT)
    ax.set_ylabel("KD-Gewinn (Prozentpunkte)", color=TEXT)
    ax.grid(color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ERGEBNISSE / "kd_gewinn_gegen_teacher.pdf")
    plt.close(fig)


def main():
    je_klasse = pd.read_csv(ERGEBNISSE / "test_genauigkeit_je_klasse.csv")
    # je über die 3 Seeds mitteln: ein Bild sind etwa 3 Punkte einer Klasse
    tabelle = pd.DataFrame({
        "klasse": je_klasse["klasse"],
        "teacher": je_klasse["teacher"],
        "ohne_kd": je_klasse[[laufname(OHNE_KD, s) for s in SEEDS]].mean(axis=1),
        "mit_kd": je_klasse[[laufname(MIT_KD, s) for s in SEEDS]].mean(axis=1),
    })
    tabelle["gewinn"] = (tabelle["mit_kd"] - tabelle["ohne_kd"]).round(2)
    tabelle = tabelle.sort_values("gewinn", ascending=False).round(2)
    tabelle.to_csv(ERGEBNISSE / "kd_gewinn_je_klasse.csv", index=False)

    besser = (tabelle["gewinn"] > 0).sum()
    schlechter = (tabelle["gewinn"] < 0).sum()
    print(f"Klassen mit KD besser: {besser}, schlechter: {schlechter}, gleich: {100 - besser - schlechter}")
    print(f"Korrelation Teacher-Genauigkeit und KD-Gewinn: r = {tabelle['teacher'].corr(tabelle['gewinn']):.2f}")
    print("\nGrößter Gewinn:")
    print(tabelle.head(5).to_string(index=False))
    print("\nGrößter Verlust:")
    print(tabelle.tail(5).to_string(index=False))

    balken(tabelle)
    punkte(tabelle)

    teacher = pd.read_csv(ERGEBNISSE / "teacher_test_vorhersagen.csv")
    schwache_klassen(teacher)

    familien = familien_pruefung(lade_familien(), teacher)
    familien.round(2).to_csv(ERGEBNISSE / "fehler_gleiche_familie.csv", index=False)
    mittel = familien.groupby("variante", sort=False).mean(numeric_only=True).drop(columns="seed", errors="ignore")
    print("\nFehler in derselben Familie (Mittel über die Seeds):")
    print(mittel.round(2).to_string())


if __name__ == "__main__":
    main()
