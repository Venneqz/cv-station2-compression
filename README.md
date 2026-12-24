# Station 2 – Compression (Deep Learning for Computer Vision, WS 2026/27)
**Abgabe-Repo** MIF-2.W - Deep Learning for Computer Vision WS2026/2027 Prof. Dr.-Ing. Jan Rexilius\
Mattis Wellenbüscher, Abgabe 24. Dez 2026\
Modellkompression eines Vision Transformers mittels Knowledge Distillation

Forschungsfrage: Wie stark lässt sich ein ViT mit Knowledge Distillation verkleinern, ohne viel Genauigkeit zu verlieren?

**Dazu zählt:**
- Übernahme des mit LoRA (r = 16) angepassten ViT-B/16 aus Station 1 als eingefrorener Teacher
- Auswahl einer deutlich kleineren ViT-Architektur als Student (ViT-S/16), Training mit und ohne Knowledge Distillation (KD)
- Lernraten-Vorversuch, KD-Raster über Temperatur τ und Gewicht α sowie dreifache Seed-Wiederholung
- Messung von Parametern, GFLOPs, Durchsatz, Latenz und Genauigkeit je Klasse
- Vergleich der Modelle – auch mit Ergebnissen aus Station 1
- Diskutieren Sie Ihre Ergebnisse

**Repo-Aufbau:**
| Datei / Ordner | Inhalt |
|---|---|
| `src/daten.py` | FGVC-Aircraft laden, 20-px-Streifen abschneiden, auf 224 × 224 skalieren, normieren, Trainings-Augmentierung |
| `src/modelle.py` | Teacher (`ViT-B/16` + LoRA r = 16 aus Station 1), Student (`ViT-S/16`) und `teacher_voll` bauen/laden |
| `sinnpruefung.py` | Vorab-Sinnprüfungen ohne Augmentierung: Anfangs-Loss auf Val (5,012) und Overfitting auf 65 Bildern |
| `teacher_pruefen.py` | Station-1-Teacher auf Val/Test prüfen (`teacher_*_vorhersagen.csv`, `teacher_kennzahlen.csv`) |
| `teacher_train_pruefen.py` | Genauigkeit und Softmax-Sicherheit des Teachers (`teacher_train_sicherheit.csv`) |
| `train.py` | Training des Students (ohne/mit KD), Vorversuch, KD-Raster und `teacher_voll`; speichert nach bester Validierungsgenauigkeit |
| `uebersicht.py` | Fasst alle `*_epochen.csv` in `ergebnisse/uebersicht.csv` zusammen |
| `auswerten.py` | Test-/Val-Auswertung der Hauptläufe über drei Seeds (`auswertung_je_*.csv`, `test_genauigkeit_je_klasse.csv`) |
| `vergleich_je_klasse.py` | Klassenvergleich, schwache Klassen (< 50 %), Familienfehler und Streudiagramm (`kd_gewinn_*`, `fehler_gleiche_familie.csv`) |
| `lernkurven.py` | Validierungskurven über drei Seeds (`ergebnisse/lernkurven_kd.pdf`) |
| `messen.py` | LoRA in Teacher einrechnen, FLOPs zählen, Durchsatz und Zeit je Bild messen (`messung.csv`) |
| `vergleich_station1.py` | Testet Student ohne Augmentierung (3 Seeds) und verbindet Station 1 und 2 (`vergleich_station1.csv`) |
| `teacher_voll_pruefen.py` | Wertet den voll feinjustierten Zusatz-Teacher auf Val/Test aus (`teacher_voll_*_kennzahlen.csv`) |
| `ergebnisse/` | Kennzahlen, Vorhersagen je Lauf, Abbildungen, `logs/` mit Trainingslogs (`*.pt` und `data/` über `.gitignore` ausgeschlossen) |

*(Benötigt aus `../station1-adaptation/`: `data/fgvc-aircraft-2013b/data/`, `ergebnisse/lora_r16_bestes.pt`, `ergebnisse/lora_r16_vorhersagen.csv`, `ergebnisse/ergebnisse.csv`.)*

**Verfahren und Namen in der Ausarbeitung:**
| Code | Ausarbeitung |
|---|---|
| `lora_r16` (Station 1) | Teacher (ViT-B/16 mit LoRA r = 16) |
| `ohne_kd` (`aug0`) | Student ohne KD / ohne Aug. (ViT-S/16) |
| `ohne_kd` (`aug1`) | Student ohne KD (mit Augmentierung) |
| `kd_tau4_alpha0.5` | Student mit KD (τ = 4, α = 0,5) |
| `kd_tau8_alpha0.1` | Student mit KD (τ = 8, α = 0,1) |
| `kd_tau*_alpha*` (Seed 67) | KD-Raster (Abschnitt 4.2, Anhang Tabelle 6) |
| `teacher_voll` | Ergänzung: Voll feinjustierter Teacher (Abschnitt 4.5) |

**Abgabeformat:**
1. PDF-Dokument max. 6 Seiten
   - Template für Format: https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)
2. Quellcode / Link auf Git-Repository
   - Trainingsbilder nicht in ILIAS hochladen

**AUSARBEITUNG FÜR STATION1/STATION2:**\
Die Ausarbeitungen für Station 1 und Station 2 müssen wie folgt aufgebaut sein:
- Abstract (ca. 100-150 Wörter)
- Einleitung (ca. ½ - ¾ Seite)
  - konkrete Beiträge der Arbeit
- Stand der Forschung (ca. ¾ - 1 Seite)
  - min. 5 wissenschaftliche Quellen
  - nur für die jeweilige Aufgabe relevante Arbeiten
- Methode (ca. 1 - 1½ Seiten)
  - Datensatz, Modelle, Parameter, …
- Ergebnisse (ca. 1 - 1½ Seiten)
- Diskussion (ca. 1 - 1½ Seiten)
- Referenzen (zählt nicht zu den 6 Seiten)
- Anhang soweit notwendig (zählt nicht zu den 6 Seiten)

**PROJEKT-CHECKLISTE**
- Terminmanagement
  - Roadmap, Arbeitspakete, Meilensteine
- Qualitätsmanagement
  - Anforderungen und Merkmale
- Risikomanagement
  - Beschreibung
  - Bewertung (Wahrscheinlichkeit & Auswirkung)
  - Aktion
