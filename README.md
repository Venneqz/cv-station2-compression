# Station 2 – Compression (Deep Learning for Computer Vision, WS 2026/27)

**Abgabe-Repo:** MIF-2.W – Deep Learning for Computer Vision WS 2026/2027, Prof. Dr.-Ing. Jan Rexilius  
**Autor:** Mattis Wellenbüscher, Abgabe 24. Dez 2026

**Leitfrage:** Wie stark lässt sich ein ViT mit Knowledge Distillation verkleinern, ohne viel Genauigkeit zu verlieren?

---

## Voraussetzungen & Umgebung

- **Umgebung (Windows, AMD Radeon RX 9070 XT):** Python 3.12.10, PyTorch `2.9.1+rocm7.2.1`, `timm` `1.0.31`, Pillow `13.0.0`, `matplotlib` `3.11.2`, `pandas` `3.1.0`, `numpy` `2.5.4`, `scikit-learn` `1.9.1`.
- **Benötigte Dateien aus Station 1 (`../station1-adaptation/`):**
  - `data/fgvc-aircraft-2013b/data/` – FGVC-Aircraft-Bilder und Split-Listen (`src/daten.py`, `vergleich_je_klasse.py`)
  - `ergebnisse/lora_r16_bestes.pt` – eingefrorener Teacher aus Station 1 (`src/modelle.py`)
  - `ergebnisse/lora_r16_vorhersagen.csv` – Gegenprobe der Teacher-Vorhersagen (`teacher_pruefen.py`)
  - `ergebnisse/ergebnisse.csv` – Station-1-Ergebnisse für den Modellvergleich (`vergleich_station1.py`)

---

## Repo-Aufbau

| Datei / Ordner | Inhalt & erzeugte Ausgaben | Bezug in der Arbeit |
|---|---|---|
| `src/daten.py` | Lädt FGVC-Aircraft, schneidet 20 px Signaturstreifen ab, skaliert bikubisch auf $224 \times 224$, normiert und augmentiert im Training | Abschnitt 3.1 |
| `src/modelle.py` | Baut Teacher (`ViT-B/16` + LoRA $r = 16$), Student (`ViT-S/16`) und `teacher_voll` | Abschnitt 3.2 |
| `sinnpruefung.py` | Vorab-Sinnprüfungen: Anfangs-Loss auf Val (`5,012`) und Overfitting auf 65 Bildern (`100 %` ab Epoche 8) | Abschnitt 3.4 |
| `teacher_pruefen.py` | Prüft den Station-1-Teacher auf Val/Test (`teacher_*_vorhersagen.csv`, `teacher_kennzahlen.csv`) | Abschnitt 3.2, 4.1 |
| `teacher_train_pruefen.py` | Misst Genauigkeit und Softmax-Sicherheit des Teachers (`teacher_train_sicherheit.csv`) | Tabelle 11 |
| `train.py` | Training des Students (ohne/mit KD), LR-Vorversuch, KD-Raster und `teacher_voll` (`*_epochen.csv`, `logs/*.log`, Gewichte lokal als `*.pt`) | Abschnitt 3.4, 4.5 |
| `uebersicht.py` | Fasst alle `*_epochen.csv` in `ergebnisse/uebersicht.csv` zusammen | Tabellen 3, 5, 7 |
| `auswerten.py` | Wertet die Hauptläufe (3 Seeds) aus (`auswertung_je_lauf.csv`, `auswertung_je_variante.csv`, `test_genauigkeit_je_klasse.csv`) | Tabellen 1, 8, 9 |
| `vergleich_je_klasse.py` | Klassenvergleich, schwache Klassen (`< 50 %`), Familienfehler (`kd_gewinn_*.csv/.pdf`, `fehler_gleiche_familie.csv`) | Abbildungen 2, 4; Tabellen 10, 12 |
| `lernkurven.py` | Erzeugt Validierungskurven über 3 Seeds (`ergebnisse/lernkurven_kd.pdf`) | Abbildung 1 |
| `messen.py` | Verschmilzt LoRA in den Teacher, zählt Matrixprodukt-/Faltungs-FLOPs (`FlopCounterMode`), misst Durchsatz & Zeit je Bild (`messung.csv`) | Abschnitt 3.5; Tabelle 1 |
| `vergleich_station1.py` | Testet `Student ohne Aug.` und verbindet Station 1 & 2 (`vergleich_station1.csv`) | Tabellen 2, 4 |
| `teacher_voll_pruefen.py` | Wertet den voll feinjustierten Zusatz-Teacher auf Val/Test aus (`teacher_voll_*_kennzahlen.csv`) | Abschnitt 4.5 |
| `ergebnisse/` | Logs (`logs/`), CSVs und Abbildungen; `*.pt`-Checkpoints und Trainingsbilder liegen per `.gitignore` nicht im Repo | – |

---

## Starten (Reihenfolge aus dem Repo-Ordner)

1. **Vorab-Checks:**
   ```bash
   python sinnpruefung.py
   python teacher_pruefen.py
   python teacher_train_pruefen.py
   ```
   *(Hinweis: `sinnpruefung.py` gibt Anfangs-Loss und Overfit-Verlauf direkt auf der Konsole aus; eine separate Logdatei in `ergebnisse/logs/` existiert dazu nicht.)*

2. **Training (`train.py`):**
   ```bash
   # Lernraten-Vorversuch (5 Epochen, ohne KD, ohne Aug., Seed 67; LR: 1e-5, 3e-5, 1e-4, 3e-4)
   python train.py ohne_kd <lernrate> 5 ohne 67

   # Student ohne Augmentierung (Seeds 67, 68, 69)
   python train.py ohne_kd 1e-4 20 ohne <seed>

   # KD-Raster (Seed 67)
   python train.py kd 1e-4 20 mit <tau> <alpha> 67

   # Hauptläufe (Seeds 67, 68, 69)
   python train.py ohne_kd 1e-4 20 mit <seed>
   python train.py kd 1e-4 20 mit 4 0.5 <seed>
   python train.py kd 1e-4 20 mit 8 0.1 <seed>

   # Zusatzlauf Abschnitt 4.5 (Seed 67)
   python train.py teacher_voll 3e-5 20 mit 67
   python train.py kd 1e-4 20 mit 4 0.5 67 ergebnisse/teacher_voll_lr3e-05_ep20_aug1_seed67_bestes.pt
   ```

3. **Auswertung und Abbildungen:**
   ```bash
   python uebersicht.py
   python auswerten.py
   python vergleich_je_klasse.py
   python lernkurven.py
   python messen.py
   python vergleich_station1.py
   python teacher_voll_pruefen.py ergebnisse/teacher_voll_lr3e-05_ep20_aug1_seed67_bestes.pt
   ```

---

## Hinweise zu Kennzahlen und Abbildungen

- **Herleitung von 45,30 % und 43,59 % (Abschnitt 4.4):** Auf den 1.189 Testbildern, bei denen `ergebnisse/teacher_test_vorhersagen.csv` falsch liegt, stammen diese Werte aus dem Mittel über alle drei Seeds von `ohne_kd_lr0.0001_ep20_aug1_seed*_test_vorhersagen.csv` (43,59 %) bzw. `kd_tau4_alpha0.5_lr0.0001_ep20_aug1_seed*_test_vorhersagen.csv` (45,30 %). Sie werden nicht separat von `auswerten.py` ausgegeben.
- **Bildnummern zu Abbildung 3 (`images_variant_test.txt`, 0-basierter Index):**
  - `(a)` `0256997.jpg` (`767-300`, Zeile 590)
  - `(b)` `1586117.jpg` (`E-190`, Zeile 2193)
  - `(c)` `0072369.jpg` (`737-500`, Zeile 166)
  - `(d)` `2218546.jpg` (`737-900`, Zeile 330)
