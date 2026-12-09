from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Bilder liegen nur einmal, im Repo von Station 1
DATEN = Path("../station1-adaptation/data/fgvc-aircraft-2013b/data")
SPIEGELN = 0.5
MIN_AUSSCHNITT = 0.9  # Seitenlänge des zufälligen Ausschnitts: 90 bis 100 % des Bildes


def lade_liste(split):
    with open(DATEN / f"images_variant_{split}.txt", encoding="utf-8") as f:
        # nur am ersten Leerzeichen trennen, Namen wie "BAE 146-200" enthalten selbst eins
        return [zeile.strip().split(" ", 1) for zeile in f]


def lade_klassen():
    with open(DATEN / "variants.txt", encoding="utf-8") as f:
        return {zeile.strip(): nummer for nummer, zeile in enumerate(f)}


def zufaellig_veraendern(bild):
    # torch-Zufall: der DataLoader leitet ihn in jedem Worker aus dem Seed des Hauptprozesses ab
    if torch.rand(1).item() < SPIEGELN:
        bild = bild.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    breite, hoehe = bild.size
    # ein Faktor für Breite und Höhe: nur zoomen, das Seitenverhältnis bleibt
    faktor = MIN_AUSSCHNITT + (1 - MIN_AUSSCHNITT) * torch.rand(1).item()
    neue_breite = int(breite * faktor)
    neue_hoehe = int(hoehe * faktor)
    links = torch.randint(0, breite - neue_breite + 1, (1,)).item()
    oben = torch.randint(0, hoehe - neue_hoehe + 1, (1,)).item()
    return bild.crop((links, oben, links + neue_breite, oben + neue_hoehe))


class FlugzeugDataset(Dataset):
    def __init__(self, split, mean, std, augmentierung=False):  # split: "train", "val" oder "test"
        self.paare = lade_liste(split)
        self.klassen = lade_klassen()
        self.augmentierung = augmentierung
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def __len__(self):
        return len(self.paare)

    def lade_bild(self, i):
        nummer, klasse = self.paare[i]
        bild = Image.open(DATEN / "images" / f"{nummer}.jpg").convert("RGB")
        breite, hoehe = bild.size
        bild = bild.crop((0, 0, breite, hoehe - 20))  # Fotografen-Signatur: untere 20 Pixel
        if self.augmentierung:
            bild = zufaellig_veraendern(bild)
        return bild.resize((224, 224)), self.klassen[klasse]

    def __getitem__(self, i):
        bild, klasse = self.lade_bild(i)
        return self.tensor_transform(bild), klasse
