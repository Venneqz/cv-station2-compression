import torch
import torch.nn.functional as F

from train import SEED, kd_loss


def main():
    torch.manual_seed(SEED)
    student = torch.randn(32, 100) * 3  # erfundene Ausgaben für 32 Bilder und 100 Klassen
    teacher = torch.randn(32, 100) * 3
    klassen = torch.randint(0, 100, (32,))
    tau = 4

    _, _, kd = kd_loss(student, student.clone(), klassen, tau, 0.5)
    print(f"Test 1, gleiche Ausgaben: KD-Teil {kd.item()} (soll genau 0 sein)")

    gesamt, _, _ = kd_loss(student, teacher, klassen, tau, 1.0)
    ohne_kd = F.cross_entropy(student, klassen)
    print(f"Test 2, alpha 1: {gesamt.item():.6f} gegen ohne KD {ohne_kd.item():.6f}, "
          f"genau gleich: {torch.equal(gesamt, ohne_kd)}")

    # Gegenprobe zu kl_div: KL je Bild von Hand ausrechnen, dann über den Batch mitteln
    _, _, kd = kd_loss(student, teacher, klassen, tau, 0.5)
    p_teacher = F.softmax(teacher / tau, dim=1)
    p_student = F.softmax(student / tau, dim=1)
    von_hand = (p_teacher * (p_teacher.log() - p_student.log())).sum(dim=1).mean()
    print(f"Gegenprobe, verschiedene Ausgaben: kl_div {kd.item():.6f}, von Hand {von_hand.item():.6f}")


if __name__ == "__main__":
    main()
