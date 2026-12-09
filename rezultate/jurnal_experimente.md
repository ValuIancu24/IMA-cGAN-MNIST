# Jurnal de experimente

Mediu: m1 pe Google Colab, restul pe Kaggle, T4 GPU in ambele cazuri. Python 3.13.16,
TensorFlow 2.21.0, Keras 3.13.2, aceleasi versiuni pe ambele platforme.

| ID | Data | Model | Epoci | Batch | LR (G / D) | Durata | FID | Acuratete conditionare | Observatii |
|----|------|-------|-------|-------|------------|--------|-----|------------------------|------------|
| m1 | 08.12.2026 | GAN dense, neconditionat | 50 | 128 | 2e-4 / 2e-4 | 5.6 min | - | - | cifre recognoscibile, toate cele 10 clase prezente |
| m2 | 09.12.2026 | cGAN dense | 50 | 128 | 2e-4 / 2e-4 | 4.8 min | - | - | toate cele 10 randuri contin cifra ceruta |

## Note pe rulari

### m1 — GAN dense

Seed 42. Pierderi finale: d_loss 0.6737, g_loss 0.7633, amandoua in jurul valorii de
echilibru log 2 = 0.693. Epoca 1 e singura iesita din rand (d_loss 0.30, g_loss 2.36),
dupa care se stabilizeaza. Curbele sunt plate de pe la epoca 20.

Fara mode collapse. Cateva imagini amorfe si zgomot izolat pe fundalul negru. Clasa
generata nu poate fi aleasa.

Figuri pe Drive in `IMA-cGAN/figuri/`: grile la epocile 0, 1, 5, 10, 25, 50 si curba de
pierdere. Greutati in `IMA-cGAN/checkpoints/m1_gan_dense_generator.keras`.

### m2 — cGAN dense

Prima rulare pe Kaggle. Seed 42, aceiasi hiperparametri ca la m1, singura diferenta e
eticheta data ambelor retele.

Pierderi finale: d_loss 0.6855, g_loss 0.7271. Discriminatorul da imaginilor generate
scorul exp(-0.7271) = 0.48, deci nu le mai separa de cele reale. Mai aproape de echilibru
decat m1 (0.466). Epoca 1 iar iese din rand (g_loss 2.93), apoi un varf mic la epoca 5
(1.19) si convergenta de pe la epoca 25.

Grila de la epoca 50: toate cele 10 randuri contin numai cifra ceruta, conditionarea
functioneaza. Zgomotul izolat de pe fundal e in continuare prezent, ca la m1.

Arhiva descarcata local: `m2_cgan_dense.zip`.
