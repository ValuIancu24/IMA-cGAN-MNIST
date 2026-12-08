# Jurnal de experimente

Mediu: Google Colab, T4 GPU. Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2.

| ID | Data | Model | Epoci | Batch | LR (G / D) | Durata | FID | Acuratete conditionare | Observatii |
|----|------|-------|-------|-------|------------|--------|-----|------------------------|------------|
| m1 | 08.12.2026 | GAN dense, neconditionat | 50 | 128 | 2e-4 / 2e-4 | 5.6 min | - | - | cifre recognoscibile, toate cele 10 clase prezente |

## Note pe rulari

### m1 — GAN dense

Seed 42. Pierderi finale: d_loss 0.6737, g_loss 0.7633, amandoua in jurul valorii de
echilibru log 2 = 0.693. Epoca 1 e singura iesita din rand (d_loss 0.30, g_loss 2.36),
dupa care se stabilizeaza. Curbele sunt plate de pe la epoca 20.

Fara mode collapse. Cateva imagini amorfe si zgomot izolat pe fundalul negru. Clasa
generata nu poate fi aleasa.

Figuri pe Drive in `IMA-cGAN/figuri/`: grile la epocile 0, 1, 5, 10, 25, 50 si curba de
pierdere. Greutati in `IMA-cGAN/checkpoints/m1_gan_dense_generator.keras`.
