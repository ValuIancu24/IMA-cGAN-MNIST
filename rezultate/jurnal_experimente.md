# Jurnal de experimente

Mediu: m1 pe Google Colab, restul pe Kaggle, T4 GPU in ambele cazuri. Python 3.13.16,
TensorFlow 2.21.0, Keras 3.13.2, aceleasi versiuni pe ambele platforme.

| ID | Data | Model | Epoci | Batch | LR (G / D) | Durata | FID | Acuratete conditionare | Observatii |
|----|------|-------|-------|-------|------------|--------|-----|------------------------|------------|
| m1 | 08.12.2026 | GAN dense, neconditionat | 50 | 128 | 2e-4 / 2e-4 | 5.6 min | - | - | cifre recognoscibile, toate cele 10 clase prezente |
| m2 | 09.12.2026 | cGAN dense | 50 | 128 | 2e-4 / 2e-4 | 4.8 min | - | - | toate cele 10 randuri contin cifra ceruta |
| m3 | 09.12.2026 | cGAN convolutional | 50 | 128 | 2e-4 / 2e-4 | 17.2 min | - | - | fundal curat, fara zgomot izolat; conditionare corecta |
| m4 | 09.12.2026 | cGAN convolutional + label smoothing | 50 | 128 | 2e-4 / 2e-4 | 18.2 min | - | - | curba generatorului mai neteda decat la m3; cateva cifre rupte |

## Note pe rulari

### m1 — GAN dense

Seed 42. Pierderi finale: d_loss 0.6737, g_loss 0.7633, amandoua in jurul valorii de
echilibru log 2 = 0.693. Epoca 1 e singura iesita din rand (d_loss 0.30, g_loss 2.36),
dupa care se stabilizeaza. Curbele sunt plate de pe la epoca 20.

Fara mode collapse. Cateva imagini amorfe si zgomot izolat pe fundalul negru. Clasa
generata nu poate fi aleasa.

### m2 — cGAN dense

Prima rulare pe Kaggle. Seed 42, aceiasi hiperparametri ca la m1, singura diferenta e
eticheta data ambelor retele.

Pierderi finale: d_loss 0.6855, g_loss 0.7271. Discriminatorul da imaginilor generate
scorul exp(-0.7271) = 0.48, deci nu le mai separa de cele reale. Mai aproape de echilibru
decat m1 (0.466). Epoca 1 iar iese din rand (g_loss 2.93), apoi un varf mic la epoca 5
(1.19) si convergenta de pe la epoca 25.

Grila de la epoca 50: toate cele 10 randuri contin numai cifra ceruta, conditionarea
functioneaza. Zgomotul izolat de pe fundal e in continuare prezent, ca la m1.

### m3 — cGAN convolutional

Pierderi finale: d_loss 0.6599, g_loss 0.8255, deci discriminatorul da imaginilor
generate scorul 0.44. E sub echilibru, dar nu e un semn ca modelul e mai slab decat m2:
un discriminator convolutional e mai greu de pacalit, asa ca scorul scade chiar daca
imaginile sunt mai bune. Pierderile nu se compara intre arhitecturi, de asta masuram FID.

Curba oscileaza mai mult decat la m2 pana la final, fara sa divearga.

Zgomotul izolat de pe fundal a disparut complet fata de m1 si m2. Diferenta vine de la
discriminatorul convolutional, care se uita la vecinatati de pixeli, deci un pixel alb
singur il deranjeaza. Liniile sunt mai groase si continue, iar variatia in interiorul
fiecarui rand e mai mare. Conditionarea corecta pe toate cele 10 randuri.

De 3.6 ori mai lent decat m2, 17.2 min fata de 4.8.

### m4 — cGAN convolutional + label smoothing

Pierderi finale: d_loss 0.6618, g_loss 0.9303.

Comparatia directa cu m3 nu are sens, pentru ca netezirea muta punctul de echilibru.
Cu tinta 0.9 pe imaginile reale, discriminatorul optim da 0.45 in loc de 0.5, deci
echilibrul devine d_loss 0.688 si g_loss 0.799, in loc de 0.693 pentru amandoua.
Raportat la echilibrul propriu, abaterile sunt aproape egale: m3 are -0.033 si +0.132,
m4 are -0.026 si +0.131. Cele doua modele ajung in aceeasi stare, iar diferenta bruta
dintre 0.83 si 0.93 vine doar din deplasarea tintei.

Curba generatorului oscileaza mai putin decat la m3, deci stabilizarea se vede.

Vizual, cam aceeasi calitate ca m3, poate un pic mai slaba: cateva cifre rupte in
randurile 2, 8 si 9, pe care m3 nu le avea. Pe 100 de imagini nu se poate decide,
raspunsul vine de la FID.
