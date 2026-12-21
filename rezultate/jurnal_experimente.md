# Jurnal de experimente

Mediu: m1 pe Google Colab, restul pe Kaggle, T4 GPU in ambele cazuri. Python 3.13.16 si
TensorFlow 2.21.0 peste tot. Keras difera: 3.15.1 pe Colab, 3.13.2 pe Kaggle.

| ID | Data | Model | Epoci | Batch | LR (G / D) | Durata | FID | Acuratete conditionare | Observatii |
|----|------|-------|-------|-------|------------|--------|-----|------------------------|------------|
| m1 | 08.12.2026 | GAN dense, neconditionat | 50 | 128 | 2e-4 / 2e-4 | 5.6 min | 56.73 | - | cifre recognoscibile, toate cele 10 clase prezente |
| m2 | 09.12.2026 | cGAN dense | 50 | 128 | 2e-4 / 2e-4 | 4.8 min | 51.68 | 96.2% | toate cele 10 randuri contin cifra ceruta |
| m3 | 09.12.2026 | cGAN convolutional | 50 | 128 | 2e-4 / 2e-4 | 17.2 min | 6.14 | 99.0% | fundal curat, fara zgomot izolat; conditionare corecta |
| m4 | 09.12.2026 | cGAN convolutional + label smoothing | 50 | 128 | 2e-4 / 2e-4 | 18.2 min | 6.56 | 98.8% | curba generatorului mai neteda decat la m3; cateva cifre rupte |

## Note pe rulari

### m1 — GAN dense

Seed 42. Pierderi finale: d_loss 0.6737, g_loss 0.7633, amandoua in jurul valorii de
echilibru log 2 = 0.693. Epoca 1 e singura iesita din rand (d_loss 0.30, g_loss 2.36),
dupa care se stabilizeaza. Curbele sunt plate de pe la epoca 20.

Fara mode collapse. Cateva imagini amorfe si zgomot izolat pe fundalul negru. Clasa
generata nu poate fi aleasa.

Greutatile salvate de Keras 3.15.1 nu se incarca direct in 3.13.2: configuratia contine
campuri pentru `BatchNormalization` si pentru initializatori care nu existau in versiunea
mai veche. Toate au valori implicite, deci au fost scoase din `config.json` fara efect
asupra modelului.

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

## Evaluare, 14.12.2026

Kaggle, T4, Keras 3.13.2. FID pe 10000 esantioane per model, acelasi numar peste tot.
Podea, FID intre doua esantioane independente de date reale, trase din aceleasi
60000 de imagini, deci cu suprapunere partiala posibila: **1.07**. Clasificatorul pentru
acuratetea conditionarii: 5 epoci, acuratete proprie pe test **0.9890**.

| Model | FID | Conditionare |
|-------|-----|--------------|
| podea (real vs real) | 1.07 | - |
| 1. GAN dense | 56.73 | n/a |
| 2. cGAN dense | 51.68 | 96.2% |
| 3. cGAN conv | 6.14 | 99.0% |
| 4. cGAN conv + smoothing | 6.56 | 98.8% |

Conditionare pe cifre:

| Model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|-------|---|---|---|---|---|---|---|---|---|---|
| 2. cGAN dense | 99 | 99 | 96 | 97 | 97 | 97 | 96 | 99 | 93 | 89 |
| 3. cGAN conv | 100 | 100 | 99 | 99 | 98 | 100 | 100 | 99 | 98 | 98 |
| 4. cGAN conv + smoothing | 99 | 99 | 100 | 98 | 98 | 100 | 98 | 99 | 100 | 98 |

### Ce arata cifrele

Saltul de calitate vine de la arhitectura, nu de la conditionare. Intre m1 si m2 FID-ul
scade doar de la 56.73 la 51.68, desi m2 adauga etichetele; intre m2 si m3 scade de peste
opt ori. Conditionarea rezolva controlul, nu calitatea imaginii.

Fara podea, 6.14 nu inseamna nimic. Raportat la 1.07, m3 e la de sase ori distanta minima
masurabila, iar m1 la de peste cincizeci de ori.

m3 obtine 99.0% la conditionare, adica peste acuratetea clasificatorului insusi, 98.90%.
Masura e saturata: o parte din cele 10 erori la mia de cereri sunt greseli ale
clasificatorului, nu ale generatorului. Concluzia corecta e ca m3 e la limita masurabila,
nu ca are exact 99%.

Pe cifre, m2 e slab la 9 (89%) si la 8 (93%), restul peste 96%. La m3 si m4 nicio cifra
nu coboara sub 98%, deci diferentele dintre ele sunt in zgomot.

Label smoothing nu a ajutat. m4 e putin mai slab pe amandoua masurile, 6.56 fata de 6.14
si 98.8% fata de 99.0%. Diferentele sunt mici, dar merg in aceeasi directie. Trucul e
recomandat pentru antrenari instabile, iar m3 era deja stabil. Singurul efect masurabil e
oscilatia mai mica a pierderii generatorului.
