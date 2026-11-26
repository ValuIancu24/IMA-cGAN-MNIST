# Handwritten Digit Generation with a Conditional GAN

Conditional GAN (cGAN) trained on MNIST to generate images of handwritten digits on
demand — ask for a `7`, get a `7`. Built with Keras / TensorFlow.

MSc project, *Multi-Agent Learning*, University of Craiova.
Project topic 25 — "6.1 Handwritten Digit Generation".

> **Status:** work in progress. Started 26 Nov 2026, due 23 Dec 2026.

## What this project does

The digit label is fed to both the generator and the discriminator, so generation can be
controlled — unlike a plain GAN, which produces a random digit every time.

Four models are trained and compared, each changing one thing from the previous one:

| # | Model | What it adds |
|---|-------|--------------|
| 1 | Vanilla GAN (dense) | baseline — unconditional |
| 2 | cGAN (dense) | label conditioning |
| 3 | cGAN (convolutional) | DCGAN-style architecture |
| 4 | cGAN (conv) + label smoothing | training stabilisation |

All four are evaluated with **Fréchet Inception Distance (FID)**, plus a conditioning
accuracy check measuring how often the requested digit is the digit actually produced.

## Repository layout

```
notebooks/     the Colab notebook (main deliverable)
raport/        technical report and bibliography
figuri/        sample grids, loss curves, result tables
rezultate/     experiment log
prezentare/    slide deck
```

Model checkpoints and the MNIST data are not tracked here — the notebook regenerates them.

## How to run

*To be completed once the experiments are final.*

## Dataset

[MNIST handwritten digit database](https://www.kaggle.com/datasets/oddpony/mnist-in-csv).

## References

See `raport/` for the full bibliography. Core works:

- Goodfellow et al. (2014), *Generative Adversarial Networks*
- Mirza & Osindero (2014), *Conditional Generative Adversarial Nets*
- Radford et al. (2015), *Unsupervised Representation Learning with DCGANs*
- Salimans et al. (2016), *Improved Techniques for Training GANs*
- Heusel et al. (2017), *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*
