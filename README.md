# Handwritten Digit Generation with a Conditional GAN

Conditional GAN (cGAN) trained on MNIST to generate images of handwritten digits on
demand — ask for a `7`, get a `7`. Built with Keras / TensorFlow.

MSc project, *Multi-Agent Learning*, University of Craiova.
Project topic 25 — "6.1 Handwritten Digit Generation".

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
notebooks/     the Colab notebooks (main deliverable)
raport/        technical report
figuri/        sample grids, loss curves, comparison figures
rezultate/     experiment log, loss logs, comparison table
prezentare/    slide deck for the 15-minute presentation
```

Model checkpoints and the MNIST data are not tracked here — the notebook regenerates them.

## Notebooks

| Notebook | What it does | Open |
|---|---|---|
| `00_setup_date.ipynb` | loads MNIST, checks the shapes, saves a sample grid | [Colab](https://colab.research.google.com/github/ValuIancu24/IMA-cGAN-MNIST/blob/main/notebooks/00_setup_date.ipynb) |
| `01_model1_gan_dense.ipynb` | model 1, vanilla GAN with dense layers | [Colab](https://colab.research.google.com/github/ValuIancu24/IMA-cGAN-MNIST/blob/main/notebooks/01_model1_gan_dense.ipynb) |
| `02_model2_cgan_dense.ipynb` | model 2, cGAN with dense layers | [Colab](https://colab.research.google.com/github/ValuIancu24/IMA-cGAN-MNIST/blob/main/notebooks/02_model2_cgan_dense.ipynb) |
| `03_model3_cgan_conv.ipynb` | model 3, convolutional cGAN | [Colab](https://colab.research.google.com/github/ValuIancu24/IMA-cGAN-MNIST/blob/main/notebooks/03_model3_cgan_conv.ipynb) |
| `04_model4_cgan_conv_smooth.ipynb` | model 4, convolutional cGAN with label smoothing | [Colab](https://colab.research.google.com/github/ValuIancu24/IMA-cGAN-MNIST/blob/main/notebooks/04_model4_cgan_conv_smooth.ipynb) |
| `05_evaluation_fid.ipynb` | FID and conditioning accuracy for all four models | [Colab](https://colab.research.google.com/github/ValuIancu24/IMA-cGAN-MNIST/blob/main/notebooks/05_evaluation_fid.ipynb) |

## How to run

The notebooks run on Google Colab or Kaggle Notebooks with a GPU runtime; they detect which
of the two they are on and pick the output folder accordingly. No local setup is needed and
no credentials are required.

1. Open `notebooks/01_model1_gan_dense.ipynb`, select a GPU runtime, run all cells. Repeat
   for notebooks `02`, `03` and `04`. Each saves its generator, its sample grids and its
   loss log. Training takes about 5 minutes for the dense models and 18 for the
   convolutional ones.
2. Collect the four `*_generator.keras` files produced above and make them available to
   `notebooks/05_evaluation_fid.ipynb` — on Colab they are already on Drive, on Kaggle they
   are attached as a dataset. Run all cells. This takes about 25 minutes and produces the
   comparison tables and figures.

Every hyperparameter sits in the configuration cell near the top of each notebook, and the
seed is fixed at 42.

## Dataset

MNIST, 70,000 handwritten digits at 28x28 pixels, loaded through
[`keras.datasets.mnist`](https://keras.io/api/datasets/mnist/).

## References

Full list in section 7 of the report. Core works:

- Goodfellow et al. (2014), *Generative Adversarial Networks*
- Mirza & Osindero (2014), *Conditional Generative Adversarial Nets*
- Radford et al. (2015), *Unsupervised Representation Learning with DCGANs*
- Salimans et al. (2016), *Improved Techniques for Training GANs*
- Heusel et al. (2017), *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*
