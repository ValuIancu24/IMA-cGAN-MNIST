# Handwritten Digit Generation with a Conditional Generative Adversarial Network

**Iancu C. Valentin**
Master's programme, Faculty of Automation, Computers and Electronics
University of Craiova
Course: Multi-Agent Learning — project topic 25

---

## 1. Introduction

Most neural networks used in practice are discriminative: given an image of a handwritten
digit, a classifier estimates `p(y|x)` over the ten possible labels and returns the most
likely one. A generative model answers the opposite question. It estimates the distribution
`p(x)` of the images themselves, and once that distribution is available it can be sampled,
producing images that were never in the training set but are plausible members of the same
population.

Generative adversarial networks (GANs), introduced by Goodfellow et al. [1], approach this
problem without ever writing down `p(x)` explicitly. Two networks are trained
simultaneously and in opposition. The *generator* maps a vector of random noise to an
image. The *discriminator* receives an image and estimates whether it came from the
training set or from the generator. The generator is never shown a target image to copy;
its only training signal is the discriminator's judgement, and its objective is to make
that judgement wrong. As the generator improves, the discriminator is retrained on the
improved fakes, so the criterion the generator is optimising against is itself changing
during training. This is what distinguishes GAN training from ordinary supervised
learning, and it is also the source of most of its practical difficulties.

A GAN trained on MNIST in its original form produces a digit on every sample, but which
digit is produced cannot be controlled. The latent noise vector determines the output, and
the correspondence between regions of the latent space and digit classes is learned
implicitly and is not known to the user. For a generative model to be useful as a data
source — for augmenting a training set, for synthesising examples of a rare class, or
simply for demonstrating that the model has learned class structure rather than an average
of all classes — generation must be controllable. Conditional GANs (cGANs), proposed by
Mirza and Osindero [2], obtain this control by supplying the class label as an additional
input to both networks. The generator is then asked to produce an image of a specified
digit, and the discriminator judges whether an image is real *and* consistent with the
label it was given.

This project implements and evaluates a conditional GAN that generates images of
handwritten digits on demand, trained on the MNIST database [6]. The work is structured as
an incremental comparison rather than a single model: four models are trained, each one
differing from the previous by a single change, so that the effect of each modification can
be attributed. The first is an unconditional GAN with fully connected networks, serving as
a baseline. The second adds label conditioning, making it a cGAN. The third replaces the
fully connected architecture with a convolutional one following the DCGAN guidelines [3].
The fourth adds one-sided label smoothing to the discriminator [4] as a training
stabilisation measure.

All four models are evaluated quantitatively with the Fréchet Inception Distance (FID) [5],
which compares the statistics of generated and real images in the feature space of a
pretrained InceptionV3 network [9], and qualitatively through sample grids. For the three
conditional models an additional measure is reported, which the unconditional baseline
cannot be given: conditioning accuracy, defined as the proportion of generated samples
whose digit, as judged by an independently trained MNIST classifier, matches the label that
was requested. FID asks whether the images look like handwritten digits, conditioning
accuracy whether they are the digits requested; a model can score well on one and poorly on
the other.

The contributions of this work are the following. First, the starting point indicated for
this topic [8] is a 2017 tutorial written against Keras 1 and TensorFlow 1; it is ported to
Keras 3 and the required modifications are documented. Second, FID is implemented directly
in Keras rather than taken from an existing library, which makes the metric's definition
explicit and auditable. Third, the four-model comparison isolates the contribution of
conditioning, of convolutional architecture and of label smoothing on a common experimental
setup, with a fixed random seed and identical hyperparameters wherever the change under
study does not require otherwise.

Section 2 presents the methodology, Section 3 the implementation, Section 4 the dataset,
Section 5 the experiments and results, and Section 6 the conclusions.

## 2. Deep Learning Methodology

### 2.1 Generative adversarial networks

A GAN consists of two differentiable functions trained against each other [1]. The
generator `G(z; theta_g)` maps a noise vector `z`, drawn from a fixed prior `p_z` (here a
100-dimensional standard normal distribution), to the data space. The discriminator
`D(x; theta_d)` maps a point in the data space to a scalar in `(0, 1)` interpreted as the
probability that `x` is real. The two are trained on the two-player minimax objective

```
min_G max_D V(D, G) = E_{x ~ p_data} [log D(x)] + E_{z ~ p_z} [log (1 - D(G(z)))]
```

The discriminator maximises `V` by assigning high values to real samples and low values to
generated ones; the generator minimises it through the second term, the only one it
influences. Two results from [1] motivate the construction. For a fixed generator, the
optimal discriminator is

```
D*(x) = p_data(x) / (p_data(x) + p_g(x))
```

where `p_g` is the distribution induced by the generator. Substituting `D*` back into `V`
shows that the generator is then minimising

```
V(D*, G) = -log 4 + 2 * JSD(p_data || p_g)
```

where `JSD` is the Jensen–Shannon divergence. Since the JSD is non-negative and zero only
when the two distributions coincide, the global optimum of the game is `p_g = p_data`: at
convergence the generator reproduces the data distribution and the discriminator outputs
`0.5` everywhere, being unable to do better than guessing.

In practice this describes the ideal rather than the observed behaviour, for two reasons.
The discriminator is not trained to optimality between generator updates — both networks
take one gradient step per batch — so the generator always optimises against an
approximation. The second reason is more fundamental. When `p_g` and
`p_data` have supports that do not overlap — which is the normal situation early in
training, since both are concentrated on low-dimensional manifolds in a 784-dimensional
space — the JSD is constant and its gradient with respect to the generator's parameters
vanishes [17]. The same effect appears whenever the discriminator becomes too accurate: it
pushes `D(G(z))` towards zero, the term `log(1 - D(G(z)))` saturates, and the generator
stops receiving a usable gradient. Goodfellow et al. [1] address this by replacing the
generator's objective with the *non-saturating* form, maximising `log D(G(z))` instead of
minimising `log(1 - D(G(z)))`. The two share the same fixed point but the non-saturating
form provides strong gradients precisely where the original one provides none, and it is
the form used in this work.

The second characteristic failure mode is mode collapse [18]. Nothing in the objective
requires the generator to cover the whole distribution, and one convincing image suffices
to fool a discriminator that judges samples individually. On MNIST it is visible in the
sample grid as the same few digit shapes repeated, and it is detected by FID, which
compares distributions and therefore penalises missing modes.

### 2.2 Conditional generative adversarial networks

The unconditional objective contains no mechanism for requesting a particular output.
Mirza and Osindero [2] extend the formulation by conditioning both networks on auxiliary
information `y`, which in this case is the digit class. The objective becomes

```
min_G max_D V(D, G) = E_{x ~ p_data} [log D(x | y)] + E_{z ~ p_z} [log (1 - D(G(z | y)))]
```

The generator receives the pair `(z, y)` and must produce an image of class `y`; the
discriminator receives the pair `(x, y)` and must decide whether `x` is a real image of
class `y`. The change in the discriminator's task is what makes the mechanism work. If the
label were given only to the generator, the generator could ignore it, since nothing in the
discriminator's judgement would depend on the correspondence between label and image. By
conditioning the discriminator as well, a generated image that is a plausible digit but the
wrong digit becomes rejectable, and the generator is forced to use the label.

Two details of the conditioning determine the implementation. The label is categorical and
must be given a continuous representation; this work uses a learned embedding, which maps
each of the ten classes to a trainable vector, rather than a fixed one-hot encoding as in
[2]. The embedding is then combined with the other input — concatenated with the noise
vector in the generator, and projected to the spatial dimensions of the image and
concatenated as an additional channel in the convolutional discriminator. The second detail
is that the label passed to the discriminator must be the *true* label for real images and
the *requested* label for generated ones, so that the discriminator learns the
label–image correspondence from the real data and applies it to the fakes.

An alternative is the auxiliary classifier GAN [16], where the discriminator is not given
the label but gains a second output head that predicts it, with the classification loss
added to the adversarial one. This work uses the formulation of [2] and treats [16] as a
point of comparison only.

### 2.3 Convolutional architecture

Fully connected networks ignore the spatial structure of images: every pixel is an
independent input, and the fact that neighbouring pixels are correlated has to be learned
from scratch. Radford et al. [3] establish a set of architectural choices for convolutional
GANs that are stable in practice, and these are adopted for the third and fourth models.
Pooling layers are replaced by strided convolutions in the discriminator and by transposed
convolutions (`Conv2DTranspose`) in the generator, so that both downsampling and upsampling
are learned. Fully connected hidden layers are removed: the generator begins with a single
dense projection from the latent vector to a small spatial feature map, and the
discriminator ends with a single dense unit. Batch normalization [12] is applied in both
networks to keep activation statistics stable across layers. The generator uses ReLU
internally and `tanh` at the output; the discriminator uses LeakyReLU [13], which unlike
ReLU passes a small gradient for negative inputs and so does not stop propagating
information through inactive units. Both networks are optimised with Adam [11] with a
learning rate of `2e-4` and `beta_1 = 0.5`, the reduced first-moment decay being the value
reported in [3] as necessary for stable training.

The `tanh` output has a consequence for the data: it produces values in `[-1, 1]`, so the
real images must be rescaled to the same interval. Leaving them in `[0, 1]` would allow the
discriminator to separate real from generated samples by their range alone, which is a
perfect solution to its task that carries no information about image content, and training
would not progress.

### 2.4 Training stabilisation through label smoothing

The discriminator is trained as a binary classifier with targets `1` for real samples and
`0` for generated ones. Salimans et al. [4] observe that a classifier trained on such
targets is encouraged to produce extreme outputs, and extreme outputs are the regime in
which the generator's gradient is weakest. One-sided label smoothing replaces the positive
target with a value below one — `0.9` in this work — while leaving the negative target at
`0`. The discriminator is thereby prevented from becoming arbitrarily confident on real
data, the margin between the two classes stays finite, and the gradient passed to the
generator remains informative for longer.

The asymmetry is deliberate and is the reason the technique is called one-sided. Smoothing
the negative target as well would give the discriminator a positive target value in regions
where only generated data lies, so a region of high generator density with no real data
would no longer be penalised, and the incentive to move away from it would disappear [4].
In the fourth model only the real target is smoothed.

### 2.5 Evaluation

Generative models cannot be evaluated by the criterion used for discriminative ones. There
is no ground truth to compare a generated image against, and the adversarial losses are not
usable as a measure of quality: because both networks improve together, a generator loss
that decreases may indicate a better generator or merely a weaker discriminator. The loss
curves are therefore reported in Section 5 as diagnostics of training dynamics, not as
performance figures.

The primary metric is the Fréchet Inception Distance [5]. A sample of real images and a
sample of generated images are passed through an InceptionV3 network [9] pretrained on
ImageNet, and the activations of its final pooling layer are collected, giving a
2048-dimensional feature vector per image. Each set of features is summarised by its mean
vector and covariance matrix, under the assumption that the features are multivariate
Gaussian, and the two Gaussians are compared with the Fréchet distance [10]:

```
FID = || mu_r - mu_g ||^2 + Tr( Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^{1/2} )
```

The first term measures the displacement between the two feature distributions and the
second their difference in shape and spread. The value is zero when the two distributions
coincide and increases as they diverge, so lower is better. Because the comparison is
between distributions, FID responds to both sample quality and sample diversity: a
generator suffering from mode collapse produces a feature covariance much narrower than the
real one and is penalised by the trace term even if each individual image is convincing.

Two limitations bear on the interpretation of the results. FID depends on the number of
samples used, decreasing as the sample count grows, so the same number is used for every
model and is stated with the results. It also depends on the feature extractor, which was
trained on natural colour images rather than grayscale digits, so the absolute values are
not comparable with FID figures reported on other datasets; only the comparison between the
four models trained here is meaningful.

The secondary metric, applicable to the conditional models only, is conditioning accuracy.
A convolutional classifier is trained separately on the MNIST training set and then used to
label a balanced set of generated images; conditioning accuracy is the proportion of those
images assigned to the class that was requested from the generator. The measure is bounded
above by the classifier's own accuracy, which is reported alongside it, and is also broken
down per digit, since a model may condition reliably on most classes and fail on one.

## 3. Software Design and Implementation

The complete source code, the figures and the experiment log are available at
https://github.com/ValuIancu24/IMA-cGAN-MNIST, together with step-by-step instructions for
reproducing the results reported here. The implementation consists of five notebooks
written with Keras 3 [14] on a TensorFlow backend [15] and executed on Google Colab and
Kaggle Notebooks. Four of them train one
model each; the fifth evaluates all four. Keeping the models in separate notebooks rather
than in one parameterised script leaves the difference between two consecutive experiments
visible as the difference between two files, so the claim that a result follows from a
particular change can be checked by inspection.

The four training notebooks share one structure: an environment cell reporting the library
versions and the GPU, a configuration cell holding every hyperparameter, a storage cell,
data loading, the two network definitions, the training step, a sampling function, the
training loop, the loss curve, generation on demand, and saving. No hyperparameter is
written anywhere other than the configuration cell, so a run is completely described by
that single block.

| Model | Generator | Discriminator |
|-------|-----------|---------------|
| 1. GAN, dense | 1,493,520 | 533,505 |
| 2. cGAN, dense | 1,506,820 | 559,605 |
| 3. cGAN, convolutional | 1,338,933 | 180,581 |
| 4. cGAN, convolutional, smoothed | 1,338,933 | 180,581 |

*Table 1. Number of parameters in each network.*

The dense generators map the latent vector through three fully connected layers of 256, 512
and 1024 units, each followed by LeakyReLU and batch normalization, and a final layer of 784
units with `tanh` reshaped to 28x28. The dense discriminators flatten the image and pass it
through layers of 512 and 256 units with LeakyReLU and dropout of 0.3, ending in a single
sigmoid unit. In the conditional models the label is mapped by an embedding layer to a
50-dimensional vector, concatenated to the latent vector in the generator and to the
flattened image in the discriminator.

The convolutional generator projects its concatenated input to a 7x7x128 feature map and
upsamples it twice with transposed convolutions, 7 to 14 to 28, finishing with a 7x7
convolution and `tanh`. Its discriminator cannot take the label as a vector, since its input
is a two-dimensional image; the embedding is therefore projected to 28x28 and attached to
the image as a second channel. The convolutional discriminator holds less than a third of
the parameters of the dense one, which follows from weight sharing rather than from a
deliberate reduction of capacity, and it nevertheless produces the largest improvement
reported in Section 5.

The starting point named in the project statement [8] is a tutorial written against Keras 1
and TensorFlow 1 and could not be used unchanged. Five modifications were necessary. First,
the composite model in which the generator is trained through a discriminator frozen with
`trainable = False` and updated by `train_on_batch` has no equivalent in Keras 3, and is
replaced by two explicit `GradientTape` blocks with separate optimizers. Second, the two
updates are computed from separate forward passes rather than from one concatenated batch of
real and generated images: a mixed batch would make the discriminator's batch normalization
compute its statistics over both distributions at once, and in the fourth model the smoothed
target applies only to the real half. Third, the optimizers are built before the training
loop, because variable creation is not permitted inside a `tf.function`. Fourth,
`LeakyReLU` now takes `negative_slope` where it previously took `alpha`. Fifth, weights are
stored in the native `.keras` format instead of HDF5.

The evaluation notebook loads the saved generators and trains none of them. FID is
implemented from the definition in [5] rather than taken from a library: the images are
converted to the resolution and channel count InceptionV3 expects, the activations of its
final pooling layer are collected, and the two Gaussians are compared using
`scipy.linalg.sqrtm` for the matrix square root. The classifier used for conditioning
accuracy is a separate convolutional network trained on real data only. Both measures are
computed for every model in one pass, with the same sample count.

Apart from the port described above, the original contributions are the four-model
comparison of Section 5, the implementation of both measures, and the two reference points
against which the numbers are read: the floor obtained from real data and the ceiling
imposed by the classifier.

## 4. Dataset

MNIST [6] contains 70,000 grayscale images of handwritten digits at 28x28 pixels, divided
into 60,000 for training and 10,000 for testing, over ten approximately balanced classes.
All four models are trained on the 60,000 training images. No validation split is held out,
because a GAN offers no validation criterion by which a checkpoint could be selected.

The images are rescaled from the integer range [0, 255] to [-1, 1] by subtracting 127.5 and
dividing by 127.5, which matches the `tanh` output of the generators; the consequence of
omitting this step is described in Section 2.3. Labels are kept as integers and passed
directly to the embedding layers, so no one-hot encoding is needed. No augmentation is
applied, since the objective is to reproduce the distribution of the data as it stands.

The project statement names a CSV redistribution of MNIST hosted on Kaggle. With the
agreement of the course, the data is instead loaded through the Keras dataset API [7], which
returns the same images from the original distribution. That loader requires no account and
no credentials, so the notebooks run unmodified for anyone who opens them, which the
deliverable requires.

In the evaluation notebook the FID reference is a random sample of 10,000 training images;
the classifier is trained on the training split and measured on the test split.

## 5. Experiments and Results

### 5.1 Protocol

All four models are trained under identical settings: 50 epochs, batch size 128, Adam [11]
with a learning rate of `2e-4` and `beta_1 = 0.5` for both networks, latent dimension 100,
embedding dimension 50 in the conditional models, and seed 42. Only the change under study
differs between consecutive models, so any difference in outcome is attributable to it.
Training was carried out on NVIDIA T4 GPUs.

| Model | Training time | Final `d_loss` | Final `g_loss` |
|-------|---------------|----------------|----------------|
| 1. GAN, dense | 5.6 min | 0.6737 | 0.7633 |
| 2. cGAN, dense | 4.8 min | 0.6855 | 0.7271 |
| 3. cGAN, convolutional | 17.2 min | 0.6599 | 0.8255 |
| 4. cGAN, convolutional, smoothed | 18.2 min | 0.6618 | 0.9303 |

*Table 2. Training time and final losses, averaged over the last epoch.*

### 5.2 Training dynamics

For the first three models the equilibrium of the averaged discriminator loss used here is
`log 2 = 0.693`, attained when the discriminator assigns 0.5 to real and generated images
alike. All three finish within 0.04 of that value, and their generator losses correspond to
`D(G(z))` of 0.47, 0.48 and 0.44 respectively. The fourth model cannot be read against the
same number. With the positive target set to 0.9, the optimal discriminator outputs 0.45
rather than 0.5 at convergence, which moves the equilibrium to 0.688 for the discriminator
and 0.799 for the generator. Measured against its own equilibrium, model 4 deviates by
-0.026 and +0.131, against -0.033 and +0.132 for model 3. The two models therefore converge
to the same relative state, and the apparent gap between generator losses of 0.83 and 0.93
is an artefact of the displaced target rather than a difference in training quality.

The losses are equally incomparable across architectures. Model 3 ends with a lower
discriminator loss than model 2, which indicates a discriminator that is harder to fool
rather than a weaker generator; the quantitative results below reverse the ranking the
losses would suggest.

No run shows mode collapse: every class appears in the sample grids, and the curves are
flat from roughly epoch 20 onwards. The generator loss of model 4 varies less from epoch to
epoch than that of model 3, which is the stabilising effect label smoothing is intended to
have.

### 5.3 Quantitative results

| Model | FID | Conditioning accuracy |
|-------|-----|-----------------------|
| real against real | 1.07 | - |
| 1. GAN, dense | 56.73 | n/a |
| 2. cGAN, dense | 51.68 | 96.2% |
| 3. cGAN, convolutional | 6.14 | 99.0% |
| 4. cGAN, convolutional, smoothed | 6.56 | 98.8% |

*Table 3. FID on 10,000 samples per model and conditioning accuracy on 1,000 requests per
digit. The classifier used for the second measure is 98.90% accurate on real test data.*

Before the models are compared, the same procedure is applied to two samples of real data,
yielding 1.07. The samples are drawn independently from the same 60,000 images and may
overlap in part, so the figure slightly understates the floor. It is nevertheless the scale
against which the model values are read, since a finite sample size keeps the distance above
zero even between identical distributions.

The two architectural steps have markedly unequal effects. Adding conditioning lowers FID
only from 56.73 to 51.68, whereas replacing the fully connected networks with convolutional
ones lowers it from 51.68 to 6.14, a factor of more than eight. Conditioning is not a
quality improvement: it purchases control over which digit is produced, while sample quality
is governed by the architecture. Read against the floor, model 3 lies at roughly six times
the smallest measurable distance and model 1 at more than fifty.

Conditioning accuracy follows the same ordering but saturates. Model 2 reaches 96.2% and
model 3 reaches 99.0%, yet the classifier that measures it is itself 98.90% accurate on real
test data. Model 3 therefore scores above its own instrument, and part of the ten errors per
thousand requests belong to the classifier rather than to the generator. The defensible
statement is that the conditioning of model 3 is at the limit of what this measure resolves,
not that it is correct 99.0% of the time.

| Model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|-------|---|---|---|---|---|---|---|---|---|---|
| 2. cGAN, dense | 99 | 99 | 96 | 97 | 97 | 97 | 96 | 99 | 93 | 89 |
| 3. cGAN, convolutional | 100 | 100 | 99 | 99 | 98 | 100 | 100 | 99 | 98 | 98 |
| 4. cGAN, convolutional, smoothed | 99 | 99 | 100 | 98 | 98 | 100 | 98 | 99 | 100 | 98 |

*Table 4. Conditioning accuracy per digit, in percent.*

The breakdown by digit locates the weakness of model 2: 89% on the digit 9 and 93% on 8,
while no other class falls below 96%. Neither convolutional model has a class below 98%, so
the differences between them lie within the resolution of the measure.

Model 4 is slightly worse than model 3 on both measures, 6.56 against 6.14 and 98.8% against
99.0%. Both differences point the same way, but each model was trained once, so no claim of
significance follows from them; what can be said is that label smoothing improved neither
measure here. The technique addresses unstable training, and model 3 exhibited none, so
there was nothing for it to repair. Its one observable effect is the reduced variation of
the generator loss noted above.

### 5.4 Qualitative results

![FID by model](../figuri/comparatie_fid.png)

*Figure 1. FID per model, with the real-against-real floor shown as a dashed line.*

![One sample per requested digit](../figuri/comparatie_esantioane.png)

*Figure 2. One sample per requested digit for each model. The columns are requests for the
digits 0 to 9.*

The first row of Figure 2 illustrates the purpose of conditioning more directly than any
number can. The ten columns are requests for the digits 0 to 9, and the unconditional model
answers them with 2, 0, 9, 5, 5, 4, 4, 0, 5 and 7: the images are digits, they are simply
not the digits that were asked for.

![Samples from model 3](../figuri/m3_cgan_conv_epoch050.png)

*Figure 3. Model 3 after 50 epochs. Each row contains ten samples for one requested digit.*

The grids reveal a difference the metrics summarise but do not explain. Models 1 and 2 leave
isolated bright pixels scattered over the black background; models 3 and 4 do not. A dense
discriminator receives the image as a flat vector of 784 independent inputs and has no
representation of adjacency, so a single bright pixel surrounded by black is not something
it can recognise as anomalous. A convolutional discriminator examines local neighbourhoods
and penalises exactly that, which forces the generator to stop producing it.

## 6. Conclusion

Four generative models were trained on MNIST under identical conditions, each differing from
its predecessor in a single respect, and evaluated with the same procedure. The experiment
supports three conclusions.

Conditioning delivers control, not quality. Supplying the label to both networks raised
conditioning accuracy from undefined to 96.2% while leaving FID almost unchanged, at 51.68
against 56.73. A conditional model is not a better generator; it is a generator that can be
asked for something specific.

The architecture determines sample quality. Replacing the fully connected networks with the
convolutional design of [3] reduced FID by a factor of more than eight and raised
conditioning accuracy to the limit of what the measure can resolve, using fewer parameters
than the dense model it replaced. Against a floor of 1.07, model 3 is the strongest of the
four on both measures.

Label smoothing did not help here. Model 4 was marginally worse on both measures than the
model it was meant to improve. The technique is recommended for training that is unstable,
and the training it was applied to was not, which is the most plausible explanation for a
result that contradicts the expectation set out in Section 2.4.

Three practical difficulties shaped the work. The starting point named for this topic is a
tutorial written for an API that no longer exists, so a substantial part of the effort went
into establishing what the Keras 3 equivalent of each construct was, and in particular into
replacing the frozen composite model by two explicit gradient tapes. The free Colab tier
stopped allocating GPUs partway through the experiments, and training was moved to Kaggle
Notebooks, which is why the notebooks detect their host at run time. Finally, the two
platforms shipped different Keras versions, and the checkpoint written by the newer one
could not be read by the older: its configuration recorded layer arguments the older
version does not accept. All of them held default values and were removed from the stored
configuration, but the episode shows that a saved model is portable only within the version
range that produced it.

Four limitations bound these conclusions. Each model was trained once, so small differences
such as the 0.4 of FID between models 3 and 4 cannot be separated from run-to-run variation;
distinguishing them would require several seeds per configuration [19]. FID is computed with
features from a network trained on colour photographs, which makes the absolute values
specific to this setup. The number of epochs was fixed in advance rather than chosen by a
stopping criterion, since none is available. And conditioning accuracy is bounded by the
classifier that measures it, a bound model 3 has already reached.

The natural continuations are to repeat each configuration over several seeds, to measure
FID with a feature extractor trained on the dataset itself, and to compare the conditioning
mechanism used here against the auxiliary classifier formulation of [16], which imposes
class structure through an additional classification loss rather than through the
discriminator's input.

## 7. References

**[1]** Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S.,
Courville, A., Bengio, Y. (2014). *Generative Adversarial Nets*. Advances in Neural
Information Processing Systems 27, pp. 2672–2680. arXiv:1406.2661.

**[2]** Mirza, M., Osindero, S. (2014). *Conditional Generative Adversarial Nets*.
arXiv:1411.1784.

**[3]** Radford, A., Metz, L., Chintala, S. (2016). *Unsupervised Representation Learning
with Deep Convolutional Generative Adversarial Networks*. International Conference on
Learning Representations. arXiv:1511.06434.

**[4]** Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., Chen, X. (2016).
*Improved Techniques for Training GANs*. Advances in Neural Information Processing
Systems 29, pp. 2234–2242. arXiv:1606.03498.

**[5]** Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S. (2017).
*GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*.
Advances in Neural Information Processing Systems 30, pp. 6626–6637. arXiv:1706.08500.

**[6]** LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). *Gradient-Based Learning
Applied to Document Recognition*. Proceedings of the IEEE, 86(11), pp. 2278–2324.

**[7]** *MNIST digits classification dataset*. Keras API documentation.
https://keras.io/api/datasets/mnist/

**[8]** Atienza, R. (2017). *GAN by Example using Keras in Python*. Towards Data Science.

**[9]** Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). *Rethinking the
Inception Architecture for Computer Vision*. IEEE Conference on Computer Vision and Pattern
Recognition, pp. 2818–2826. arXiv:1512.00567.

**[10]** Dowson, D. C., Landau, B. V. (1982). *The Fréchet distance between multivariate
normal distributions*. Journal of Multivariate Analysis, 12(3), pp. 450–455.

**[11]** Kingma, D. P., Ba, J. (2015). *Adam: A Method for Stochastic Optimization*.
International Conference on Learning Representations. arXiv:1412.6980.

**[12]** Ioffe, S., Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network
Training by Reducing Internal Covariate Shift*. International Conference on Machine
Learning, pp. 448–456. arXiv:1502.03167.

**[13]** Maas, A. L., Hannun, A. Y., Ng, A. Y. (2013). *Rectifier Nonlinearities Improve
Neural Network Acoustic Models*. ICML Workshop on Deep Learning for Audio, Speech and
Language Processing.

**[14]** Chollet, F. et al. (2015). *Keras*. https://keras.io

**[15]** Abadi, M. et al. (2016). *TensorFlow: A System for Large-Scale Machine Learning*.
12th USENIX Symposium on Operating Systems Design and Implementation, pp. 265–283.

**[16]** Odena, A., Olah, C., Shlens, J. (2017). *Conditional Image Synthesis with Auxiliary
Classifier GANs*. International Conference on Machine Learning, PMLR 70, pp. 2642–2651.
arXiv:1610.09585.

**[17]** Arjovsky, M., Bottou, L. (2017). *Towards Principled Methods for Training
Generative Adversarial Networks*. International Conference on Learning Representations.
arXiv:1701.04862.

**[18]** Metz, L., Poole, B., Pfau, D., Sohl-Dickstein, J. (2017). *Unrolled Generative
Adversarial Networks*. International Conference on Learning Representations.
arXiv:1611.02163.

**[19]** Lucic, M., Kurach, K., Michalski, M., Gelly, S., Bousquet, O. (2018). *Are GANs
Created Equal? A Large-Scale Study*. Advances in Neural Information Processing Systems 31.
arXiv:1711.10337.
